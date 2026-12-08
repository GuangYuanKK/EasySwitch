# Adapted for EasySwitch inference.
"""Native Ref2VA joint AV output path, with the original checkpoint keys.

The FL2VA video student deliberately returns zero audio when video rows are
present, because its audio comes from a separate teacher. Ref2VA has no such
teacher: both pretrained heads must consume the same denoiser hidden states.
The block stack below preserves MiniMaxH3DiT's TP/Ulysses implementation and
projects both modalities, as the upstream MiniMaxH3Transformer3DModel does.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from easyswitch_core.distributed import tp_all_gather, ulysses_all_gather_rows

from .dit import MiniMaxH3DiT, _FORWARD_SUPPORTED_KWARGS, _required
from .layers import BF16


class NativeRef2VADiT(MiniMaxH3DiT):
    """Checkpoint-compatible full Ref2VA DiT; no teacher, LoRA or stream hooks.

    Inherited ``allocate`` calls ``cls`` and therefore allocates this class;
    parameters/state-dict keys and the existing strict weight loader remain
    unchanged. Quantization and static timestep caching are optional runtime
    arithmetic choices, not trained adapters.
    """

    def _validate_native_reference_runtime(self, kwargs):
        # Even a false stream-cache flag is rejected: this path is an ordinary
        # joint AV forward and must never silently enter commit-only semantics.
        if any(getattr(module, "_easyswitch_core_inference_lora", False) for module in self.modules()):
            raise RuntimeError("Native Ref2VA cannot run with the FL2VA LoRA adapter")

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_native_reference_runtime(kwargs)
        unexpected = sorted(set(kwargs) - _FORWARD_SUPPORTED_KWARGS)
        if unexpected:
            raise TypeError(f"NativeRef2VADiT received unexpected kwargs: {unexpected}")
        x, audio_x = _required(kwargs, "x"), _required(kwargs, "audio_x")
        unique_timesteps = _required(kwargs, "unique_timesteps")
        inverse_indices = _required(kwargs, "inverse_indices").view(-1).to(torch.long)
        block_token_tags = _required(kwargs, "block_token_tags").view(-1).to(torch.long)
        prompt_embeds = _required(kwargs, "prompt_embeds")
        img_pos = self._position_ids(_required(kwargs, "img_pos_info"), "img_pos_info")
        audio_pos = self._position_ids(_required(kwargs, "audio_pos_info"), "audio_pos_info")
        infer_out_pos = self._position_ids(_required(kwargs, "img_pos_for_infer_output_info"),
                                         "img_pos_for_infer_output_info")
        packed = _required(kwargs, "packed_seq_params")
        cu_seqlens_host = tuple(int(value) for value in packed["cu_seqlens_q_host"])
        max_seqlen = int(packed["max_seqlen_q"])
        if x.dim() != 3 or x.shape[0] != 1:
            raise ValueError("x must be [1,S,C]")
        seq_len = int(x.shape[1])
        if int(inverse_indices.shape[0]) != seq_len:
            raise ValueError("inverse_indices must cover the packed sequence")
        context = self.parallel_context
        if seq_len % context.ulysses_world_size:
            raise ValueError("packed sequence is not divisible by Ulysses")
        local_seq_len = seq_len // context.ulysses_world_size
        row_start = context.ulysses_rank * local_seq_len
        row_stop = row_start + local_seq_len
        device = x.device
        rope_cache = _required(kwargs, "rope_cache")
        img_pos, audio_pos = img_pos.to(device), audio_pos.to(device)
        hidden, timestep_embedding = self._embed(
            x=x, audio_x=audio_x, text_embeddings_selected=prompt_embeds,
            unique_timesteps=unique_timesteps.view(-1).to(device),
            img_pos=img_pos, audio_pos=audio_pos, row_start=row_start, row_stop=row_stop,
            device=device, local_embedding_layout=_required(kwargs, "local_embedding_layout"))
        adaln_input = F.silu(timestep_embedding).to(BF16)
        block_inverse = inverse_indices.to(device)[row_start:row_stop]
        block_token_tags = block_token_tags.to(device)
        if int(block_token_tags.shape[0]) != local_seq_len:
            raise ValueError("block_token_tags must cover the local sequence")
        combined = _required(kwargs, "block_combined_indices")
        for block in self.blocks:
            hidden = block(hidden, adaln_input=adaln_input, combined_indices=combined,
                rope_cache=rope_cache, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)

        # Both methods independently normalize/modulate into newly allocated
        # tensors; neither rewrites `hidden`. Each pretrained FP32 head sees the
        # same complete block output, before the modality row selection. This
        # matches upstream norm_out -> (proj_out, audio_proj_out).
        video_logits = self.final_layer.forward_video_only(
            hidden, adaln_input=adaln_input, inverse_indices=block_inverse)
        audio_logits = self.final_layer.forward_audio_only(
            hidden, adaln_input=adaln_input, inverse_indices=block_inverse)
        video_logits = ulysses_all_gather_rows(video_logits, context=context)
        video_logits = video_logits.index_select(0, infer_out_pos.to(device))
        video_logits = tp_all_gather(video_logits, context=context)
        audio_logits = ulysses_all_gather_rows(audio_logits, context=context)
        audio_logits = audio_logits.index_select(0, audio_pos)
        audio_logits = tp_all_gather(audio_logits, context=context)
        return video_logits, audio_logits
