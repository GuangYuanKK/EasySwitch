# Adapted for EasySwitch inference.
# H3 streaming inference modifications by the Alibaba TaoLive AIGC Team, 2026.
# Licensed under the MiniMax H3 Community License Agreement; see LICENSE.
"""Native PyTorch MiniMax H3 DiT layers."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from easyswitch_core.distributed import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ParallelContext,
    RowParallelLinear,
    heads_to_sequence,
    merged_qkv_sequence_to_heads,
    packed_qkv_sequence_to_heads,
    tp_all_gather,
)

from .architecture import MINIMAX_H3_ADALN_MODALITY_NUM, MiniMaxH3Architecture

BF16 = torch.bfloat16
FP32 = torch.float32

_PRODUCT_MEMORY_HOOK: ContextVar[Any | None] = ContextVar(
    "easyswitch_core_full_attention_product_memory", default=None
)
_INFERENCE_PACKED_DENSE_ATTENTION: Any | None = None


def set_inference_packed_dense_attention(enabled: bool) -> None:
    """Select the portable backend for Base10 and prompt-refiner dense attention."""

    global _INFERENCE_PACKED_DENSE_ATTENTION
    if not enabled:
        _INFERENCE_PACKED_DENSE_ATTENTION = None
        return
    from easyswitch_core.inference.attention_backend import get_dense_attention

    _INFERENCE_PACKED_DENSE_ATTENTION = get_dense_attention()






@contextmanager
def product_memory_attention_hook(hook: Any) -> Iterator[None]:
    """Apply a scoped callback to native full attention."""
    if not callable(hook) or _PRODUCT_MEMORY_HOOK.get() is not None:
        raise RuntimeError("product memory hooks must be callable and cannot nest")
    token = _PRODUCT_MEMORY_HOOK.set(hook)
    try:
        yield
    finally:
        _PRODUCT_MEMORY_HOOK.reset(token)




class MiniMaxH3RMSNorm(nn.RMSNorm):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        from easyswitch_core.inference.fused_kernels import (
            fused_rms_norm,
            h3_inference_fused_kernels_enabled,
        )

        if (
            h3_inference_fused_kernels_enabled()
            and value.is_cuda
            and value.dtype == BF16
            and self.weight.dtype == BF16
        ):
            return fused_rms_norm(value, self.weight, float(self.eps))
        return super().forward(value)


def _norm(size: int, *, eps: float, dtype: torch.dtype = BF16) -> nn.RMSNorm:
    return MiniMaxH3RMSNorm(size, eps=eps, dtype=dtype)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = torch.chunk(value, 2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def modulate_scale_shift(
    value: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    from easyswitch_core.inference.fused_kernels import (
        fused_modulate,
        h3_inference_fused_kernels_enabled,
    )

    if h3_inference_fused_kernels_enabled() and dtype == BF16:
        return fused_modulate(value, shift, scale, indices)
    return (value * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(
        dtype
    )


def modulate_gate(
    value: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    from easyswitch_core.inference.fused_kernels import (
        fused_gate_add,
        h3_inference_fused_kernels_enabled,
    )

    if h3_inference_fused_kernels_enabled() and dtype == BF16:
        return fused_gate_add(value, gate, other, indices)
    return (value + gate.index_select(0, indices) * other).to(dtype)


class MiniMaxH3Rope(nn.Module):
    def __init__(self, inv_freq_len: int) -> None:
        super().__init__()
        self.register_buffer(
            "inv_freq",
            torch.empty(inv_freq_len, dtype=FP32),
            persistent=True,
        )

    def forward(self, img_position_ids: torch.Tensor) -> torch.Tensor:
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(
                f"img_position_ids must be [1, S, 3], got {list(img_position_ids.shape)}"
            )
        position = img_position_ids[0].to(FP32)
        per_axis = position.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        temporal, height, width = per_axis.unbind(dim=1)
        half = torch.cat((temporal, height, width), dim=-1)
        return torch.cat((half, half), dim=-1)


def rope_cos_sin_cache(freqs: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    half = freqs.shape[-1] // 2
    return (
        torch.cat((torch.cos(freqs[:, :half]), torch.sin(freqs[:, :half])), dim=-1)
        .to(dtype=dtype, copy=False)
        .contiguous()
    )


def apply_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = cos_sin_cache.index_select(0, positions.to(torch.long))
    half = selected.shape[-1] // 2
    cos_half, sin_half = selected.split(half, dim=-1)
    cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
    sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)

    from easyswitch_core.inference.fused_kernels import (
        fused_apply_rope,
        h3_inference_fused_kernels_enabled,
    )

    if h3_inference_fused_kernels_enabled():
        return (
            fused_apply_rope(q, cos.squeeze(1), sin.squeeze(1)),
            fused_apply_rope(k, cos.squeeze(1), sin.squeeze(1)),
        )

    def apply(value: torch.Tensor) -> torch.Tensor:
        rotating = value[..., : selected.shape[-1]]
        passthrough = value[..., selected.shape[-1] :]
        return torch.cat((rotating * cos + _rotate_half(rotating) * sin, passthrough), dim=-1)

    return apply(q), apply(k)


def _packed_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_host: tuple[int, ...],
    max_seqlen: int,
    scale: float,
) -> torch.Tensor:
    # The packed layout already carries its canonical host boundaries.  Do not
    # copy the identical device tensor back to CPU for every attention block:
    # that operation synchronizes all preceding CUDA/Ulysses work and can
    # turn an otherwise asynchronous forward into a cross-process stall.
    bounds = tuple(int(item) for item in cu_seqlens_host)
    lengths = tuple(stop - start for start, stop in zip(bounds[:-1], bounds[1:]))
    if (
        len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] != int(q.shape[0])
        or any(length < 0 for length in lengths)
        or max_seqlen != max(lengths, default=0)
    ):
        raise ValueError("packed-attention cumulative lengths are invalid")
    segments: list[torch.Tensor] = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if start == stop:
            continue
        if _INFERENCE_PACKED_DENSE_ATTENTION is None:
            output = F.scaled_dot_product_attention(
                q[start:stop].transpose(0, 1).unsqueeze(0),
                k[start:stop].transpose(0, 1).unsqueeze(0),
                v[start:stop].transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )
            segments.append(output[0].transpose(0, 1))
        else:
            output = _INFERENCE_PACKED_DENSE_ATTENTION(
                q[start:stop].unsqueeze(0),
                k[start:stop].unsqueeze(0),
                v[start:stop].unsqueeze(0),
                softmax_scale=scale,
                causal=False,
                num_splits=1,
            )
            if isinstance(output, tuple):
                output = output[0]
            segments.append(output.squeeze(0))
    if not segments:
        raise ValueError("packed attention has no live segment")
    return torch.cat(segments, dim=0)


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        *,
        context: ParallelContext,
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = arch.timestep_input_dim
        self.proj_in = ColumnParallelLinear(
            arch.timestep_input_dim,
            arch.time_embed_hidden_size,
            bias=True,
            gather_output=False,
            dtype=FP32,
            context=context,
        )
        self.proj_out = RowParallelLinear(
            arch.time_embed_hidden_size,
            arch.time_embed_dim,
            bias=True,
            dtype=FP32,
            context=context,
        )
        self.register_buffer("_frequency_cache", None, persistent=False)



    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        frequencies = self._frequency_cache
        if frequencies is None or frequencies.device != timestep.device:
            frequencies = torch.exp(
                -math.log(10000.0) * torch.arange(half, dtype=FP32, device=timestep.device) / half
            )
            self._frequency_cache = frequencies
        args = timestep.to(FP32)[:, None] * frequencies[None]
        encoded = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        output = self.proj_out(F.silu(self.proj_in(encoded)))
        return output


class MiniMaxH3Attention(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        *,
        context: ParallelContext,
    ) -> None:
        super().__init__()
        if arch.num_attention_heads % context.tp_world_size:
            raise ValueError("MiniMax H3 heads must be divisible by TP")
        self.parallel_context = context
        self.total_num_heads = arch.num_attention_heads
        self.num_heads = self.total_num_heads // context.tp_world_size
        self.head_dim = arch.attention_head_dim
        self.inner_dim = self.total_num_heads * self.head_dim
        self.local_inner_dim = self.num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.layer_name: str | None = None
        self.qkv_proj = MergedColumnParallelLinear(
            arch.hidden_size,
            [self.inner_dim] * 3,
            bias=False,
            gather_output=False,
            dtype=BF16,
            context=context,
        )
        self.q_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.k_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.out_proj = RowParallelLinear(
            self.inner_dim,
            arch.hidden_size,
            bias=False,
            dtype=BF16,
            context=context,
        )

    def forward(
        self,
        value: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens_host: tuple[int, ...],
        max_seqlen: int,
        ulysses_active: bool,
    ) -> torch.Tensor:
        total = value.shape[0]
        qkv = self.qkv_proj(value)
        from easyswitch_core.inference.fused_kernels import (
            fused_qk_norm_rope,
            fused_qkv_qk_norm_rope_,
            h3_fused_qkv_preprocess_enabled,
            h3_sol_engine_fusions_enabled,
        )

        fused_qkv = bool(
            rope_cache is not None
            and h3_fused_qkv_preprocess_enabled()
            and not qkv.requires_grad
            and qkv.is_cuda
            and qkv.dtype == BF16
        )
        if fused_qkv:
            cos_sin_cache, positions = rope_cache
            fused_qkv_qk_norm_rope_(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                cos_sin_cache,
                positions,
                float(self.q_norm.eps),
            )
        q, k, v = qkv.split(self.local_inner_dim, dim=-1)
        q = q.view(total, self.num_heads, self.head_dim)
        k = k.view(total, self.num_heads, self.head_dim)
        v = v.view(total, self.num_heads, self.head_dim)
        if not fused_qkv:
            if rope_cache is not None and h3_sol_engine_fusions_enabled():
                cos_sin_cache, positions = rope_cache
                selected = cos_sin_cache.index_select(0, positions.to(torch.long))
                half = selected.shape[-1] // 2
                cos_half, sin_half = selected.split(half, dim=-1)
                cos = torch.cat((cos_half, cos_half), dim=-1)
                sin = torch.cat((sin_half, sin_half), dim=-1)
                q = fused_qk_norm_rope(q, self.q_norm.weight, cos, sin, float(self.q_norm.eps))
                k = fused_qk_norm_rope(k, self.k_norm.weight, cos, sin, float(self.k_norm.eps))
            else:
                q = self.q_norm(q)
                k = self.k_norm(k)
                if rope_cache is not None:
                    q, k = apply_rope_qk(q, k, *rope_cache)
        if ulysses_active:
            if fused_qkv:
                q, k, v = merged_qkv_sequence_to_heads(
                    qkv,
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                    context=self.parallel_context,
                )
            else:
                q, k, v = packed_qkv_sequence_to_heads(q, k, v, context=self.parallel_context)
        output = _packed_sdpa(
            q, k, v, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen, scale=self.softmax_scale,
        )
        product_hook = _PRODUCT_MEMORY_HOOK.get()
        if product_hook is not None and self.layer_name is not None:
            output = product_hook(
                attention=self, layer_name=f"{self.layer_name}.attn",
                query=q, key=k, value=v, base_output=output,
                rope_cache=rope_cache, cu_seqlens_host=cu_seqlens_host,
                parallel_context=self.parallel_context,
            )
        if ulysses_active:
            output = heads_to_sequence(output, context=self.parallel_context)
        return self.out_proj(output.reshape(total, self.local_inner_dim))


class MiniMaxH3MLP(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        *,
        context: ParallelContext,
    ) -> None:
        super().__init__()
        self.fc1 = MergedColumnParallelLinear(
            arch.hidden_size,
            [arch.ffn_hidden_size] * 2,
            bias=False,
            gather_output=False,
            dtype=BF16,
            context=context,
        )
        self.fc2 = RowParallelLinear(
            arch.ffn_hidden_size,
            arch.hidden_size,
            bias=False,
            dtype=BF16,
            context=context,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        projected = self.fc1(value)
        from easyswitch_core.inference.fused_kernels import (
            fused_swiglu,
            h3_inference_fused_kernels_enabled,
        )

        if h3_inference_fused_kernels_enabled():
            return self.fc2(fused_swiglu(projected))
        gate, up = projected.chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)


class MiniMaxH3AdalnProj(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        out_features: int,
        *,
        expand_ratio: int,
        modality_num: int,
        context: ParallelContext,
    ) -> None:
        super().__init__()
        if out_features != expand_ratio * arch.hidden_size * modality_num:
            raise ValueError("MiniMax H3 AdaLN output contract differs")
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = arch.hidden_size
        self.parallel_context = context
        self.linear = ColumnParallelLinear(
            arch.time_embed_dim,
            out_features,
            bias=True,
            gather_output=False,
            dtype=BF16,
            context=context,
        )



    def project_local(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear(value)

    def split_output(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rows = value.shape[0]
        value = value.view(rows * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(value.chunk(self.expand_ratio, dim=-1))

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        projected = tp_all_gather(self.project_local(value), context=self.parallel_context)
        output = self.split_output(projected)
        return output


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(self, arch: MiniMaxH3Architecture, *, context: ParallelContext) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.attn = MiniMaxH3Attention(arch, context=context)
        self.mlp = MiniMaxH3MLP(arch, context=context)

    def forward(
        self,
        value: torch.Tensor,
        *,
        cu_seqlens_host: tuple[int, ...],
        max_seqlen: int,
    ) -> torch.Tensor:
        value = value + self.attn(
            self.norm1(value),
            rope_cache=None,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=False,
        )
        return value + self.mlp(self.norm2(value))


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(self, arch: MiniMaxH3Architecture, *, context: ParallelContext) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            MiniMaxH3TokenRefinerBlock(arch, context=context)
            for _ in range(arch.token_refiner_num_layers)
        )
        self.final_norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)

    def forward(
        self,
        value: torch.Tensor,
        *,
        cu_seqlens_host: tuple[int, ...],
        max_seqlen: int,
    ) -> torch.Tensor:
        for block in self.blocks:
            value = block(
                value,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
            )
        return self.final_norm(value)


class MiniMaxH3DiTBlock(nn.Module):
    def __init__(self, arch: MiniMaxH3Architecture, *, context: ParallelContext) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.attn = MiniMaxH3Attention(arch, context=context)
        self.mlp = MiniMaxH3MLP(arch, context=context)
        self.adaln_proj = MiniMaxH3AdalnProj(
            arch,
            arch.adaln_out_features,
            expand_ratio=6,
            modality_num=MINIMAX_H3_ADALN_MODALITY_NUM,
            context=context,
        )

    def forward(
        self,
        value: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens_host: tuple[int, ...],
        max_seqlen: int,
    ) -> torch.Tensor:
        parameters = self.adaln_proj(adaln_input)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = parameters
        from easyswitch_core.inference.fused_kernels import (
            fused_residual_gate_rms_norm_modulate,
            fused_rms_norm_modulate,
            h3_sol_engine_fusions_enabled,
        )

        sol_fusions = h3_sol_engine_fusions_enabled()
        residual = value
        hidden = (
            fused_rms_norm_modulate(
                value,
                self.norm1.weight,
                scale_msa,
                shift_msa,
                combined_indices,
                float(self.norm1.eps),
            )
            if sol_fusions
            else modulate_scale_shift(
                self.norm1(value),
                shift_msa,
                scale_msa,
                combined_indices,
                dtype=BF16,
            )
        )
        hidden = self.attn(
            hidden,
            rope_cache=rope_cache,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=True,
        )
        if sol_fusions:
            value, hidden = fused_residual_gate_rms_norm_modulate(
                residual,
                hidden,
                gate_msa,
                self.norm2.weight,
                scale_mlp,
                shift_mlp,
                combined_indices,
                float(self.norm2.eps),
            )
        else:
            value = modulate_gate(residual, gate_msa, hidden, combined_indices, dtype=BF16)
            hidden = modulate_scale_shift(
                self.norm2(value),
                shift_mlp,
                scale_mlp,
                combined_indices,
                dtype=BF16,
            )
        residual = value
        return modulate_gate(
            residual,
            gate_mlp,
            self.mlp(hidden),
            combined_indices,
            dtype=BF16,
        )


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(self, arch: MiniMaxH3Architecture, *, context: ParallelContext) -> None:
        super().__init__()
        self.norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)
        self.adaln_proj = MiniMaxH3AdalnProj(
            arch,
            arch.final_adaln_out_features,
            expand_ratio=2,
            modality_num=1,
            context=context,
        )
        self.video_out = ColumnParallelLinear(
            arch.hidden_size,
            arch.video_row_width,
            bias=True,
            gather_output=False,
            dtype=FP32,
            context=context,
        )
        self.audio_out = ColumnParallelLinear(
            arch.hidden_size,
            arch.audio_latent_channels,
            bias=True,
            gather_output=False,
            dtype=FP32,
            context=context,
        )

    def forward_audio_only(
        self,
        value: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Project only audio velocity for the Base teacher pass."""

        shift, scale = self.adaln_proj(adaln_input)
        hidden = modulate_scale_shift(
            self.norm(value), shift, scale, inverse_indices, dtype=BF16
        ).to(FP32)
        return self.audio_out(hidden)

    def forward_video_only(
        self,
        value: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Project only video velocity when audio is supplied by Base10."""

        shift, scale = self.adaln_proj(adaln_input)
        hidden = modulate_scale_shift(
            self.norm(value), shift, scale, inverse_indices, dtype=BF16
        ).to(FP32)
        return self.video_out(hidden)


