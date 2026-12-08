# Adapted for EasySwitch inference.
# H3 streaming inference modifications by the Alibaba TaoLive AIGC Team, 2026.
# Licensed under the MiniMax H3 Community License Agreement; see LICENSE.
"""Decode native MiniMax H3 audio and video latents on a single GPU."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import torch

from .components import (
    configure_bundled_video_vae_tile_parallel,
    load_bundled_audio_vae,
    load_bundled_video_vae,
    read_component_config,
)


def _reverse_normalize(
    latent: torch.Tensor,
    *,
    mean_values: list[float],
    std_values: list[float],
) -> torch.Tensor:
    mean = torch.as_tensor(mean_values, dtype=latent.dtype, device=latent.device)
    std = torch.as_tensor(std_values, dtype=latent.dtype, device=latent.device)
    if mean.ndim != 1 or mean.shape != std.shape or int(latent.shape[1]) != int(mean.numel()):
        raise ValueError("H3 VAE latent normalization geometry differs")
    shape = [1] * latent.ndim
    shape[1] = int(mean.numel())
    return latent * std.view(shape) + mean.view(shape)


def _canonical_video(
    frames: torch.Tensor,
    *,
    batch_size: int,
    preserve_dtype: bool = False,
) -> torch.Tensor:
    if frames.ndim == 4:
        frames = frames.reshape(batch_size, -1, *frames.shape[1:]).transpose(1, 2)
    if frames.ndim != 5 or int(frames.shape[0]) != batch_size:
        raise ValueError(f"unexpected decoded H3 video shape {tuple(frames.shape)}")
    if preserve_dtype:
        return frames.contiguous()
    return frames.float().contiguous()


class H3LatentDecoder:
    """Preloaded decoder for one-shot native audio-video publication."""

    def __init__(
        self,
        *,
        video_vae_root: Path,
        audio_vae_root: Path,
        video_parallel_group: Any | None = None,
        video_parallel_rank: int = 0,
        video_parallel_world_size: int = 1,
        load_audio: bool = True,
    ) -> None:
        self.video_parallel_group = video_parallel_group
        self.video_parallel_rank = video_parallel_rank
        self.video_parallel_world_size = video_parallel_world_size
        self.video_config = read_component_config(video_vae_root)
        self.audio_config = read_component_config(audio_vae_root) if load_audio else None
        self.video_vae = (
            load_bundled_video_vae(
                video_vae_root,
                tile_parallel_group=video_parallel_group,
                tile_parallel_rank=video_parallel_rank,
                tile_parallel_world_size=video_parallel_world_size,
            )
            .cpu()
            .eval()
        )
        self.audio_vae = load_bundled_audio_vae(audio_vae_root).cpu().eval() if load_audio else None
        self._keep_video_vae_on_device_after_decode = False
        self.last_video_decode_receipt: dict[str, Any] | None = None

    def enable_video_vae_batched_tiles(self) -> None:
        """Batch spatial tiles with the bundled VAE's native stack path."""

        self.video_vae.model.stack_tiling = True

    def enable_video_vae_keep_on_device_after_decode(self) -> None:
        self._keep_video_vae_on_device_after_decode = True

    def enable_video_vae_cpu_temporal_output(self) -> None:
        """Keep the assembled decoded video on CPU while VAE tiles stay on CUDA."""

        video_vae = self.video_vae.model
        retain_full_output = self.video_parallel_rank == 0

        def decode_temporal_streaming(
            active_vae: Any,
            z: torch.Tensor,
            z_head: torch.Tensor | None,
            z_tail: torch.Tensor | None,
            num_chunks: int,
            pad_tokens: int,
            temporal_cat_dtype: torch.dtype | None,
        ) -> torch.Tensor:
            total_frames, pad_frames, output_frames = active_vae._decode_temporal_output_frame_plan(
                z, z_head, z_tail, num_chunks, pad_tokens
            )
            if output_frames <= 0:
                raise ValueError(
                    "decode_temporal streaming planned non-positive "
                    f"output_frames={output_frames} total_frames={total_frames} "
                    f"pad_frames={pad_frames}"
                )

            retained_output_frames = output_frames if retain_full_output else 1

            chunk_dec = active_vae.tokens_chunk_size * active_vae.vae_ratio_t
            split_count = int(active_vae.token_drop > 0) + 1
            decoded = None
            return_frame = None
            decoded_overlap = None
            write_pos = 0
            logical_frames = 0
            dropped_frames = 0

            def write_part(part: torch.Tensor) -> None:
                nonlocal decoded, return_frame, write_pos
                nonlocal logical_frames, dropped_frames
                part_frames = int(part.shape[2])
                if part_frames <= 0:
                    return
                logical_frames += part_frames
                if retain_full_output and decoded is None:
                    output_shape = list(part.shape)
                    output_shape[2] = retained_output_frames
                    decoded = torch.empty(
                        output_shape,
                        dtype=part.dtype,
                        device=torch.device("cpu"),
                    )
                remaining = output_frames - write_pos
                copy_frames = min(part_frames, max(0, remaining))
                if copy_frames > 0:
                    if retain_full_output:
                        host_part = part[:, :, :copy_frames].detach().to(device=torch.device("cpu"))
                        assert decoded is not None
                        decoded[:, :, write_pos : write_pos + copy_frames, :, :].copy_(host_part)
                        del host_part
                    elif return_frame is None:
                        return_frame = (
                            part[:, :, :1].detach().to(device=torch.device("cpu")).contiguous()
                        )
                    write_pos += copy_frames
                dropped_frames += part_frames - copy_frames

            for chunk_index in range(num_chunks):
                token_start = chunk_index * active_vae.tokens_chunk_size
                token_end = token_start + active_vae.tokens_chunk_size + active_vae.token_overlap
                clip_z = z[:, :, token_start:token_end, :, :]
                if chunk_index == 0 and z_head is not None:
                    clip_z = torch.cat([z_head, clip_z], dim=2)
                if chunk_index == num_chunks - 1 and z_tail is not None:
                    clip_z = torch.cat([clip_z, z_tail], dim=2)

                clip_decoded = active_vae._adaptive_decode(clip_z)
                if temporal_cat_dtype is not None and clip_decoded.dtype != temporal_cat_dtype:
                    clip_decoded = clip_decoded.to(temporal_cat_dtype)
                if clip_decoded.device != z.device:
                    clip_decoded = clip_decoded.to(z.device)

                decoded_tail = None
                if chunk_index == 0 and z_head is not None:
                    write_part(
                        clip_decoded[
                            :,
                            :,
                            active_vae.vae_ratio_t - 1 : active_vae.vae_ratio_t,
                            :,
                            :,
                        ]
                    )
                    clip_decoded = clip_decoded[:, :, active_vae.vae_ratio_t :, :, :]
                if chunk_index == num_chunks - 1 and z_tail is not None:
                    decoded_tail = clip_decoded[:, :, -1:, :, :]
                    clip_decoded = clip_decoded[:, :, : -active_vae.vae_ratio_t, :, :]

                for split_index in range(split_count):
                    frame_start = split_index * chunk_dec
                    frame_end = min(frame_start + chunk_dec, int(clip_decoded.shape[2]))
                    clip_chunk = clip_decoded[:, :, frame_start:frame_end, :, :]
                    clip_chunk = clip_chunk[:, :, active_vae.frame_pre_padding :, :, :]
                    if split_index == 0:
                        if decoded_overlap is not None:
                            clip_chunk = active_vae.blend(
                                decoded_overlap,
                                clip_chunk,
                                active_vae.frame_overlap,
                                dim=-3,
                            )
                            decoded_overlap = None
                        write_part(clip_chunk)
                    else:
                        decoded_overlap = clip_chunk.contiguous()

                if chunk_index == num_chunks - 1:
                    if decoded_overlap is not None:
                        write_part(decoded_overlap)
                        decoded_overlap = None
                    if decoded_tail is not None:
                        write_part(decoded_tail)
                del clip_decoded, clip_z

            if retain_full_output and decoded is None:
                raise RuntimeError("decode_temporal streaming produced no output tensor")
            if not retain_full_output and return_frame is None:
                raise RuntimeError("decode_temporal streaming produced no return frame")
            if (
                logical_frames != total_frames
                or dropped_frames != pad_frames
                or write_pos != output_frames
            ):
                raise RuntimeError(
                    "decode_temporal streaming frame plan mismatch: "
                    f"logical_frames={logical_frames} total_frames={total_frames} "
                    f"dropped_frames={dropped_frames} pad_frames={pad_frames} "
                    f"write_pos={write_pos} output_frames={output_frames}"
                )
            return decoded if retain_full_output else return_frame

        video_vae._decode_temporal_streaming = types.MethodType(
            decode_temporal_streaming,
            video_vae,
        )

    def decode_video(
        self,
        *,
        video_latents: torch.Tensor,
        device: torch.device,
        offload_after_decode: bool | None = None,
    ) -> torch.Tensor:
        if offload_after_decode is None:
            offload_after_decode = not self._keep_video_vae_on_device_after_decode
        self.last_video_decode_receipt = None
        video_vae = self.video_vae.to(device).eval()
        try:
            configure_bundled_video_vae_tile_parallel(
                video_vae,
                group=self.video_parallel_group,
                rank=self.video_parallel_rank,
                world_size=self.video_parallel_world_size,
            )
            visual = _reverse_normalize(
                video_latents.to(device=device, dtype=torch.float32),
                mean_values=self.video_config["latents_mean"],
                std_values=self.video_config["latents_std"],
            )
            prepare = getattr(video_vae, "prepare_decoder_autocast_weights", None)
            if callable(prepare):
                prepare(torch.float16)
            with (
                torch.inference_mode(),
                torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ),
            ):
                frames = video_vae.decode_base(visual)
                frames = video_vae.processor.revert_tensor(frames)
            self.last_video_decode_receipt = {"mode": "single_gpu_spatial_tiles"}
            return _canonical_video(frames, batch_size=int(video_latents.shape[0])).cpu()
        finally:
            if offload_after_decode:
                self.video_vae.cpu()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    def decode_audio(
        self,
        *,
        audio_latents: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        if self.audio_vae is None or self.audio_config is None:
            raise RuntimeError("H3 audio VAE decoder is not loaded on this rank")
        audio_vae = self.audio_vae.to(device).eval()
        try:
            audio = _reverse_normalize(
                audio_latents.to(device=device, dtype=torch.float32),
                mean_values=self.audio_config["latents_mean"],
                std_values=self.audio_config["latents_std"],
            )
            with torch.inference_mode():
                waveform = audio_vae.decode(audio)
            if waveform.ndim != 3 or int(waveform.shape[1]) != 1:
                raise ValueError(f"unexpected decoded H3 audio shape {tuple(waveform.shape)}")
            waveform = waveform.permute(1, 0, 2).contiguous().float().cpu()
            return waveform, int(audio_vae.sample_rate)
        finally:
            self.audio_vae.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()
