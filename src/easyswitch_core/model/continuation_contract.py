# Adapted for EasySwitch inference.
"""Last-frame and stereo-audio continuation for the reference-conditioned model.

This is request-local, full-attention generation with a carried image and
one second of clean audio, not persistent Transformer KV memory.  Image
references, a real target first frame, and audio history have distinct
timesteps.  Only the reference-image prefix is removed before video decode.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .architecture import MINIMAX_H3_ADALN_MODALITY_NUM, MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
from .denoise import MiniMaxH3DenoiseBranch
from .native_image_condition import tensor_sha256
from .packed_tokens import minimax_h3_patchify_video_latent
from .ref2va_contract import (
    CONDITION_TIMESTEP, augment_ref2va_reference_rows, build_ref2va_packed_sequence,
)

AUDIO_HISTORY_PER_CHANNEL = 40


def build_continuation_packed_sequence(
    *, text_token_tags: torch.Tensor, reference_shapes: Sequence[Sequence[int]],
    latent_t: int, latent_h: int, latent_w: int, audio_t: int,
    previous_audio_t: int = 0, target_first_frame: bool = False,
    alignment: int = MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
) -> dict[str, Any]:
    """Pack Qwen | image refs | history L/R | target audio L/R | target video.

    ``previous_audio_t`` is either zero or 40 *per stereo channel*.  The
    historical rows form one contiguous frozen prefix in audio output order,
    even though history and target are each independently channel-major.
    Current AV retains native Ref2VA's local rotary origin; only audio history receives
    earlier times.  A fixed first target frame still belongs to video output.
    """
    if (isinstance(previous_audio_t, bool) or not isinstance(previous_audio_t, int)
            or previous_audio_t not in (0, AUDIO_HISTORY_PER_CHANNEL)):
        raise ValueError("audio history must be zero or 40 latent frames per channel")
    if not isinstance(target_first_frame, bool):
        raise TypeError("target_first_frame must be bool")
    packed = build_ref2va_packed_sequence(
        text_token_tags=text_token_tags, reference_shapes=reference_shapes,
        latent_t=latent_t, latent_h=latent_h, latent_w=latent_w, audio_t=audio_t,
        alignment=alignment)
    nref = int(packed["num_condition_video_rows"])
    first_rows = (latent_h // 2) * (latent_w // 2) if target_first_frame else 0
    if first_rows:
        # The original target and its output position remain intact; only its
        # first latent frame is excluded from the Euler update.
        packed["img_update_mask"][nref:nref + first_rows] = False
    if previous_audio_t:
        extra = 2 * previous_audio_t
        at = int(packed["audio_pos"][0])
        used = int(packed["cu_seqlens"][1])
        new_used = used + extra
        seq_len = ((new_used + alignment - 1) // alignment) * alignment
        old_grid, old_tags = packed["img_position_ids"], packed["token_tags"]
        grid = torch.zeros(seq_len, 3, dtype=old_grid.dtype)
        tags = torch.full((seq_len,), -1, dtype=old_tags.dtype)
        grid[:at] = old_grid[:at]
        tags[:at] = old_tags[:at]
        grid[at + extra:new_used] = old_grid[at:used]
        tags[at + extra:new_used] = old_tags[at:used]
        origin = float(packed["target_media_time_origin"])
        history_times = torch.arange(previous_audio_t, dtype=grid.dtype) + origin - previous_audio_t
        for channel in range(2):
            rows = slice(at + channel * previous_audio_t, at + (channel + 1) * previous_audio_t)
            grid[rows, 0] = history_times
            # Preserve the two native stereo spatial coordinates exactly.
            grid[rows, 1:] = old_grid[at + channel * audio_t, 1:]
        tags[at:at + extra] = 2
        packed.update(
            seq_len=seq_len, img_position_ids=grid, token_tags=tags,
            img_pos=packed["img_pos"] + (packed["img_pos"] >= at).to(torch.long) * extra,
            audio_pos=torch.arange(at, at + extra + 2 * audio_t),
            audio_update_mask=torch.cat((torch.zeros(extra, dtype=torch.bool),
                                         torch.ones(2 * audio_t, dtype=torch.bool))),
            cu_seqlens=torch.tensor([0, new_used, seq_len], dtype=torch.int32),
            num_condition_audio_rows=extra,
        )
    packed.update(
        continuation_image_reference_rows=nref,
        continuation_first_frame_rows=first_rows,
        continuation_audio_history_per_channel=previous_audio_t,
        continuation_mode="request_local_last_frame_and_audio_history_no_persistent_KV",
    )
    return packed


class ContinuationDenoiseBranch(MiniMaxH3DenoiseBranch):
    """Distinguish Ref2VA image anchors from exact clean continuation anchors."""

    def __init__(self, *, packed: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(packed=packed, **kwargs)
        nref = int(packed["continuation_image_reference_rows"])
        first = int(packed["continuation_first_frame_rows"])
        history = int(packed["continuation_audio_history_per_channel"])
        if (nref != int(packed["num_condition_video_rows"])
                or self.img_target_start != nref + first
                or self.audio_ref_seq_idx.numel() != 2 * history
                or not torch.all(~self.img_update_mask[:nref + first])
                or not torch.all(self.img_update_mask[nref + first:])):
            raise ValueError("Continuation anchor metadata and update masks disagree")
        self.image_reference_seq_idx = self.img_pos_dev[:nref]
        self.first_frame_seq_idx = self.img_pos_dev[nref:nref + first]

    def prepare_timestep_plan(
        self, *, video_timesteps: list[float], audio_timesteps: list[float],
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if len(video_timesteps) != len(audio_timesteps):
            raise ValueError("video/audio timestep plans must have equal length")
        plan = []
        for video_t, audio_t in zip(video_timesteps, audio_timesteps):
            if not (math.isfinite(video_t) and math.isfinite(audio_t)
                    and 0 <= video_t <= 1 and 0 <= audio_t <= 1):
                raise ValueError("H3 timesteps must be finite and in [0,1]")
            rows = torch.full((self.seq_len,), float(video_t), dtype=torch.float32,
                              device=self.img_pos_dev.device)
            rows[self.audio_target_seq_idx] = float(audio_t)
            rows[self.image_reference_seq_idx] = max(float(video_t), CONDITION_TIMESTEP)
            rows[self.first_frame_seq_idx] = 1.0
            rows[self.audio_ref_seq_idx] = 1.0
            unique, inverse = torch.unique(rows, sorted=True, return_inverse=True)
            combined = (self.block_token_tags
                        + MINIMAX_H3_ADALN_MODALITY_NUM * inverse[self.local_row_slice])
            plan.append((unique, inverse, combined))
        return plan


def _cpu_rows(value: torch.Tensor, *, rows: int, width: int, label: str) -> torch.Tensor:
    if (not isinstance(value, torch.Tensor) or value.ndim != 2
            or tuple(value.shape) != (rows, width) or not value.is_floating_point()
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f"{label} must be finite floating [{rows},{width}] rows")
    return value.detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()


def make_continuation_inputs(
    *, clean_reference_rows: torch.Tensor, condition_shapes: Sequence[Sequence[int]],
    geometry: Mapping[str, Any], width: int, height: int, text_token_tags: torch.Tensor,
    seed: int, first_frame_rows: torch.Tensor | None = None,
    previous_audio_rows: torch.Tensor | None = None,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, dict[str, str]]:
    """Build CPU inputs without advancing native Ref2VA's target-noise RNG differently.

    Draw the complete target video noise and then stereo target audio noise,
    even when the first target video frame will be replaced.  Image-reference
    augmentation uses its separate existing per-reference RNG.  Audio history
    must already be packed as [left40, right40], not [left40+target,right40+target].
    Returned video rows include references and the real first target frame;
    decode removes exactly ``packed['num_condition_video_rows']`` rows.
    """
    if (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError("seed must be a nonnegative integer")
    if (any(isinstance(x, bool) or not isinstance(x, int) for x in (width, height))
            or min(width, height) < 32 or width % 32 or height % 32):
        raise ValueError("width/height must be positive multiples of 32")
    t, audio_t = geometry["latent_t"], geometry["audio_t"]
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (t, audio_t)):
        raise ValueError("geometry latent_t/audio_t must be positive integers")
    latent_h, latent_w = height // 16, width // 16
    first_count = (latent_h // 2) * (latent_w // 2)
    previous = None if previous_audio_rows is None else _cpu_rows(
        previous_audio_rows, rows=2 * AUDIO_HISTORY_PER_CHANNEL, width=32, label="previous_audio_rows")
    first = None if first_frame_rows is None else _cpu_rows(
        first_frame_rows, rows=first_count, width=96, label="first_frame_rows")
    packed = build_continuation_packed_sequence(
        text_token_tags=text_token_tags, reference_shapes=condition_shapes,
        latent_t=t, latent_h=latent_h, latent_w=latent_w, audio_t=audio_t,
        previous_audio_t=AUDIO_HISTORY_PER_CHANNEL if previous is not None else 0,
        target_first_frame=first is not None)
    clean = _cpu_rows(clean_reference_rows, rows=packed["num_condition_video_rows"],
                      width=96, label="clean_reference_rows")
    references = augment_ref2va_reference_rows(
        clean, condition_shapes=condition_shapes, target_latent_t=t, seed=seed)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    target = minimax_h3_patchify_video_latent(
        torch.randn(1, 24, t, latent_h, latent_w, generator=rng), patch_size=(1, 2, 2))
    target_audio = torch.randn(2, audio_t, 32, generator=rng).reshape(-1, 32)
    if first is not None:
        target[:first_count] = first
    video = torch.cat((references, target))
    audio = target_audio if previous is None else torch.cat((previous, target_audio))
    hashes = {
        "condition_tags": tensor_sha256(text_token_tags),
        "references": tensor_sha256(references),
        "initial_video": tensor_sha256(video), "initial_audio": tensor_sha256(audio),
        "initial_target_audio": tensor_sha256(target_audio),
    }
    if first is not None:
        hashes["first_frame"] = tensor_sha256(first)
    if previous is not None:
        hashes["previous_audio"] = tensor_sha256(previous)
    return packed, video, audio, hashes


__all__ = [
    "AUDIO_HISTORY_PER_CHANNEL", "ContinuationDenoiseBranch",
    "build_continuation_packed_sequence", "make_continuation_inputs",
]
