# Adapted for EasySwitch inference.
# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
# Adapted for EasySwitch native reference conditioning, 2026.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native H3 image-reference layout, geometry and noise augmentation.

Layout, geometry, timestep and Euler arithmetic are adapted from:
https://github.com/huggingface/diffusers/blob/main/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py
https://github.com/huggingface/diffusers/blob/main/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py
https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_minimax_h3.py

The default augmentation RNG follows SGLang's dependent-noise policy:
https://github.com/sgl-project/sglang/blob/main/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py

"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .architecture import MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
from .packed_tokens import minimax_h3_patchify_video_latent

CONDITION_TIMESTEP = 0.999
_FRAME_RESCALE = 5.0 / 3.0
_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)


def resolve_ref2va_geometry(requested_num_frames: int, *, fps: float = 24.0) -> dict[str, Any]:
    """Snap pixel frames up to 17*n+5, then derive native AV latent lengths.

    A request for 120 frames resolves to 124 pixel frames, 37 video latent
    frames and 207 audio latent frames per stereo channel. Any final 120-frame
    delivery resampling/cropping is a separate, explicitly recorded operation.
    """
    if isinstance(requested_num_frames, bool) or not isinstance(requested_num_frames, int):
        raise TypeError("requested_num_frames must be an integer")
    if requested_num_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("frame count and fps must be positive")
    aligned = requested_num_frames
    while aligned % 17 != 5:
        aligned += 1
    return {
        "requested_num_frames": requested_num_frames,
        "aligned_num_frames": aligned,
        "num_frames": aligned,
        "latent_t": ((aligned - 5) // 17) * 5 + 2,
        "audio_t": int(round(aligned / fps * 40)),
        "fps": float(fps),
        "native_duration_seconds": aligned / fps,
    }


def _image_shapes(shapes: Sequence[Sequence[int]]) -> list[tuple[int, int, int]]:
    values = []
    if not 1 <= len(shapes) <= 9:
        raise ValueError("the image-only contract requires between one and nine references")
    for shape in shapes:
        if len(shape) != 3:
            raise ValueError("reference_shapes entries must be (latent_t, latent_h, latent_w)")
        if any(isinstance(x, bool) or int(x) != x for x in shape):
            raise ValueError("reference latent dimensions must be integers")
        t, h, w = (int(x) for x in shape)
        if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
            raise ValueError("image references need latent_t=1 and positive even spatial dimensions")
        values.append((t, h, w))
    return values


def _frame_grid(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    sqrt_area = np.sqrt(height * width)
    axes = []
    for dim in (height, width):
        ratio = dim / sqrt_area
        left = (1.0 - ratio) / 2.0
        axes.append(torch.from_numpy(np.linspace(left, left + ratio, dim // 2,
                                                endpoint=False) * 32).to(torch.float64))
    mesh = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([axis.reshape(-1) for axis in mesh], dim=-1), axes[1]


def build_ref2va_packed_sequence(
    *, text_token_tags: torch.Tensor, reference_shapes: Sequence[Sequence[int]],
    latent_t: int, latent_h: int, latent_w: int, audio_t: int,
    audio_channel: int = 2, alignment: int = MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
) -> dict[str, Any]:
    """Build [joint Qwen rows | image refs | target audio | target video | pad].

    Qwen vision-block rows (including start/end tokens) must already carry tag
    0, label/prompt rows tag 1. All joint hidden states belong to ``text_pos``
    for the context projection even when their modality tag is video.
    Each reference retains its own spatial geometry and advances the shared
    rotary clock by ONE, irrespective of its number of spatial tokens.

    ``img_pos`` and the output head cover refs+target, in that order;
    ``img_update_mask`` freezes the entire reference prefix during sampling.
    """
    shapes = _image_shapes(reference_shapes)
    if (text_token_tags.ndim != 1 or text_token_tags.dtype != torch.long
            or not text_token_tags.numel()
            or not bool(((text_token_tags == 0) | (text_token_tags == 1)).all())):
        raise ValueError("text_token_tags must be nonempty long Qwen row tags (0 vision / 1 text)")
    dims = (latent_t, latent_h, latent_w, audio_t, audio_channel, alignment)
    if any(isinstance(x, bool) or int(x) != x or x <= 0 for x in dims):
        raise ValueError("target dimensions, audio channels and alignment must be positive integers")
    if latent_h % 2 or latent_w % 2 or audio_channel != 2:
        raise ValueError("the native image-only Ref2VA contract requires even latent H/W and stereo audio")
    text_len = int(text_token_tags.numel())
    ref_counts = [t * (h // 2) * (w // 2) for t, h, w in shapes]
    ref_rows = sum(ref_counts)
    target_rows = latent_t * (latent_h // 2) * (latent_w // 2)
    audio_rows = audio_t * audio_channel
    used = text_len + ref_rows + audio_rows + target_rows
    seq_len = ((used + alignment - 1) // alignment) * alignment
    grid = torch.zeros(seq_len, 3, dtype=torch.float64)
    grid[:text_len, 0] = torch.arange(text_len, dtype=torch.float64)
    tags = torch.full((seq_len,), -1, dtype=torch.long)
    tags[:text_len] = text_token_tags.cpu()
    cursor = text_len
    rotary_time = float(text_len)
    slices = []
    origins = []
    for (_, h, w), count in zip(shapes, ref_counts):
        rows = slice(cursor, cursor + count)
        slices.append((rows.start, rows.stop))
        origins.append(rotary_time)
        frame, _ = _frame_grid(h, w)
        grid[rows, 0] = rotary_time
        grid[rows, 1:] = frame
        tags[rows] = 0
        cursor = rows.stop
        rotary_time += 1.0
    audio_start = cursor
    video_start = audio_start + audio_rows
    frame, width_grid = _frame_grid(latent_h, latent_w)
    audio_time = rotary_time + torch.arange(audio_t, dtype=torch.float64)
    grid[audio_start:video_start, 0] = audio_time.repeat(audio_channel)
    grid[audio_start:audio_start + audio_t, 2] = float(width_grid[0])
    grid[audio_start + audio_t:video_start, 2] = float(width_grid[-1])
    spans = torch.tensor([_FRAME_RESCALE * _FRAMES_PER_LATENT[i % 5]
                          for i in range(latent_t)], dtype=torch.float64)
    video_time = rotary_time + torch.cat((torch.zeros(1, dtype=torch.float64),
                                         spans[:-1].cumsum(0)))
    grid[video_start:used, 0] = video_time.repeat_interleave(frame.shape[0])
    grid[video_start:used, 1:] = frame.repeat(latent_t, 1)
    tags[audio_start:video_start] = 2
    tags[video_start:used] = 0
    img_pos = torch.cat((torch.arange(text_len, text_len + ref_rows),
                         torch.arange(video_start, used)))
    return {
        "seq_len": seq_len, "img_pos": img_pos,
        "audio_pos": torch.arange(audio_start, video_start),
        "text_pos": torch.arange(text_len), "img_position_ids": grid,
        "token_tags": tags, "cu_seqlens": torch.tensor([0, used, seq_len], dtype=torch.int32),
        "img_update_mask": torch.cat((torch.zeros(ref_rows, dtype=torch.bool),
                                       torch.ones(target_rows, dtype=torch.bool))),
        "num_condition_video_rows": ref_rows, "num_condition_audio_rows": 0,
        "reference_shapes": shapes, "reference_row_slices": slices,
        "reference_rotary_origins": origins, "target_media_time_origin": rotary_time,
        "target_video_rows": target_rows, "target_audio_rows": audio_rows,
        "attention_contract": "full_noncausal_bidirectional_self_attention_no_streaming_hook",
    }


def augment_ref2va_reference_rows(
    clean_rows: torch.Tensor, *, condition_shapes: Sequence[Sequence[int]],
    target_latent_t: int, seed: int, noise_aug: float = CONDITION_TIMESTEP,
) -> torch.Tensor:
    """Fixed visual-anchor RF mix using SGLang's per-reference CPU RNG recipe.

    For each image, restart a CPU generator with ``seed``, draw a complete
    [1,24,target_latent_t+number_of_images,H,W] noise tensor and take its first
    frame. This cannot be replaced with randn_like(packed_rows) without
    changing the random-variable ordering. Artifacts remain clean/reusable;
    call once before the loop, then hold the resulting tensor fixed.
    """
    shapes = _image_shapes(condition_shapes)
    if not 0 <= noise_aug <= 1 or not math.isfinite(noise_aug):
        raise ValueError("noise_aug must be a finite value in [0,1]")
    if isinstance(target_latent_t, bool) or int(target_latent_t) != target_latent_t or target_latent_t <= 0:
        raise ValueError("target_latent_t must be a positive integer")
    expected = sum(t * (h // 2) * (w // 2) for t, h, w in shapes)
    if (clean_rows.ndim != 2 or list(clean_rows.shape) != [expected, 96]
            or not clean_rows.is_floating_point() or not bool(torch.isfinite(clean_rows).all())):
        raise ValueError("clean visual reference rows must be finite [reference_rows,96]")
    clean = clean_rows.detach().to(device="cpu", dtype=torch.float32)
    parts = []
    offset = 0
    timestep = torch.tensor(noise_aug, dtype=torch.float32)
    for t, h, w in shapes:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(1, 24, target_latent_t + len(shapes), h, w,
                            generator=generator, dtype=torch.float32)[:, :, :t]
        noise_rows = minimax_h3_patchify_video_latent(noise, patch_size=[1, 2, 2])
        count = noise_rows.shape[0]
        parts.append(timestep * clean[offset:offset + count] + (1.0 - timestep) * noise_rows)
        offset += count
    return torch.cat(parts, dim=0).to(device=clean_rows.device).contiguous()
