# Adapted for EasySwitch inference.
# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
# Adapted for EasySwitch native reference conditioning, 2026.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Encode independent native H3 image references into reusable clean rows.

The conditioning contract follows ``encode_vae_condition`` in the official
Diffusers MiniMax H3 encoders.py: ImageNet pixel normalization, posterior
sampling with a fresh seed 42, FP16 rounding BEFORE latent normalization,
then a (1,2,2) patchify. The bundled checkpoint's encode_images API performs
the pixel preprocessing and spatial-only image encoding itself.

Source:
https://github.com/huggingface/diffusers/blob/main/src/diffusers/modular_pipelines/minimax_h3/encoders.py

Each reference keeps its aspect ratio inside the requested bounding box, rounded
to multiples of 32. The encoder stores clean rows; the sampler adds noise.
"""
from __future__ import annotations

from .native_image_condition import sha256_file

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


def prepare_reference_pixels(
    image: Path, *, width: int, height: int,
) -> tuple[Image.Image, dict[str, Any]]:
    """Preserve display aspect, fit a box, round each axis to a 32px multiple."""
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 32 for x in (width, height)):
        raise ValueError("reference width/height bounding box must be integers >=32")
    image = Path(image).resolve(strict=True)
    with Image.open(image) as source:
        raw_size = list(source.size)
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        display_size = list(rgb.size)
        scale = min(width / rgb.width, height / rgb.height)
        resolved_w = max(32, round(rgb.width * scale / 32) * 32)
        resolved_h = max(32, round(rgb.height * scale / 32) * 32)
        prepared = rgb.resize((resolved_w, resolved_h), Image.Resampling.LANCZOS)
    source_ratio = display_size[0] / display_size[1]
    resolved_ratio = resolved_w / resolved_h
    return prepared, {
        "source_image": str(image), "image_sha256": sha256_file(image),
        "source_raw_size": raw_size, "source_display_size": display_size,
        "requested_bounding_box": [width, height], "prepared_size": [resolved_w, resolved_h],
        "preprocessing": "EXIF transpose; RGB; aspect-preserving fit; nearest 32px axes; Lanczos",
        "center_crop": False, "letterbox": False, "intentional_aspect_stretch": False,
        "aspect_ratio_relative_rounding_error": abs(resolved_ratio / source_ratio - 1.0),
        "pixels_sha256": hashlib.sha256(np.asarray(prepared).tobytes()).hexdigest(),
    }
