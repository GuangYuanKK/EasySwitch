# Adapted for EasySwitch inference.
"""Encode reference images followed by the verbatim prompt in one Qwen3-VL pass.

Image ordering and token placement follow Diffusers' MiniMaxH3Ref2VATextEncoderStep.
All image and text states come from the same layer-50 language representation."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import torch

from .native_image_condition import NativeVisionEncoder

DEFAULT_MIN_PIXELS = 4096
DEFAULT_MAX_PIXELS = 512 * 512


def _image_counts(config, image_grid_thw):
    if (image_grid_thw.ndim != 2 or image_grid_thw.shape[1] != 3
            or image_grid_thw.dtype != torch.long or not 1 <= len(image_grid_thw) <= 9):
        raise ValueError("Expected one to nine integer image grids [N,3]")
    merge = int(config.vision_config.spatial_merge_size)
    if bool((image_grid_thw <= 0).any()) or bool((image_grid_thw[:, 0] != 1).any()):
        raise ValueError("Image-only Ref2VA requires positive grids and temporal size one")
    if bool((image_grid_thw[:, 1:] % merge != 0).any()):
        raise ValueError("Image spatial grids must divide by the native merge size")
    return [int(grid.prod()) // merge**2 for grid in image_grid_thw]


def build_ref2va_presentation(tokenizer, prompt, *, config, image_grid_thw):
    """Return exact image-label/prefix/prompt IDs, MRoPE, visual mask and tags.

    H3 tags mark the *whole* vision block 0, including start/end tokens. The
    Qwen image-replacement mask marks only image_pad rows. Labels and the
    verbatim prompt are text-tag 1; these are distinct masks by design.
    """
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Prompt must be a nonempty string")
    counts = _image_counts(config, image_grid_thw)
    special = {int(config.vision_start_token_id), int(config.vision_end_token_id),
               int(config.image_token_id), int(config.video_token_id)}
    def tokenize(text):
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        if any(int(value) in special for value in ids):
            raise ValueError("Label/prompt contains reserved visual control tokens")
        return ids
    ids, tags = [], []
    for index, count in enumerate(counts):
        label = tokenize(f"<Picture {index + 1}>: ")
        block = [config.vision_start_token_id] + [config.image_token_id] * count + [config.vision_end_token_id]
        ids.extend(label + block)
        tags.extend([1] * len(label) + [0] * len(block))
    prompt_ids = tokenize(prompt)
    ids.extend(prompt_ids)
    tags.extend([1] * len(prompt_ids))
    ids = torch.tensor(ids, dtype=torch.long)
    tags = torch.tensor(tags, dtype=torch.long)
    module = importlib.import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
    positions, _ = module.Qwen3VLModel.get_rope_index(
        SimpleNamespace(config=config), ids[None], image_grid_thw=image_grid_thw.cpu())
    mask = ids[None] == config.image_token_id
    if tuple(positions.shape) != (3, 1, len(ids)) or int(mask.sum()) != sum(counts):
        raise ValueError("Native Qwen multimodal position/placeholder counts differ")
    if int((tags == 0).sum()) != sum(counts) + 2 * len(counts):
        raise ValueError("H3 vision block tags exclude native boundary tokens")
    return {"input_ids": ids, "position_ids": positions, "visual_mask": mask,
            "tags": tags, "prompt_start": len(ids) - len(prompt_ids),
            "image_token_counts": counts}


class Ref2VAVisionEncoder(NativeVisionEncoder):
    """Use the checkpoint's pretrained vision tower, preserving image aspect.

    The default image-token budget is 512 × 512 pixels per reference.
    """
    def __init__(self, partition, *, device, min_pixels=DEFAULT_MIN_PIXELS,
                 max_pixels=DEFAULT_MAX_PIXELS):
        if not 1024 <= min_pixels <= max_pixels <= 2048 * 2048:
            raise ValueError("Invalid native processor min/max pixel limits")
        super().__init__(partition, device=device)
        self.min_pixels, self.max_pixels = int(min_pixels), int(max_pixels)

    def preprocess(self, paths):
        from PIL import Image, ImageOps
        if not 1 <= len(paths) <= 9:
            raise ValueError("Expected one to nine reference image paths")
        images = []
        for path in paths:
            with Image.open(path) as source:
                images.append(ImageOps.exif_transpose(source).convert("RGB"))
        batch = self.processor(images=images, return_tensors="pt",
            min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        _image_counts(self.config, batch["image_grid_thw"])
        return batch

    @torch.no_grad()
    def extract(self, paths):
        batch = self.preprocess(paths)
        image, deep = self.model(batch["pixel_values"].to(self.device, self.dtype),
                                grid_thw=batch["image_grid_thw"].to(self.device))
        count = sum(_image_counts(self.config, batch["image_grid_thw"]))
        expected = (count, self.config.text_config.hidden_size)
        if tuple(image.shape) != expected or len(deep) != 3 or any(tuple(x.shape) != expected for x in deep):
            raise ValueError("Native visual merger/DeepStack shapes differ from the presentation")
        if not all(bool(torch.isfinite(value).all()) for value in [image, *deep]):
            raise ValueError("Non-finite native visual features")
        return image, deep, batch["image_grid_thw"]


@torch.no_grad()
def encode_ref2va_joint_condition(encoder, tokenizer, prompt, *, config,
                                image, deepstack, image_grid_thw):
    """Keep the complete multimodal language output, ending before final norm."""
    presentation = build_ref2va_presentation(tokenizer, prompt, config=config,
                                             image_grid_thw=image_grid_thw)
    ids, mask = presentation["input_ids"], presentation["visual_mask"]
    language = encoder.model.language_model
    embeddings = language.embed_tokens(ids[None].to(encoder.device))
    if tuple(image.shape) != (int(mask.sum()), embeddings.shape[-1]):
        raise ValueError("Native image embeddings do not match language placeholders")
    if len(deepstack) != 3 or any(tuple(value.shape) != tuple(image.shape) for value in deepstack):
        raise ValueError("Expected all three complete native DeepStack feature groups")
    embeddings[mask.to(embeddings.device)] = image.to(embeddings.device, embeddings.dtype)
    hidden = language(inputs_embeds=embeddings,
        position_ids=presentation["position_ids"].to(encoder.device),
        visual_pos_masks=mask.to(encoder.device), deepstack_visual_embeds=deepstack)[0]
    if tuple(hidden.shape) != (len(ids), embeddings.shape[-1]) or not bool(torch.isfinite(hidden).all()):
        raise ValueError("Invalid joint native layer-50 hidden states")
    return {"hidden": hidden.detach().cpu().to(torch.bfloat16).contiguous(),
            "tags": presentation["tags"]}, presentation
