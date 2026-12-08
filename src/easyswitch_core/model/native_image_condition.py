# Adapted for EasySwitch inference.
"""Load the MiniMax H3 Qwen3-VL vision stack and validate its checkpoint layout."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .text_encoder import SELECTED_LANGUAGE_LAYERS


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor):
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def native_config(partition):
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(Path(partition)/'text_encoder'), local_files_only=True)
    if (config.model_type != 'qwen3_vl' or config.text_config.hidden_size != 5120
            or config.text_config.num_hidden_layers < SELECTED_LANGUAGE_LAYERS
            or config.vision_config.out_hidden_size != 5120
            or config.vision_config.patch_size != 16
            or config.vision_config.spatial_merge_size != 2
            or config.vision_config.temporal_patch_size != 2
            or list(config.vision_config.deepstack_visual_indexes) != [8, 16, 24]):
        raise ValueError('Expected the H3 Qwen3-VL text/vision checkpoint')
    return config


class NativeVisionEncoder:
    def __init__(self, partition, *, device):
        from safetensors import safe_open
        from transformers import AutoImageProcessor
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        self.partition = Path(partition).resolve(strict=True)
        config = native_config(self.partition)
        config.vision_config._attn_implementation = 'sdpa'
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.dtype)
            self.model = Qwen3VLVisionModel(config.vision_config).to(self.device)
        finally:
            torch.set_default_dtype(previous)
        root = self.partition/'text_encoder'
        inventory = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
        selected = {name.removeprefix('model.visual.'): file for name, file in inventory.items()
                    if name.startswith('model.visual.')}
        destination = self.model.state_dict(keep_vars=True)
        if set(destination) != set(selected):
            raise ValueError('Visual weight inventory mismatch; random/missing weights are forbidden')
        with torch.no_grad():
            for file in sorted(set(selected.values())):
                if Path(file).is_absolute() or '..' in Path(file).parts:
                    raise ValueError('Visual weight path escapes checkpoint')
                with safe_open(str(root/file), framework='pt', device='cpu') as handle:
                    for name, owner in selected.items():
                        if owner == file:
                            value = handle.get_tensor('model.visual.'+name)
                            if value.shape != destination[name].shape:
                                raise ValueError('Visual tensor shape mismatch')
                            destination[name].copy_(value.to(device=self.device, dtype=self.dtype))
        self.model.eval().requires_grad_(False)
        self.processor = AutoImageProcessor.from_pretrained(str(root), use_fast=False,
            local_files_only=True, trust_remote_code=False)
        self.config = config
