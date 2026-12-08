# Adapted for EasySwitch inference.
# A800 portability extension. Licensed under the repository's MiniMax H3 license.
"""Dense noncausal attention with the same B,N,H,D interface on SM80 and SM90."""
from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F


def resolve_attention_backend(requested: str | None = None) -> str:
    """Resolve the explicitly configured backend or choose by CUDA architecture."""
    backend = os.environ.get("EASYSWITCH_ATTENTION_BACKEND", requested or "auto").lower()
    valid = {"auto", "flash_attn_2", "flash_attn_3", "sdpa"}
    if backend not in valid:
        raise ValueError(f"Unsupported attention backend {backend!r}; expected {sorted(valid)}")
    if backend == "auto":
        if not torch.cuda.is_available():
            return "sdpa"
        major, _ = torch.cuda.get_device_capability()
        if major >= 9 and importlib.util.find_spec("flash_attn_interface") is not None:
            return "flash_attn_3"
        return "flash_attn_2"
    if backend == "flash_attn_3" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major < 9:
            raise RuntimeError("FlashAttention 3 needs SM90+; select flash_attn_2 on A800/A100")
    return backend


def get_dense_attention(requested: str | None = None) -> Callable:
    """Return dense noncausal attention; do not silently change an explicit backend."""
    backend = resolve_attention_backend(requested)
    if backend == "flash_attn_3":
        return importlib.import_module("flash_attn_interface").flash_attn_func
    if backend == "flash_attn_2":
        flash_attention = importlib.import_module("flash_attn").flash_attn_func

        def attention(q, k, v, *, softmax_scale=None, causal=False, num_splits=1):
            if causal or num_splits != 1:
                raise ValueError("The H3 portability adapter supports dense noncausal attention only")
            return flash_attention(q, k, v, dropout_p=0.0, softmax_scale=softmax_scale, causal=False)

        return attention

    def attention(q, k, v, *, softmax_scale=None, causal=False, num_splits=1):
        if causal or num_splits != 1:
            raise ValueError("The H3 portability adapter supports dense noncausal attention only")
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
            scale=softmax_scale,
        ).transpose(1, 2).contiguous()

    return attention
