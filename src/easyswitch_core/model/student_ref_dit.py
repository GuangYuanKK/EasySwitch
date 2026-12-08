# Adapted for EasySwitch inference.
"""Reference-conditioned BF16 FL2VA student with the rank-128 LoRA.

The student predicts video velocity. The sampler supplies the frozen
base model's audio state after each student update."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from easyswitch_core.inference.lora_checkpoint import canonical_h3_lora_targets

from .dit import MiniMaxH3DiT, _required


class StudentReferenceDiT(MiniMaxH3DiT):
    """Checkpoint-compatible BF16 FL2VA + official rank-128 FL2VA LoRA.

    Load the original FL2VA checkpoint first, install the adapter using
    ``apply_h3_lora_checkpoint``, materialize its BF16 compute buffers, then call
    ``bind_official_lora_receipt``. No constructor or checkpoint keys are added.
    The receipt validates the released adapter's inventory and local compute
    setup; the caller remains responsible for verifying checkpoint file hashes.
    """

    def _validate_reference_adapter(self, receipt: Mapping[str, Any]) -> None:
        if not isinstance(receipt, Mapping):
            raise TypeError("FL2VA reference student requires the strict LoRA loader receipt")
        expected = {
            "rank": 128,
            "alpha": 128,
            "scale": 1,
            "target_count": 208,
            "loaded_tensor_count": 416,
            "tensor_parallel_size": self.parallel_context.tp_world_size,
        }
        for key, value in expected.items():
            if receipt.get(key) != value or isinstance(receipt.get(key), bool):
                raise RuntimeError(f"Official FL2VA adapter receipt differs at {key}")
        weight_receipt = getattr(self, "_native_weight_load_receipt", None)
        if not isinstance(weight_receipt, Mapping) or weight_receipt.get("tensor_count") != 535:
            raise RuntimeError("The complete 535-tensor FL2VA checkpoint must be loaded first")
        targets = canonical_h3_lora_targets()
        modules = dict(self.named_modules())
        installed = {name for name, module in modules.items()
                     if getattr(module, "_easyswitch_core_inference_lora", False)}
        if installed != set(targets):
            raise RuntimeError("Reference student requires all 208 canonical FL2VA LoRA targets")
        for name in targets:
            module = modules[name]
            if getattr(module, "scale", None) != 1:
                raise RuntimeError(f"Official FL2VA adapter scale differs: {name}")
            if any(getattr(module, key).dtype != torch.bfloat16 for key in ("lora_a", "lora_b")):
                raise RuntimeError(f"Materialize BF16 FL2VA LoRA compute buffers first: {name}")
            if module.base.weight.dtype != torch.bfloat16:
                raise RuntimeError(f"FL2VA reference base projection must stay BF16: {name}")

    def bind_official_lora_receipt(self, receipt: Mapping[str, Any]) -> None:
        """Require the fully loaded released adapter before enabling forwards."""
        self._validate_reference_adapter(receipt)
        self._reference_lora_receipt = dict(receipt)

    def _validate_reference_runtime(self, kwargs: Mapping[str, Any]) -> None:
        receipt = getattr(self, "_reference_lora_receipt", None)
        if receipt is None:
            raise RuntimeError("Load and bind the official FL2VA LoRA before student inference")
        # Check the installed buffers again if the caller modified the model.
        self._validate_reference_adapter(receipt)
        output_info = _required(dict(kwargs), "img_pos_for_infer_output_info")
        if not self._position_ids(output_info, "img_pos_for_infer_output_info").numel():
            raise ValueError("FL2VA reference student needs video output; use the base audio teacher for audio")

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_reference_runtime(kwargs)
        return super().forward(**kwargs)
