# Adapted for EasySwitch inference.
"""One resident BF16 FL2VA base shared by a joint teacher and LoRA student.

The role contexts change only the live projection objects. The exact 208 LoRA
wrappers remain strongly referenced while their base projections are exposed
to the teacher; no weights are copied or offloaded. Build and refine a fresh
denoise branch inside each role context: refined prompts are role dependent.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, Iterator

import torch

from easyswitch_core.inference.lora_checkpoint import canonical_h3_lora_targets

from .ref2va_dit import NativeRef2VADiT
from .student_ref_dit import StudentReferenceDiT


class SharedFL2VAReferenceDiT(NativeRef2VADiT, StudentReferenceDiT):
    """Full base teacher / released FL2VA-LoRA student without a second DiT.

    ``allocate`` and initialization are inherited, preserving the original
    535-tensor base loading contract. After strict base/LoRA loading and BF16
    adapter materialization, bind the LoRA receipt once. The default role is
    student. Role contexts cannot nest, even when requesting the same role.
    """

    @property
    def reference_role(self) -> str:
        return getattr(self, "_continuation_role", "student")

    def _assert_shared_contract(self) -> None:
        weights = getattr(self, "_native_weight_load_receipt", {})
        if weights.get("tensor_count") != 535:
            raise RuntimeError("Shared reference DiT requires the complete 535-tensor BF16 checkpoint")

    def _require_bound_bank(self) -> list[tuple[str, Any]]:
        bank = getattr(self, "_continuation_lora_bank", None)
        if bank is None or len(bank) != 208:
            raise RuntimeError("Load and bind the official FL2VA LoRA before selecting a shared-model role")
        return bank

    def bind_official_lora_receipt(self, receipt: Mapping[str, Any]) -> None:
        if getattr(self, "_continuation_role_context", None) is not None:
            raise RuntimeError("Cannot bind a LoRA receipt inside a role context")
        self._assert_shared_contract()
        StudentReferenceDiT.bind_official_lora_receipt(self, receipt)
        # A normal Python list is intentional: ModuleList would register the
        # bank twice, and keep hidden LoRA modules visible to the native guard.
        self._continuation_lora_bank = [
            (name, self.get_submodule(name)) for name in canonical_h3_lora_targets()
        ]
        self._continuation_role = "student"
        self._continuation_role_context = None

    def _begin_role(self, role: str) -> list[tuple[str, Any]]:
        if getattr(self, "_continuation_role_context", None) is not None:
            raise RuntimeError("Shared reference DiT role contexts cannot nest")
        self._assert_shared_contract()
        bank = self._require_bound_bank()
        if self.reference_role != "student":
            raise RuntimeError("Shared reference DiT did not restore its student role")
        self._validate_reference_adapter(self._reference_lora_receipt)
        for name, wrapper in bank:
            if self.get_submodule(name) is not wrapper:
                raise RuntimeError(f"Bound LoRA wrapper was replaced: {name}")
            if wrapper.base.weight.dtype != torch.bfloat16:
                raise RuntimeError(f"Shared base projection must remain BF16: {name}")
        self._continuation_role_context = role
        return bank

    def _restore_wrappers(self, bank: list[tuple[str, Any]]) -> None:
        try:
            for name, wrapper in bank:
                parent_name, leaf = name.rsplit(".", 1)
                setattr(self.get_submodule(parent_name), leaf, wrapper)
        finally:
            self._continuation_role = "student"
            self._continuation_role_context = None

    @contextmanager
    def teacher_mode(self) -> Iterator["SharedFL2VAReferenceDiT"]:
        """Expose only base projections; restore the exact bank on any exit."""
        bank = self._begin_role("teacher")
        try:
            for name, wrapper in bank:
                parent_name, leaf = name.rsplit(".", 1)
                setattr(self.get_submodule(parent_name), leaf, wrapper.base)
            self._continuation_role = "teacher"
            # Exercise the real native no-LoRA guard; it must see zero adapter
            # modules rather than a flag that silently disables their updates.
            self._validate_native_reference_runtime({})
            yield self
        finally:
            self._restore_wrappers(bank)

    @contextmanager
    def student_mode(self) -> Iterator["SharedFL2VAReferenceDiT"]:
        """Use the bound LoRA student with its original video-only output head."""
        bank = self._begin_role("student")
        self._continuation_role = "student"
        try:
            yield self
        finally:
            self._restore_wrappers(bank)

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self._assert_shared_contract()
        self._require_bound_bank()
        if self.reference_role == "teacher":
            if getattr(self, "_continuation_role_context", None) != "teacher":
                raise RuntimeError("Teacher forwards require the active teacher_mode context")
            # NativeRef2VADiT.forward runs the real no-LoRA validator and both
            # pretrained output heads. Its guard is not overridden or bypassed.
            return NativeRef2VADiT.forward(self, **kwargs)
        if self.reference_role != "student":
            raise RuntimeError("Unknown shared reference DiT role")
        # In this MRO StudentReferenceDiT's super() resolves to MiniMaxH3DiT,
        # which runs the original student video head and returns zero audio.
        return StudentReferenceDiT.forward(self, **kwargs)
