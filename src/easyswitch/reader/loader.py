"""Load the two inference-only EasySwitch readers from standalone safetensors."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file
from .budget import state_sha
from .context import NativeLastBlockContext
from .metrics import gate_statistics
from .network import ReferenceAdapter, ReaderConfig


@dataclass
class Reader:
    call: ReferenceAdapter
    budget: ReferenceAdapter
    proof: dict
    context_type = NativeLastBlockContext
    gate_statistics = staticmethod(gate_statistics)


def _load(path, device, *, alignment, gate, expected_state, parameter_count):
    path = Path(path).expanduser().resolve(strict=True)
    state = load_file(str(path), device="cpu")
    config = ReaderConfig(alignment_width=alignment, gate_width=gate)
    reader = ReferenceAdapter(config)
    if any(t.dtype != torch.float32 for t in state.values()):
        raise ValueError("EasySwitch readers require full-precision weights")
    reader.load_state_dict(state, strict=True)
    if reader.parameter_count() != parameter_count or state_sha(reader) != expected_state:
        raise ValueError(f"Unexpected EasySwitch reader weights in {path}")
    reader = reader.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    file_sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            file_sha.update(block)
    return reader, dict(sha256=file_sha.hexdigest(), state_sha256=expected_state,
                        parameter_count=parameter_count, config=reader.config_dict())


def load_reader(device, adapter_path, budget_path):
    """Load frozen reader weights outside inference mode without advancing the caller's RNG."""
    if torch.is_inference_mode_enabled():
        raise ValueError("Load the readers outside torch.inference_mode()")
    device = torch.device(device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        adapter, adapter_info = _load(adapter_path, device, alignment=512, gate=256,
            parameter_count=20646969, expected_state="13493a782dd56e3e411d5772c0d9a4b1fa62a11571f9eb1622a4bc3bfe2ff220")
        budget, budget_info = _load(budget_path, device, alignment=128, gate=64,
            parameter_count=5075769, expected_state="2acdf6b8ecb21227d9aebbf9d0973cf28ae528e3841801002e1f1cb7a158fba4")
    return Reader(adapter, budget, dict(global_step=2700, checkpoint_sha256=adapter_info["sha256"],
                  adapter=adapter_info, reference_budget=dict(global_step=200, **budget_info)))
