"""Learned reference keys, values, and routing at the final attention block."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn





@dataclass(frozen=True)
class ReaderConfig:
    block_index: int = 49
    heads: int = 56
    head_dim: int = 128
    alignment_width: int = 128
    gate_width: int = 64
    query_chunk_size: int = 512
    initial_gate_bias: float = -2.
    kv_delta_bound: float = .1

    def __post_init__(self):
        if type(self.block_index) is not int or self.block_index != 49:
            raise ValueError('EasySwitch is restricted to final DiT block49')
        for name in ('heads', 'head_dim', 'alignment_width', 'gate_width', 'query_chunk_size'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(name + ' must be a positive integer')
        if not math.isfinite(self.initial_gate_bias):
            raise ValueError('Gate initialization must be finite')
        if not math.isfinite(self.kv_delta_bound) or not 0 < self.kv_delta_bound <= 1:
            raise ValueError('KV delta bound must be in(0,1]')

    @property
    def inner_dim(self):
        return self.heads * self.head_dim


class ReferenceAdapter(nn.Module):
    """Read conditional reference keys and values using generated-video queries.

    ``query``: [generated_rows,heads,head_dim]. ``reference_key/value``:
    [reference_rows,heads,head_dim], collected at the SAME layer/noise state
    and using the native reference rotary coordinates. Native inputs must be
    frozen. A bool or0..1 token mask can drop reference rows; it is never a
    generated-video segmentation mask.

    ``return_aux=True`` returns delta_attention/raw_delta_attention in native
    attention geometry, gate_logits/gate/null_probability/reference_probability
    per generated row, and per-head output_gain. ``raw_delta_attention`` is
    the outlet-scaled read BEFORE spatial gate and caller strength. The
    unscaled reference read is exposed separately for initialization audits.
    """
    def __init__(self, config: ReaderConfig | None = None):
        super().__init__()
        self.config = config or ReaderConfig()
        c = self.config; width = c.inner_dim
        # Only the learned increments see this normalization. The native KV
        # identity path is never replaced or renormalized.
        self.key_alignment_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.value_alignment_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.reference_alignment = nn.Sequential(
            nn.Linear(2 * width, c.alignment_width), nn.SiLU(),
            nn.Linear(c.alignment_width, c.alignment_width), nn.SiLU())
        self.key_delta = nn.Linear(c.alignment_width, width, bias=False)
        self.value_delta = nn.Linear(c.alignment_width, width, bias=False)
        nn.init.zeros_(self.key_delta.weight); nn.init.zeros_(self.value_delta.weight)

        self.gate_query = nn.Linear(width, c.gate_width, bias=False)
        self.gate_read = nn.Linear(width, c.gate_width, bias=False)
        self.gate_reference = nn.Linear(width, c.gate_width, bias=False)
        self.gate_head = nn.Sequential(nn.LayerNorm(3 * c.gate_width),
            nn.Linear(3 * c.gate_width, c.gate_width), nn.SiLU(), nn.Linear(c.gate_width, 1))
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, c.initial_gate_bias)
        # This is the ZERO outlet, not the spatial gate. Its first-step
        # gradient remains available through a native, nonzero V read.
        self.output_gain = nn.Parameter(torch.zeros(c.heads))

    def config_dict(self):
        return asdict(self.config)

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def _validate_native(self, value, name):
        c = self.config
        if (not isinstance(value, torch.Tensor) or value.ndim != 3 or
                tuple(value.shape[1:]) != (c.heads, c.head_dim) or not value.is_floating_point()):
            raise ValueError(name + ' must be floating[rows,heads,head_dim]')
        if value.device != self.output_gain.device:
            raise ValueError(name + ' and adapter must share a device')
        if value.requires_grad:
            raise ValueError(name + ' must be a frozen native/cache tensor')
        if not bool(torch.isfinite(value).all()):
            raise ValueError(name + ' contains nonfinite values')

    def _reference(self, key, value):
        c = self.config
        key, value = key.float(), value.float()
        if not len(key):
            return key, value
        flat_key, flat_value = key.flatten(1), value.flatten(1)
        aligned = self.reference_alignment(torch.cat((self.key_alignment_norm(flat_key),
            self.value_alignment_norm(flat_value)), dim=-1))
        # Bound increments relative to each native head's RMS. The scale is
        # detached and computed solely from frozen input, never a trainable
        # escape hatch. Norm/rotary coordinates of the identity path stay intact.
        key_scale = key.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-4)
        value_scale = value.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-4)
        delta_key = self.key_delta(aligned).reshape_as(key).tanh() * key_scale * c.kv_delta_bound
        delta_value = self.value_delta(aligned).reshape_as(value).tanh() * value_scale * c.kv_delta_bound
        return key + delta_key, value + delta_value

    def forward(self, query, reference_key, reference_value, *, reference_mask=None,
                strength=1., return_aux=False):
        for value, name in ((query, 'query'), (reference_key, 'reference_key'),
                            (reference_value, 'reference_value')):
            self._validate_native(value, name)
        if reference_key.shape != reference_value.shape:
            raise ValueError('Reference key/value shapes differ')
        if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 4:
            raise ValueError('Strength must be finite in[0,4]')
        if self.output_gain.dtype != torch.float32:
            raise ValueError('EasySwitch adapter arithmetic must remain FP32')
        if reference_mask is not None:
            if (not isinstance(reference_mask, torch.Tensor) or reference_mask.ndim != 1 or
                    len(reference_mask) != len(reference_key) or reference_mask.requires_grad or
                    reference_mask.device != query.device):
                raise ValueError('Reference mask must be a fixed same-device[reference_rows] tensor')
            if reference_mask.dtype != torch.bool and (
                    not reference_mask.is_floating_point() or not bool(torch.isfinite(reference_mask).all()) or
                    not bool(((reference_mask >= 0) & (reference_mask <= 1)).all())):
                raise ValueError('Reference token mask must be bool or finite0..1')
            active = reference_mask > 0
            reference_key, reference_value = reference_key[active], reference_value[active]
        keys, values = self._reference(reference_key, reference_value)
        c = self.config
        # One fixed zero-value null token provides a legal no-reference read.
        zero = query.new_zeros((1, c.heads, c.head_dim), dtype=torch.float32)
        keys = torch.cat((keys, zero), dim=0).permute(1, 2, 0)
        values = torch.cat((values, zero), dim=0).permute(1, 0, 2)
        summary = (reference_value.float().mean(0).flatten()[None] if len(reference_value)
                   else query.new_zeros((1, c.inner_dim), dtype=torch.float32))
        summary_gate = self.gate_reference(summary)
        gain = self.output_gain.tanh()[None, :, None]
        output = {name: [] for name in ('delta_attention', 'raw_delta_attention', 'reference_read',
                  'gate_logits', 'gate', 'null_probability', 'reference_probability')}
        for part in query.split(c.query_chunk_size, dim=0):
            if not len(part):
                continue
            part = part.float()
            scores = (part.permute(1, 0, 2) @ keys) / math.sqrt(c.head_dim)
            probabilities = scores.softmax(dim=-1)
            read = (probabilities @ values).permute(1, 0, 2).contiguous()
            null_probability = probabilities[..., -1].mean(0)
            gate_input = torch.cat((self.gate_query(part.flatten(1)),
                self.gate_read(read.flatten(1)), summary_gate.expand(len(part), -1)), dim=-1)
            logits = self.gate_head(gate_input).squeeze(-1); gate = logits.sigmoid()
            raw = read * gain
            delta = raw * gate[:, None, None] * float(strength)
            for name, value in (('delta_attention', delta), ('raw_delta_attention', raw),
                    ('reference_read', read), ('gate_logits', logits), ('gate', gate),
                    ('null_probability', null_probability), ('reference_probability', 1. - null_probability)):
                output[name].append(value)
        result = {name: (torch.cat(parts, dim=0) if parts else query.new_empty(
                  (0, c.heads, c.head_dim) if name in ('delta_attention', 'raw_delta_attention', 'reference_read')
                  else (0,), dtype=torch.float32)) for name, parts in output.items()}
        result['output_gain'] = self.output_gain.tanh()
        return result if return_aux else result['delta_attention']
