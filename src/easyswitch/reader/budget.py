"""Limit the active reader with a same-input frozen reference budget."""
import hashlib
import json
import math

import torch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_sha(module):
    """Same named-tensor digest as the frozen reference checkpoint."""
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        raw = value.detach().cpu().contiguous().numpy().tobytes()
        digest.update(hashlib.sha256(raw).digest())
    return digest.hexdigest()


def _validate_shapes(raw_delta, base_attention, reference_delta):
    for value, name in ((raw_delta,'raw_delta'),(base_attention,'base_attention'),(reference_delta,'reference_delta')):
        require(isinstance(value,torch.Tensor) and value.ndim == 3 and value.is_floating_point()
            and value.shape[1] > 0 and value.shape[2] > 0, name+' must be floating [rows,heads,head_dim]')
        require(value.device == raw_delta.device and value.shape == raw_delta.shape, name+' shape/device differs')
        require(bool(torch.isfinite(value).all()), name+' must be finite')
    require(raw_delta.dtype == torch.float32, 'Student residual arithmetic must stay FP32')
    require(base_attention.dtype == torch.bfloat16, 'Budget must be measured against actual native BF16 attention')
    require(not base_attention.requires_grad and not reference_delta.requires_grad, 'Budget/native input must be frozen')


@torch.no_grad()
def _energy(delta, base_attention=None, *, reduction_rows=256):
    """FP64 scalar sum, bounded temporary storage, identical train/live order."""
    total = torch.zeros((),device=delta.device,dtype=torch.float64)
    for start in range(0,len(delta),reduction_rows):
        part = delta[start:start+reduction_rows]
        if base_attention is not None:
            base = base_attention[start:start+reduction_rows]
            part = (base + part.to(torch.bfloat16)).float() - base.float()
        part = part.double()
        total += part.square().sum()
    return total / max(delta.numel(),1)


@torch.no_grad()
def actual_bf16_residual_rms(base_attention, delta, *, reduction_rows=256):
    """Exact metric of native cast/add. No FP32 add or STE is substituted."""
    require(type(reduction_rows) is int and reduction_rows > 0, 'Invalid reduction row chunk')
    require(base_attention.dtype == torch.bfloat16 and base_attention.shape == delta.shape,
            'Need matching actual native BF16 attention')
    return _energy(delta,base_attention,reduction_rows=reduction_rows).sqrt()


def project_reference_bounded_residual(raw_delta, base_attention, reference_delta, *,
                                     reduction_rows=256, bisection_steps=20, epsilon=1e-12):
    """Downscale the student residual to the measured same-input BF16 budget."""
    _validate_shapes(raw_delta,base_attention,reference_delta)
    require(type(reduction_rows) is int and reduction_rows > 0, 'Invalid reduction row chunk')
    require(type(bisection_steps) is int and 1 <= bisection_steps <= 40, 'Bisection steps must be in1..40')
    require(type(epsilon) in (int,float) and math.isfinite(epsilon) and epsilon > 0, 'Invalid norm epsilon')
    with torch.autocast(device_type=raw_delta.device.type,enabled=False):
        reference_energy = _energy(reference_delta,base_attention,reduction_rows=reduction_rows)
        require(bool(torch.isfinite(reference_energy)), 'Reference BF16 cast/add overflowed')
        cap = reference_energy.sqrt()
        raw_actual_energy = _energy(raw_delta,base_attention,reduction_rows=reduction_rows)
        require(bool(torch.isfinite(raw_actual_energy)), 'Raw student BF16 cast/add overflowed')
        if bool(reference_energy == 0):
            smooth_scale = raw_delta.new_zeros(())
        elif bool(raw_actual_energy <= reference_energy):
            # A residual already within the ACTUAL budget is an exact identity
            # pass-through, including a zero outlet and the old reader itself.
            smooth_scale = raw_delta.new_ones(())
        elif raw_delta.numel():
            # Scaling by a detached maximum prevents FP32 square overflow and
            # leaves the exact RMS derivative for nonzero inputs. epsilon keeps
            # the zero-outlet backward finite instead of sqrt(0)'s 0/0.
            magnitude = raw_delta.detach().abs().amax().clamp_min(epsilon)
            smooth_rms = magnitude * ((raw_delta/magnitude).square().mean()+(epsilon/magnitude).square()).sqrt()
            smooth_scale = (cap.float()/smooth_rms).clamp(min=0.,max=1.)
        else:
            smooth_scale = raw_delta.new_ones(())
        smooth_delta = raw_delta * smooth_scale
        candidate_energy = _energy(smooth_delta,base_attention,reduction_rows=reduction_rows)
        factor, iterations = 1., 0
        if bool(candidate_energy > reference_energy) or not bool(torch.isfinite(candidate_energy)):
            # BF16 rounding can violate a cap that passes in FP32. For fixed
            # delta sign, magnitude after the cast/add is monotone in scale.
            low, high = 0., 1.
            for _ in range(bisection_steps):
                middle = (low+high)/2.
                energy = _energy(smooth_delta.detach()*middle,base_attention,reduction_rows=reduction_rows)
                if bool(torch.isfinite(energy)) and bool(energy <= reference_energy): low = middle
                else: high = middle
                iterations += 1
            factor = low
        projected = smooth_delta * factor
        actual_energy = _energy(projected,base_attention,reduction_rows=reduction_rows)
        require(bool(torch.isfinite(projected).all()) and bool(torch.isfinite(actual_energy)), 'Nonfinite projected residual')
        require(bool(actual_energy <= reference_energy), 'Actual BF16 attention residual exceeds frozen budget')
        actual = actual_energy.sqrt(); cap_value = float(cap)
        scale_value = float(smooth_scale.detach())*factor
        stats = dict(raw_rms=float(_energy(raw_delta,reduction_rows=reduction_rows).sqrt()),
            raw_actual_rms=float(raw_actual_energy.sqrt()),
            reference_requested_rms=float(_energy(reference_delta,reduction_rows=reduction_rows).sqrt()),
            reference_actual_rms=cap_value, cap_actual_rms=cap_value,
            projected_rms=float(_energy(projected,reduction_rows=reduction_rows).sqrt()),
            actual_rms=float(actual), actual_to_cap_ratio=float(actual/cap) if cap_value > 0 else 0.,
            smooth_scale=float(smooth_scale.detach()), safety_scale=factor, scale=scale_value,
            applied_scale=scale_value, safety_iterations=iterations,
            cap_satisfied=bool(actual_energy <= reference_energy), budget_satisfied=bool(actual_energy <= reference_energy),
            reference_cap_zero=cap_value == 0., only_downscales=0. <= scale_value <= 1.,
            num_elements=raw_delta.numel(), reduction_rows=reduction_rows,bisection_steps=bisection_steps)
        require(stats['only_downscales'], 'Projection must not amplify the student residual')
        # Fail instead of emitting invalid JSON, even for diagnostic raw stats.
        json.dumps(stats,allow_nan=False)
        return dict(delta_attention=projected,stats=stats)


def project_with_reference_budget(student_aux, frozen_aux, base_attention, **kwargs):
    result = project_reference_bounded_residual(student_aux['delta_attention'],base_attention,
                                              frozen_aux['delta_attention'],**kwargs)
    return result['delta_attention'],result['stats']
