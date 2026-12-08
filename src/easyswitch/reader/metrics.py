"""Record the active reference rows, gates, and measured BF16 residual."""
import json
import torch


def delta_statistics(value):
    value = value.detach().float()
    if not value.numel() or not bool(torch.isfinite(value).all()):
        raise RuntimeError('Missing or nonfinite native attention residual')
    count = int(torch.count_nonzero(value))
    return dict(rms=float(value.square().mean().sqrt()), max_abs=float(value.abs().max()),
                nonzero_count=count, element_count=value.numel(),
                nonzero_fraction=count/value.numel())


def gate_statistics(hook, step, empty_bank):
    aux = hook.aux
    for name in ('gate', 'gate_logits', 'null_probability', 'output_gain'):
        if not bool(torch.isfinite(aux[name]).all()):
            raise RuntimeError(f'Nonfinite reader diagnostic: {name}')
    requested = delta_statistics(aux['delta_attention'])
    actual = delta_statistics(hook.actual_delta_attention)
    if empty_bank and (requested['nonzero_count'] or actual['nonzero_count']):
        raise RuntimeError('Empty new reference branch must have an exactly zero residual')
    gain = aux['output_gain'].detach().float()
    result=dict(step=step, mean=float(aux['gate'].mean()),
        over_half_fraction=float((aux['gate'] > .5).float().mean()),
        gate_min=float(aux['gate'].min()), gate_max=float(aux['gate'].max()),
        null_probability_mean=float(aux['null_probability'].mean()),
        requested_delta_attention=requested, actual_delta_attention=actual,
        output_gain=gain.cpu().tolist(), output_gain_max_abs=float(gain.abs().max()),
        reference_rows_seen=len(hook.reference_key),
        new_branch_reference_rows_enabled=0 if empty_bank else len(hook.reference_key),
        new_branch_empty_bank=bool(empty_bank), native_reference_retained=True)
    if 'residual_control' in aux:
        control=aux['residual_control'];json.dumps(control,allow_nan=False)
        result.update(residual_control=control,
            unprojected_delta_attention=delta_statistics(aux['unprojected_delta_attention']),
            reference_delta_attention=delta_statistics(aux['reference_delta_attention']))
    return result
