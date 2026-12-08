# Adapted for EasySwitch inference.
"""Native attention context for teacher and student inference."""
from contextlib import contextmanager
from . import layers


class DisabledIdentityMemory:
    """Use native H3 attention with no identity hook, including two-reference inputs."""
    def __init__(self):
        self.forward_calls = 0
        self._active = False

    def set_strength(self, value):
        if value != 0:
            raise ValueError('disabled identity memory only permits zero strength')

    def set_interaction_state(self, active_product_id=None, phase='hidden', **kwargs):
        if self._active:
            raise RuntimeError('cannot change disabled memory state during a model forward')

    def receipt(self, *, verify=False):
        return dict(method='native_H3_reference_conditions_without_identity_KV',
            disabled=True, products={}, capture_calls=0, read_calls=0, read_query_rows=0,
            canonical_isolation_calls=0, canonical_isolation_query_rows=0,
            exit_isolation_calls=0, exit_isolation_query_rows=0,
            strength=0., forward_calls=self.forward_calls, trained_parameters=0)

    @contextmanager
    def context(self, *, model, packed, product, role, step, mode, state, source_indices=None):
        if self._active or layers._PRODUCT_MEMORY_HOOK.get() is not None:
            raise RuntimeError('disabled identity memory cannot run inside another attention hook')
        self._active = True
        self.forward_calls += 1
        try:
            yield dict(product=product, role=role, step=step, mode='disabled', state=state,
                layers=0, read_query_rows=0, exit_isolation_query_rows=0,
                canonical_isolation_query_rows=0, identity_KV_disabled=True,
                product_image_input=len(packed.get('reference_row_slices', [])) > 1,
                attention_policy='unchanged_native_attention')
        finally:
            self._active = False
