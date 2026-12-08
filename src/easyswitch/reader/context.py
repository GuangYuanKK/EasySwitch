"""Inject the bounded reader into the merged Q/K/V forward at the final block."""
import torch
from .budget import actual_bf16_residual_rms, project_with_reference_budget


class NativeLastBlockContext:
    def __init__(self, model, kwargs, *, nref, nf, adapter, reference_adapter,
                 capture=False, reduction_rows=256, bisection_steps=20):
        if capture or model.parallel_context.tp_world_size != 1 or model.parallel_context.ulysses_world_size != 1:
            raise ValueError("This inference reader requires one unsharded GPU")
        self.adapter, self.budget = adapter, reference_adapter
        self.reduction_rows, self.bisection_steps = reduction_rows, bisection_steps
        self.calls = 0
        self.fused_qkv_observed = False
        positions = kwargs["img_pos_for_infer_output_info"]["position_ids"].view(-1)
        if nref <= 0 or nf < 0 or nref+nf >= len(positions):
            raise ValueError("Expected references, a fixed first frame, and generated rows")
        self.positions = positions[nref+nf:].to(dtype=torch.long).contiguous()
        self.image_positions = model._position_ids(kwargs["img_pos_info"], "img_pos_info").to(self.positions.device)
        self.reference_positions = self.image_positions[:nref]
        if len(torch.unique(self.positions)) != len(self.positions) or torch.isin(self.positions, self.reference_positions).any():
            raise ValueError("Generated positions overlap or include a reference slot")
        if reference_adapter.training or any(p.requires_grad for p in reference_adapter.parameters()):
            raise ValueError("The frozen budget must be in evaluation mode")
        self._versions = {n: (id(p), p._version) for n,p in self.budget.named_parameters()}

    def __enter__(self):
        from easyswitch_core.model import layers
        self._scope = layers.product_memory_attention_hook(self._hook)
        self._scope.__enter__()
        return self

    def __exit__(self, *args):
        result = self._scope.__exit__(*args)
        if args[0] is None:
            if self.calls != 1 or self._versions != {n:(id(p), p._version) for n,p in self.budget.named_parameters()}:
                raise RuntimeError("Expected one final-block callback and immutable budget weights")
        return result

    def _hook(self, *, attention, layer_name, query, key, value, base_output,
              rope_cache, cu_seqlens_host, parallel_context):
        if layer_name != "blocks.49.attn":
            return base_output
        from easyswitch_core.inference import fused_kernels
        from easyswitch_core.model import layers
        if not (torch.is_inference_mode_enabled() and fused_kernels.h3_fused_qkv_preprocess_enabled()
                and fused_kernels.h3_sol_engine_fusions_enabled() and layers._INFERENCE_PACKED_DENSE_ATTENTION is not None):
            raise RuntimeError("Reader requires native inference-mode merged Q/K/V and dense attention")
        if (rope_cache is None or not query.is_cuda or query.dtype != torch.bfloat16 or query.requires_grad
                or query.shape[1:] != (56,128) or query.shape != key.shape or query.shape != value.shape):
            raise RuntimeError("Unexpected native attention shape or dtype")
        pointers = [t.untyped_storage().data_ptr() for t in (query,key,value)]
        offsets = [t.storage_offset() for t in (query,key,value)]
        if not (pointers[0] == pointers[1] == pointers[2] and
                offsets[1]-offsets[0] == offsets[2]-offsets[1] == 56*128):
            raise RuntimeError("Q/K/V must share the merged native projection")
        self.calls += 1
        self.fused_qkv_observed = True

        def selected(tensor, indices):
            rows = tensor.index_select(0, indices)
            return rows.detach().to(device=rows.device, copy=True).contiguous()

        self.reference_key = selected(key, self.reference_positions)
        self.reference_value = selected(value, self.reference_positions)
        native_query = selected(query, self.positions)
        base = selected(base_output, self.positions)
        with torch.autocast(device_type=native_query.device.type,enabled=False):
            aux = self.adapter(native_query,self.reference_key,self.reference_value,
                               reference_mask=None,strength=1.,return_aux=True)
            with torch.no_grad():
                frozen_aux = self.budget(native_query,self.reference_key,self.reference_value,
                                         reference_mask=None,strength=1.,return_aux=True)
            delta,stats = project_with_reference_budget(aux, frozen_aux, base,
                reduction_rows=self.reduction_rows, bisection_steps=self.bisection_steps)
        self.aux = dict(aux, unprojected_delta_attention=aux["delta_attention"],
                        reference_delta_attention=frozen_aux["delta_attention"],
                        delta_attention=delta, residual_control=stats)
        local = delta[:, :attention.num_heads]
        result = base_output.index_add(0, self.positions, local.to(base_output.dtype))
        after = selected(result, self.positions)
        self.actual_delta_attention = after.float()-base.float()
        if not torch.equal(after, base+delta.to(torch.bfloat16)):
            raise RuntimeError("Merged-attention residual arithmetic differs from the budget calculation")
        actual = actual_bf16_residual_rms(base, delta, reduction_rows=self.reduction_rows)
        reference = actual_bf16_residual_rms(base, frozen_aux["delta_attention"], reduction_rows=self.reduction_rows)
        if not bool(actual <= reference):
            raise RuntimeError("Actual BF16 residual exceeds the same-input reference budget")
        return result
