"""Attach the reference reader only during the native student's three forwards."""
from contextlib import ExitStack, contextmanager


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def packed_product_span(packed):
    """Return the contiguous product rows after the first (person) reference."""
    slots = packed["reference_row_slices"]
    require(1 <= len(slots) <= 3, "Expected a person and at most two product references")
    origin = cursor = int(slots[0][0])
    for start, stop in slots:
        require(start == cursor and stop > start, "Incomplete or overlapping reference slots")
        cursor = int(stop)
    require(cursor-origin == packed["num_condition_video_rows"], "Reference row count differs")
    if len(slots) == 1:
        return None
    return int(slots[0][1])-origin, cursor-origin


class ProductContext:
    def __init__(self, reader, memory, span, generated):
        self.reader, self.memory = reader, memory
        self.span, self.generated, self.gates = span, generated, []

    @contextmanager
    def context(self, *, model, packed, product, role, step, mode, state):
        require((role, step, mode, state) == ("student", len(self.gates), "read", "hold"),
                "Unexpected native student callback")
        with self.memory.context(model=model, packed=packed, product=product, role=role,
                                 step=step, mode=mode, state=state) as original:
            capture = None
            start, end = self.span
            with ExitStack() as stack:
                def enter(active, args, kwargs):
                    nonlocal capture
                    require(capture is None and not args and active.reference_role == "student",
                            "Unexpected forward inside a student step")
                    capture = self.reader.context_type(active, kwargs, nref=int(packed["num_condition_video_rows"]),
                        nf=int(packed["continuation_first_frame_rows"]), adapter=self.reader.call,
                        reference_adapter=self.reader.budget, capture=False, reduction_rows=256, bisection_steps=20)
                    capture.reference_positions = capture.image_positions[start:end]
                    require(len(capture.reference_positions) == end-start and len(capture.positions) == self.generated,
                            "Native generated/query or current-product range differs")
                    stack.enter_context(capture)
                stack.callback(model.register_forward_pre_hook(enter, with_kwargs=True).remove)
                receipt = dict(original, attention_policy="native_full_attention_plus_block49_reader_video_residual")
                yield receipt
            require(capture is not None and capture.calls == 1 and capture.fused_qkv_observed,
                    "Missing native fused block49 observation")
            stats = self.reader.gate_statistics(capture, step, False)
            require(stats["reference_rows_seen"] == end-start and stats["residual_control"]["budget_satisfied"],
                    "EasySwitch product scope or frozen same-input budget failed")
            stats.update(layer=49, product_row_slice=[start,end], generated_query_rows=self.generated,
                         fused_qkv_observed=True, inference_mode=True)
            self.gates.append(stats)
            receipt.update(reader_last_block_calls=1, reader_reference_rows=end-start,
                           reader_generated_query_rows=self.generated, same_input_budget_satisfied=True)
            capture.aux.clear()


def run_student(original_native_run_student, *, reader, product_span, model, d, device, context, memory, product):
    from easyswitch_core.model import layers
    from easyswitch_core.model.identity_bank_io import DisabledIdentityMemory
    import torch

    require(context.tp_world_size == context.ulysses_world_size == torch.distributed.get_world_size() == 1
            and model.parallel_context is context and isinstance(memory, DisabledIdentityMemory)
            and layers._PRODUCT_MEMORY_HOOK.get() is None, "Expected idle TP1/SP1 native model")
    packed = d["packed"]
    first, nref = int(packed["continuation_first_frame_rows"]), int(packed["num_condition_video_rows"])
    generated = len(d["iv"]) - nref - first
    require(first == 405 and generated in (14580,42930) and packed_product_span(packed) == product_span,
            "This reader requires 480x864 native five- or fifteen-second input and exact packed slots")
    injection = None if product_span is None else ProductContext(reader, memory, product_span, generated)
    video, audio, result = original_native_run_student(model=model,d=d,device=device,context=context,
        memory=memory if injection is None else injection, product=product)
    gates = [] if injection is None else injection.gates
    require(len(gates) == (3 if product_span is not None else 0) and layers._PRODUCT_MEMORY_HOOK.get() is None,
            "Native student step/reader hook count differs")
    result["reader"] = dict(global_step=reader.proof["global_step"], checkpoint_sha256=reader.proof["checkpoint_sha256"],
        reference_budget_sha256=reader.proof["reference_budget"]["sha256"], active=product_span is not None,
        product=product, product_row_slice=None if product_span is None else list(product_span),
        gate_statistics=gates, tp_size=1, sp_size=1, generated_query_rows=generated,
        reader_policy="current_product_only_on_native_reference_windows")
    return video,audio,result
