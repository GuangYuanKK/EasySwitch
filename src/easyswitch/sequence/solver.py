"""Single-GPU joint audio/video sampling with teacher audio guidance."""
from contextlib import contextmanager
from datetime import timedelta
import os
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def single_gpu():
    import torch
    from easyswitch_core.distributed import ParallelContext

    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("A single CUDA rank is required")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dist = torch.distributed
    existing = dist.is_initialized()
    with TemporaryDirectory() as tmp:
        if not existing:
            rendezvous = "env://" if all(k in os.environ for k in ("MASTER_ADDR", "MASTER_PORT")) else (Path(tmp) / "rendezvous").as_uri()
            dist.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1,
                                    device_id=device, timeout=timedelta(minutes=30))
        try:
            if dist.get_world_size() != 1:
                raise RuntimeError("Sequence sampling requires one rank")
            group = dist.group.WORLD
            yield device, ParallelContext(1, 0, 1, 0, group, group)
        finally:
            if not existing:
                dist.destroy_process_group()


def load_model(transformer_path, lora_path, device, context):
    from easyswitch_core.inference.fused_kernels import enable_h3_sol_engine_fusions, enable_h3_fused_qkv_preprocess
    from easyswitch_core.inference.lora_checkpoint import (
        apply_h3_lora_checkpoint, materialize_h3_lora_bf16_buffers_, enable_h3_fused_lora_row_reduce_,
    )
    from easyswitch_core.model.continuation_dit import SharedFL2VAReferenceDiT
    from easyswitch_core.model.layers import set_inference_packed_dense_attention
    from easyswitch_core.model.weight_loading import load_minimax_h3_dit_weights

    set_inference_packed_dense_attention(True)
    enable_h3_sol_engine_fusions()
    enable_h3_fused_qkv_preprocess()
    model = SharedFL2VAReferenceDiT.allocate(device, parallel_context=context)
    load_minimax_h3_dit_weights(model, Path(transformer_path))
    model.eval().requires_grad_(False)
    receipt = apply_h3_lora_checkpoint(model, Path(lora_path))
    materialize_h3_lora_bf16_buffers_(model)
    enable_h3_fused_lora_row_reduce_(model)
    model.bind_official_lora_receipt(receipt)
    return model


def _sample(model, d, device, context, memory, product, role):
    import torch
    from easyswitch_core.denoise_schedule import DISTILLED_STATE_INDICES, select_time_shift_sigmas
    from easyswitch_core.model.continuation_contract import ContinuationDenoiseBranch
    from easyswitch_core.model.denoise import minimax_h3_denoise_loop

    packed = d["packed"]
    video, audio = d["iv"], d["ia"]
    nvideo = int(packed["num_condition_video_rows"]) + int(packed["continuation_first_frame_rows"])
    naudio = int(packed["num_condition_audio_rows"])
    anchors = video[:nvideo].to(device), audio[:naudio].to(device)
    is_student = role == "student"
    schedule = {"num_steps": 50, "state_indices": DISTILLED_STATE_INDICES} if is_student else {"num_steps": 10}
    targets = [m.to(device) for m in d["milestones"]] if is_student else []
    if is_student and len(targets) != 3:
        raise ValueError("Student sampling requires three teacher audio milestones")
    state = "hold" if is_student else d.get("case", {}).get("phase", "enter")
    mode = "capture" if state == "enter" else "read"
    milestones = []

    def forward(active_model, kwargs, step):
        with memory.context(model=active_model, packed=packed, product=product, role=role,
                            step=step, mode=mode, state=state):
            return active_model(**kwargs)

    def step_finished(step, visual, sound):
        if is_student:
            sound[naudio:].copy_(targets[step])
        elif step + 1 in (3, 6, 9):
            milestones.append(sound[naudio:].detach().cpu().clone())
        if not torch.equal(visual[:nvideo], anchors[0]) or not torch.equal(sound[:naudio], anchors[1]):
            raise RuntimeError("A fixed image or audio prefix changed during sampling")
        if not (torch.isfinite(visual).all() and torch.isfinite(sound).all()):
            raise RuntimeError("Nonfinite denoising state")

    torch.manual_seed(d["seed"])
    torch.cuda.manual_seed_all(d["seed"])
    with (model.student_mode() if is_student else model.teacher_mode()), torch.inference_mode():
        branch = ContinuationDenoiseBranch(packed=packed, text_embeddings=d["features"]["hidden"],
                    token_tags=packed["token_tags"], device=device, parallel_context=context)
        branch.static_kwargs["prompt_embeds"] = model.refine_prompt_embeds(
            branch.static_kwargs["prompt_embeds"], branch.refiner_cu_seqlens, device=device)
        branch.static_kwargs["rope_cache"] = model.build_rope_cache(branch.img_position_ids, device=device)
        visual, sound = minimax_h3_denoise_loop(
            model=model, positive=branch, initial_video_rows=video, initial_audio_rows=audio,
            sigmas_video=select_time_shift_sigmas(shift_scale=12., **schedule),
            sigmas_audio=select_time_shift_sigmas(shift_scale=3., **schedule),
            device=device, model_forward=forward, on_step=step_finished)
        if is_student:
            if not torch.equal(sound[naudio:], targets[-1]):
                raise RuntimeError("Final student audio differs from its teacher")
            return visual.detach().cpu().clone(), sound.detach().cpu().clone(), {"steps": 3}
        return milestones


def teacher(model, d, device, context, memory, product):
    """Return the audio states after teacher updates 3, 6 and 9."""
    return _sample(model, d, device, context, memory, product, "teacher")


def student(*, model, d, device, context, memory, product):
    """Run three student updates using the teacher's audio milestones."""
    return _sample(model, d, device, context, memory, product, "student")
