"""Sample a native 15-second window with the three-step reference reader."""
import gc
from pathlib import Path


def sample(settings, work, index):
    import torch
    from easyswitch.reader import load_reader, packed_product_span, run_student
    from easyswitch.reader.offload import ExactFrozenBlockOffload, host_shadow_budget
    from easyswitch.sequence.solver import load_model, single_gpu, student, teacher
    from easyswitch_core.model.continuation_contract import make_continuation_inputs
    from easyswitch_core.model.identity_bank_io import DisabledIdentityMemory
    from easyswitch_core.model.packed_tokens import minimax_h3_unpatchify_video_tokens, minimax_h3_unpack_audio_tokens
    from easyswitch_core.model.ref2va_contract import resolve_ref2va_geometry

    ref = torch.load(work / f"references_{index}.pt", map_location="cpu", weights_only=True)
    features = torch.load(work / f"condition_{index}.pt", map_location="cpu", weights_only=True)
    boundary = torch.load(work / f"input_{index}.pt", map_location="cpu", weights_only=True)
    first, history = boundary["first"], boundary["audio"]
    if tuple(first.shape) != (405, 96) or (index == 0) != (history is None):
        raise ValueError("Unexpected first frame or audio continuation")
    if history is not None and tuple(history.shape) != (80, 32):
        raise ValueError("Expected 40 audio latents per channel from the previous window")
    window = settings["windows"][index]
    geometry = resolve_ref2va_geometry(360, fps=24)
    packed, video, audio, _ = make_continuation_inputs(
        clean_reference_rows=ref["rows"], condition_shapes=ref["shapes"], geometry=geometry,
        width=480, height=864, text_token_tags=features["tags"], seed=window["seed"],
        first_frame_rows=first, previous_audio_rows=history,
    )
    data = dict(case={"phase": "enter"}, packed=packed, features=features, iv=video, ia=audio, seed=window["seed"])
    product = "+".join(ref["role"] for ref in window["references"][1:])
    memory = DisabledIdentityMemory()
    with single_gpu() as (device, context):
        model = load_model(Path(settings["model_root"]) / "FL2VA/transformer", settings["lora_path"], device, context)
        offload = ExactFrozenBlockOffload(model, device, 24, max_host_bytes=host_shadow_budget())
        try:
            data["milestones"] = teacher(model, data, device, context, memory, product)
            gc.collect()
            torch.cuda.empty_cache()
            reader = load_reader(device, Path(settings["adapter_path"]), Path(settings["budget_path"]))
            vr, ar, _ = run_student(student, reader=reader, product_span=packed_product_span(packed),
                                    model=model, d=data, device=device, context=context, memory=memory, product=product)
            receipt = offload.receipt()
            if receipt["block_loads"] != 24 * 12 or receipt["block_unloads"] != 24 * 12:
                raise RuntimeError("Incomplete 9-teacher / 3-student block traversal")
        finally:
            offload.close()
    nvideo, naudio = int(packed["num_condition_video_rows"]), int(packed["num_condition_audio_rows"])
    video = minimax_h3_unpatchify_video_tokens(vr[nvideo:], latent_shape=[107, 27, 15, 24],
                                               patch_size=[1, 2, 2]).contiguous()
    audio = minimax_h3_unpack_audio_tokens(ar[naudio:], audio_t=1206, audio_channel=2).contiguous()
    if tuple(video.shape) != (1, 24, 107, 54, 30) or tuple(audio.shape) != (2, 32, 603):
        raise ValueError("Unexpected unpadded 15-second sampling output")
    torch.save(dict(video=video, audio=audio), work / f"latents_{index}.pt")
