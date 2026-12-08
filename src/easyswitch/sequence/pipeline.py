"""Generate one continuous episode from an ordered sequence of product references."""
from contextlib import closing, contextmanager
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .conditions import manifest_inputs
from .media import assemble, decoder


@contextmanager
def publication_room(model, device):
    import torch
    from easyswitch.reader.offload import host_shadow_budget

    def available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        return torch.cuda.mem_get_info(device)[0]

    reserve = 40 * 2**30
    missing = reserve - available()
    if missing <= 0:
        yield
        return
    budget = host_shadow_budget()
    if budget < missing + 2 * 2**30:
        raise RuntimeError("Insufficient host memory to reserve space for the native video decoder")
    moved, seen = [], set()
    moved_bytes = 0
    check_at = missing
    try:
        for module in model.modules():
            tensors = (*module._parameters.values(), *module._buffers.values())
            for t in tensors:
                if t is None or t.device != device or torch.is_inference(t) or id(t) in seen:
                    continue
                seen.add(id(t))
                count = t.numel() * t.element_size()
                if moved_bytes + count > budget:
                    continue
                moved.append(t)
                t.data = t.detach().to("cpu")
                moved_bytes += count
                if moved_bytes >= check_at:
                    if available() >= reserve:
                        break
                    check_at = moved_bytes + 2**30
            else:
                continue
            break
        if available() < reserve:
            raise RuntimeError("Could not reserve 40 GiB for native VAE publication")
        yield
    finally:
        for t in reversed(moved):
            t.data = t.detach().to(device)
        torch.cuda.synchronize(device)


def _sample_window(window, features, references, first, audio_tail, model, reader, memory, device, context):
    import torch
    from easyswitch.reader import packed_product_span, run_student
    from easyswitch_core.model.continuation_contract import make_continuation_inputs
    from easyswitch_core.model.packed_tokens import minimax_h3_unpatchify_video_tokens, minimax_h3_unpack_audio_tokens
    from easyswitch_core.model.ref2va_contract import resolve_ref2va_geometry
    from .solver import teacher, student

    role = window["product"]
    refs = [references["person"]]
    if window["bank_read"]:
        refs.append(references[role])
    rows, shapes = zip(*refs)
    packed, iv, ia, _ = make_continuation_inputs(clean_reference_rows=torch.cat(rows).contiguous(),
        condition_shapes=list(shapes), geometry=resolve_ref2va_geometry(120), width=480, height=864,
        text_token_tags=features["tags"], seed=window["seed"], first_frame_rows=first, previous_audio_rows=audio_tail)
    data = dict(case=window, features=features, packed=packed, iv=iv, ia=ia, seed=window["seed"])
    data["milestones"] = teacher(model, data, device, context, memory, role)
    v, a, _ = run_student(student, reader=reader, product_span=packed_product_span(packed),
                         model=model, d=data, device=device, context=context, memory=memory, product=role)
    nref = int(packed["num_condition_video_rows"])
    naudio = int(packed["num_condition_audio_rows"])
    video = minimax_h3_unpatchify_video_tokens(v[nref:], latent_shape=[37, 27, 15, 24], patch_size=[1, 2, 2])
    audio = minimax_h3_unpack_audio_tokens(a[naudio:], audio_t=414, audio_channel=2)
    return video.contiguous(), audio.contiguous()


def _generate(windows, paths, work):
    import torch
    from easyswitch.reader import load_reader
    from easyswitch.reader.offload import ExactFrozenBlockOffload, host_shadow_budget
    from easyswitch_core.model.continuation_vae import published_audio_tail_rows
    from easyswitch_core.model.identity_bank_io import DisabledIdentityMemory
    from .solver import load_model, single_gpu

    bank = torch.load(work / "bank.pt", map_location="cpu", weights_only=True)
    first, audio_tail = bank["first"], None
    parts = []
    with decoder(paths["model_root"], work) as publish, single_gpu() as (device, context):
        model = load_model(paths["model_root"] / "FL2VA/transformer", paths["lora_path"], device, context)
        with closing(ExactFrozenBlockOffload(model, device, 24, max_host_bytes=host_shadow_budget())):
            reader = load_reader(device, paths["adapter_path"], paths["budget_path"])
            memory = DisabledIdentityMemory()
            for i, window in enumerate(windows):
                folder = work / f"window_{i:02}"
                folder.mkdir()
                print(f"Sampling window {i + 1}/{len(windows)} ({window['case_id']})", flush=True)
                features = torch.load(work / f"condition_{i:02}.pt", map_location="cpu", weights_only=True)
                video, audio = _sample_window(window, features, bank["references"], first, audio_tail,
                                             model, reader, memory, device, context)
                torch.save({"video": video, "audio": audio}, folder / "sample.pt")
                # The native audio latent contains seven codec-padding frames beyond the five-second boundary.
                audio_tail = published_audio_tail_rows(audio)
                del video, audio, features
                with publication_room(model, device):
                    media = publish(i)
                parts.append((media["video"], media["audio"]))
                first = torch.load(folder / "boundary.pt", map_location="cpu", weights_only=True)
    return parts


def run(manifest, paths, output):
    """Render a 45- or 60-second sequence and return the path to its final MP4."""
    windows, assets, first = manifest_inputs(manifest)
    paths = {k: Path(paths[k]).expanduser().resolve(strict=True)
             for k in ("model_root", "lora_path", "adapter_path", "budget_path")}
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise RuntimeError(f"{name} must be on PATH")
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "video.mp4"
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=".sequence-", dir=output) as temporary:
        work = Path(temporary)
        spec = {"windows": windows, "assets": assets, "first": str(first),
                "paths": {k: str(p) for k, p in paths.items()}}
        (work / "inputs.json").write_text(json.dumps(spec, ensure_ascii=False))
        # Separate processes release the text encoder before the sampler is allocated.
        env = os.environ.copy()
        for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
            env.pop(key, None)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        for stage in ("conditions", "sample"):
            subprocess.run([sys.executable, "-m", "easyswitch.sequence.worker", stage, str(work)], env=env, check=True)
        parts = json.loads((work / "media.json").read_text())
        return assemble(parts, target, work)
