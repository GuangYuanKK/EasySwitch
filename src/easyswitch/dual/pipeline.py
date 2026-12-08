"""Prepare each window from its own images and continue across the published boundary."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def read_windows(manifest):
    """Resolve images relative to the manifest, preserving the exact prompt bytes."""
    if isinstance(manifest, dict):
        source = manifest
        base = Path.cwd()
    else:
        path = Path(manifest).resolve(strict=True)
        source = json.loads(path.read_bytes())
        base = path.parent
    if (source["protocol"], source["width"], source["height"], source["fps"], source["duration_seconds"]) != (
        "dual_pair", 480, 864, 24, 30
    ) or len(source["windows"]) != 2:
        raise ValueError("The dual-pair protocol requires two 15-second windows at 480 × 864 and 24 fps")
    windows = []
    for i, window in enumerate(source["windows"]):
        prompt = window["prompt"]
        seed = window["seed"]
        roles = ("person", "A", "B") if i == 0 else ("person", "C", "D")
        if (window["start_seconds"], window["duration_seconds"]) != (15 * i, 15):
            raise ValueError(f"Unexpected interval for window {i}")
        if type(seed) is not int or seed < 0 or not isinstance(prompt, str) or not prompt:
            raise ValueError(f"Invalid seed or prompt for window {i}")
        if hashlib.sha256(prompt.encode()).hexdigest() != window["prompt_sha256"]:
            raise ValueError(f"Prompt checksum differs for window {i}")
        if tuple(r["role"] for r in window["references"]) != roles:
            raise ValueError(f"Window {i} requires references in {roles} order")
        references = []
        for ref in window["references"]:
            image = (base / ref["image"]).resolve(strict=True)
            if hashlib.sha256(image.read_bytes()).hexdigest() != ref["sha256"]:
                raise ValueError(f"Reference checksum differs for {image.name}")
            box = ref["reference_geometry"]
            if any(type(box[k]) is not int or box[k] < 32 or box[k] % 32 for k in ("width", "height")):
                raise ValueError(f"Invalid reference bounding box for {image.name}")
            references.append(dict(image=str(image), role=ref["role"], width=box["width"], height=box["height"]))
        windows.append(dict(prompt=prompt, seed=seed, references=references))
    return windows


def generate(manifest, *, model_root, lora_path, adapter_path, budget_path, output_dir):
    """Generate a 30-second audiovisual MP4 and return its path."""
    windows = read_windows(manifest)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg must be available on PATH")
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "video.mp4"
    if target.exists():
        raise FileExistsError(target)
    weights = {name: str(Path(path).resolve(strict=True)) for name, path in (
        ("model_root", model_root), ("lora_path", lora_path), ("adapter_path", adapter_path), ("budget_path", budget_path)
    )}
    env = os.environ.copy()
    for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    with TemporaryDirectory(prefix=".dual-", dir=destination) as temp:
        work = Path(temp)
        config = work / "settings.json"
        config.write_text(json.dumps(dict(windows=windows, **weights)), encoding="utf-8")
        for index in range(2):
            for stage in ("vae", "condition", "sample", "decode"):
                print(f"Window {index + 1}/2: {stage}", flush=True)
                subprocess.run([sys.executable, "-m", "easyswitch.dual.worker", stage, str(config), str(index)],
                               env=env, check=True)
        from .media import encode_delivery
        result = encode_delivery(work, ffmpeg)
        # Keep partial encodes private. Concurrent runs publish only one complete file.
        os.link(result, target)
    return target
