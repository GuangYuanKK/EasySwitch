"""Register reference images and encode each window's joint image/text prompt."""
from hashlib import sha256
import json
from pathlib import Path


def manifest_inputs(manifest):
    if isinstance(manifest, dict):
        config = manifest
        base = Path(config.get("case_dir", ".")).resolve()
    else:
        path = Path(manifest).resolve(strict=True)
        config = json.loads(path.read_text())
        base = path.parent
    if (config["protocol"], config["width"], config["height"], config["fps"]) != ("sequence", 480, 864, 24):
        raise ValueError("Expected a 480 × 864 sequence at 24 fps")
    windows, assets = config["windows"], {}
    if len(windows) not in (9, 12) or config["duration_seconds"] != 5 * len(windows):
        raise ValueError("Expected nine or twelve five-second windows")
    for i, window in enumerate(windows):
        product = window["product"]
        active = i % 3 == 0
        if (window["start_seconds"] != i * 5 or window["duration_seconds"] != 5 or type(window["seed"]) is not int
                or window["bank_read"] is not active or (window["phase"] == "enter") != active):
            raise ValueError(f"Invalid entry or timing in window {i}")
        refs = window["references"]
        if [r["role"] for r in refs] != (["person", product] if active else ["person"]):
            raise ValueError(f"Wrong reference roles in window {i}")
        if sha256(window["prompt"].encode("utf-8")).hexdigest() != window["prompt_sha256"]:
            raise ValueError(f"Prompt checksum mismatch in window {i}")
        if not active and product != windows[i - 1]["product"]:
            raise ValueError(f"Changed product outside its entry window {i}")
        for ref in refs:
            geometry = ref["reference_geometry"]
            entry = (str((base / ref["image"]).resolve(strict=True)), ref["sha256"], geometry["width"], geometry["height"])
            if ref["role"] in assets and assets[ref["role"]] != entry:
                raise ValueError(f"Reference for {ref['role']} changes within the episode")
            assets[ref["role"]] = entry
    for path, digest, _, _ in assets.values():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reference checksum mismatch: {path}")
    first = (base / config["first_frame_image"]).resolve(strict=True)
    expected = config.get("first_frame_sha256")
    if expected and sha256(first.read_bytes()).hexdigest() != expected:
        raise ValueError(f"First-frame checksum mismatch: {first}")
    return windows, assets, first


def _encoded_rows(image, width, height, vae, config, device):
    import numpy as np
    import torch
    from easyswitch_core.model.first_frame import normalize_video_latent
    from easyswitch_core.model.packed_tokens import minimax_h3_patchify_video_latent
    from easyswitch_core.model.ref2va_reference import prepare_reference_pixels

    pixels, _ = prepare_reference_pixels(Path(image), width=width, height=height)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(42)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            encoded = vae.encode_images([np.asarray(pixels).copy()], use_fp16_latent=True)[0]
            raw = encoded.unsqueeze(0).half().float()
        latent = normalize_video_latent(raw, config).cpu().contiguous()
        rows = minimax_h3_patchify_video_latent(latent, patch_size=(1, 2, 2)).contiguous()
    return rows, tuple(latent.shape[2:])


def encode_inputs(windows, assets, first, root, work, device, context):
    import gc
    import torch
    from PIL import Image
    from transformers import AutoTokenizer
    from easyswitch_core.model.components import load_bundled_video_vae, read_component_config
    from easyswitch_core.model.native_image_condition import native_config
    from easyswitch_core.model.ref2va_condition import (
        DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS, Ref2VAVisionEncoder, encode_ref2va_joint_condition,
    )
    from easyswitch_core.model.text_encoder import MiniMaxH3TextEncoder, load_minimax_h3_text_weights

    with Image.open(first) as image:
        if image.size != (480, 864):
            raise ValueError("The first-frame image must match the sequence canvas")
    partition = root / "FL2VA"
    vae_path = partition / "video_vae"
    vae_config = read_component_config(vae_path)
    vae = load_bundled_video_vae(vae_path).to(device).eval().requires_grad_(False)
    rows = {key: _encoded_rows(path, w, h, vae, vae_config, device)
            for key, (path, _, w, h) in assets.items()}
    first_rows, shape = _encoded_rows(first, 480, 864, vae, vae_config, device)
    if shape != (1, 54, 30) or tuple(first_rows.shape) != (405, 96):
        raise ValueError("Invalid first-frame latent geometry")
    torch.save({"references": rows, "first": first_rows}, work / "bank.pt")
    del vae, rows, first_rows
    gc.collect()
    torch.cuda.empty_cache()

    vision = Ref2VAVisionEncoder(partition, device=device, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)
    visual = {}
    for key, (path, _, _, _) in assets.items():
        image, deep, grid = vision.extract([path])
        visual[key] = (image.detach().cpu().contiguous(), [x.detach().cpu().contiguous() for x in deep], grid.cpu().contiguous())
        del image, deep, grid
    del vision
    gc.collect()
    torch.cuda.empty_cache()

    encoder = MiniMaxH3TextEncoder.allocate(partition / "text_encoder", device=device, context=context)
    load_minimax_h3_text_weights(encoder, partition / "text_encoder")
    encoder.eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(str(partition / "tokenizer"), local_files_only=True)
    config = native_config(partition)
    for i, window in enumerate(windows):
        image, deep, grid = visual["person"]
        if window["bank_read"]:
            obj, layers, grid_obj = visual[window["product"]]
            image = torch.cat((image, obj))
            deep = [torch.cat((p, o)) for p, o in zip(deep, layers)]
            grid = torch.cat((grid, grid_obj))
        features, _ = encode_ref2va_joint_condition(encoder, tokenizer, window["prompt"], config=config,
                                                  image=image, deepstack=deep, image_grid_thw=grid)
        torch.save(features, work / f"condition_{i:02}.pt")
        print(f"Encoded prompt {i + 1}/{len(windows)}", flush=True)
