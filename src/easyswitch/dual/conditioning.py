"""Native per-image VAE registration and joint three-image prompt encoding."""
import gc
from pathlib import Path


def encode_rows(vae, config, image):
    import numpy as np
    import torch
    from easyswitch_core.model.first_frame import normalize_video_latent
    from easyswitch_core.model.packed_tokens import minimax_h3_patchify_video_latent

    pixels = np.asarray(image, dtype=np.uint8).copy()
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            encoded = vae.encode_images([pixels], use_fp16_latent=True)[0]
            latent = encoded.unsqueeze(0).half().float()
        normalized = normalize_video_latent(latent, config).cpu().contiguous()
        rows = minimax_h3_patchify_video_latent(normalized, patch_size=(1, 2, 2)).contiguous()
    shape = tuple(normalized.shape[2:])
    if shape != (1, pixels.shape[0] // 16, pixels.shape[1] // 16) or not torch.isfinite(rows).all():
        raise ValueError("Invalid native image latent")
    return rows, shape


def vae_inputs(settings, work, index):
    import torch
    from PIL import Image, ImageOps
    from easyswitch_core.model.components import load_bundled_video_vae, read_component_config
    from easyswitch_core.model.ref2va_reference import prepare_reference_pixels

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    root = Path(settings["model_root"]) / "FL2VA" / "video_vae"
    vae = load_bundled_video_vae(root).to(device).eval().requires_grad_(False)
    config = read_component_config(root)
    refs = settings["windows"][index]["references"]
    parts, shapes = [], []
    for ref in refs:
        image, _ = prepare_reference_pixels(Path(ref["image"]), width=ref["width"], height=ref["height"])
        rows, shape = encode_rows(vae, config, image)
        parts.append(rows)
        shapes.append(shape)
    torch.save(dict(rows=torch.cat(parts), shapes=shapes), work / f"references_{index}.pt")
    if index == 0:
        with Image.open(refs[0]["image"]) as image:
            first = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (480, 864),
                                 method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        rows, _ = encode_rows(vae, config, first)
        torch.save(dict(first=rows, audio=None), work / "input_0.pt")


def joint_condition(settings, work, index):
    import torch
    from transformers import AutoTokenizer
    from easyswitch.sequence.solver import single_gpu
    from easyswitch_core.model import ref2va_condition as condition
    from easyswitch_core.model.native_image_condition import native_config
    from easyswitch_core.model.text_encoder import MiniMaxH3TextEncoder, load_minimax_h3_text_weights

    window = settings["windows"][index]
    partition = Path(settings["model_root"]) / "FL2VA"
    paths = [r["image"] for r in window["references"]]
    with single_gpu() as (device, context):
        vision = condition.Ref2VAVisionEncoder(partition, device=device, min_pixels=condition.DEFAULT_MIN_PIXELS,
                                               max_pixels=condition.DEFAULT_MAX_PIXELS)
        image, deep, grid = vision.extract(paths)
        image = image.detach().cpu().contiguous()
        deep = [group.detach().cpu().contiguous() for group in deep]
        grid = grid.cpu().contiguous()
        del vision
        gc.collect()
        torch.cuda.empty_cache()
        encoder = MiniMaxH3TextEncoder.allocate(partition / "text_encoder", device=device, context=context)
        load_minimax_h3_text_weights(encoder, partition / "text_encoder")
        encoder.eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(str(partition / "tokenizer"), local_files_only=True)
        features, _ = condition.encode_ref2va_joint_condition(
            encoder, tokenizer, window["prompt"], config=native_config(partition),
            image=image, deepstack=deep, image_grid_thw=grid,
        )
        torch.save(features, work / f"condition_{index}.pt")
