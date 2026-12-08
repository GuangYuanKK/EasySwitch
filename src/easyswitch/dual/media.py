"""Publish the exact 360-frame / 480000-sample prefix of each native window."""
import subprocess
from pathlib import Path


def published_audio_tail(audio):
    if tuple(audio.shape) != (2, 32, 603):
        raise ValueError("Expected a full native stereo audio latent")
    return audio.detach().cpu().float()[:, :, 560:600].permute(0, 2, 1).reshape(80, 32).contiguous()


def write_window(frames, waveform, rate, work, index):
    import numpy as np

    if tuple(frames.shape) != (1, 3, 362, 864, 480) or tuple(waveform.shape) != (1, 2, 482400) or rate != 32000:
        raise ValueError("Unexpected native decoder geometry or sample rate")
    mode = "xb" if index == 0 else "ab"
    with (work / "frames.rgb").open(mode) as stream:
        for start in range(0, 360, 8):
            rgb = frames[0, :, start:start + 8].permute(1, 2, 3, 0).detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                if not np.isfinite(rgb).all():
                    raise ValueError("Nonfinite video sample")
                rgb = (rgb.clip(0, 1) * 255).round().astype(np.uint8)
            stream.write(rgb.tobytes())
        boundary = rgb[-1].copy()
    pcm = waveform[0, :, :480000].detach().float().cpu().T.contiguous().numpy().astype("<f4", copy=False)
    if not np.isfinite(pcm).all():
        raise ValueError("Nonfinite audio sample")
    with (work / "audio.f32").open(mode) as stream:
        stream.write(pcm.tobytes())
    return boundary


def decode(settings, work, index):
    import torch
    from easyswitch_core.model.output import H3LatentDecoder
    from .conditioning import encode_rows

    root = Path(settings["model_root"]) / "FL2VA"
    latents = torch.load(work / f"latents_{index}.pt", map_location="cpu", weights_only=True)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    decoder = H3LatentDecoder(video_vae_root=root / "video_vae", audio_vae_root=root / "audio_vae",
                              video_parallel_group=None, video_parallel_rank=0, video_parallel_world_size=1)
    decoder.enable_video_vae_batched_tiles()
    decoder.enable_video_vae_cpu_temporal_output()
    decoder.enable_video_vae_keep_on_device_after_decode()
    decoder.video_vae.to(device).eval().requires_grad_(False)
    decoder.audio_vae.to(device).eval().requires_grad_(False)
    frames = decoder.decode_video(video_latents=latents["video"], device=device, offload_after_decode=False)
    waveform, rate = decoder.decode_audio(audio_latents=latents["audio"], device=device)
    boundary = write_window(frames, waveform, rate, work, index)
    if index == 0:
        first, _ = encode_rows(decoder.video_vae, decoder.video_config, boundary)
        torch.save(dict(first=first, audio=published_audio_tail(latents["audio"])), work / "input_1.pt")


def encode_delivery(work, ffmpeg):
    rgb, pcm = work / "frames.rgb", work / "audio.f32"
    if rgb.stat().st_size != 720 * 480 * 864 * 3 or pcm.stat().st_size != 960000 * 2 * 4:
        raise ValueError("Expected two complete video and audio windows")
    target = work / "video.mp4"
    subprocess.run([
        str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "480x864", "-framerate", "24", "-i", str(rgb),
        "-f", "f32le", "-ar", "32000", "-ac", "2", "-i", str(pcm),
        "-map", "0:v:0", "-map", "1:a:0", "-fps_mode", "passthrough",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-profile:a", "aac_low", "-b:a", "192k", "-ar", "32000", "-ac", "2",
        "-movflags", "+faststart", "-n", str(target),
    ], check=True)
    return target
