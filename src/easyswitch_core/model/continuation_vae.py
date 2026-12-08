# Adapted for EasySwitch inference.
"""Online native-VAE bridge between independent five-second native requests.

The same video VAE decodes a generated segment and re-encodes its *published*
last RGB frame. The resident DiT is never moved or accessed by this module.
Cropping native 124-frame/207-audio-latent requests to five seconds is explicit:
120 frames, 160000 waveform samples, and audio continuation latents 160:200.
There is no frame replacement, crossfade, time stretch, or video concatenation.
"""
from __future__ import annotations

from contextlib import nullcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image
import torch

from .first_frame import normalize_video_latent
from .output import H3LatentDecoder
from .reference_bank_media import save_h3_video_mp4_streaming as save_h3_video_mp4
from .packed_tokens import minimax_h3_patchify_video_latent

FPS = 24
PUBLISHED_FRAMES = 120
SAMPLE_RATE = 32000
PUBLISHED_SAMPLES = 160000
ENCODE_SEED = 42


def _tensor_sha256(value: torch.Tensor) -> str:
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def published_audio_tail_rows(audio_latents: torch.Tensor) -> torch.Tensor:
    if tuple(audio_latents.shape) != (2, 32, 207):
        raise ValueError("Expected one native stereo audio latent [2,32,207]")
    # Five seconds ends at latent 200. The seven codec-padding latents are not
    # part of the published audio and must not appear in the continuation tail.
    return audio_latents.detach().cpu().float()[:, :, 160:200].permute(0, 2, 1).reshape(80, 32).contiguous()


def _media(command: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError("Media operation failed: " + result.stderr.decode(errors="replace").strip())
    return result


def validate_segment_probe(probe: dict, *, width: int, height: int) -> None:
    video = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    audio = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    if (video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p"
            or int(video.get("width", 0)) != width or int(video.get("height", 0)) != height
            or int(video.get("nb_frames", 0)) != PUBLISHED_FRAMES
            or Fraction(video.get("r_frame_rate", "0/1")) != FPS
            or abs(float(video.get("duration", -1)) - 5.0) > 1 / FPS):
        raise RuntimeError("Published video does not contain exactly 120 H264 frames at 24fps")
    if (audio.get("codec_name") != "aac" or int(audio.get("sample_rate", 0)) != SAMPLE_RATE
            or int(audio.get("channels", 0)) != 2
            or abs(float(probe.get("format", {}).get("duration", -1)) - 5.0) > .05):
        raise RuntimeError("Published audio must be five-second 32kHz stereo AAC")


def _publish_media(*, frames: torch.Tensor, waveform: torch.Tensor, output_dir: Path,
                   stem: str, crf: int) -> dict:
    """Encode, strictly decode, then extract actual H264 boundary RGB frames."""
    import soundfile as sf
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required for segment publication")
    if frames.shape[2] != PUBLISHED_FRAMES or tuple(waveform.shape) != (1, 2, PUBLISHED_SAMPLES):
        raise ValueError("Media publisher must receive exactly five seconds")
    video_path, audio_path = output_dir / (stem + ".mp4"), output_dir / (stem + ".wav")
    if video_path.exists() or audio_path.exists():
        raise FileExistsError("Refusing to overwrite an already published segment")
    height, width = frames.shape[-2:]
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=output_dir) as temporary:
        temporary = Path(temporary)
        video_only = temporary / "video_only.mp4"
        # The existing writer uses nested TemporaryDirectory. Direct even those
        # temporary files into the mounted segment directory and restore state.
        original_tempdir = tempfile.tempdir
        try:
            tempfile.tempdir = str(temporary)
            save_h3_video_mp4(video_only, frames=frames, fps=FPS, crf=crf,
                              published_frames=PUBLISHED_FRAMES, verify_decode=True)
        finally:
            tempfile.tempdir = original_tempdir
        sf.write(audio_path, waveform[0].T.float().numpy(), SAMPLE_RATE, subtype="FLOAT")
        wav = sf.info(audio_path)
        if wav.frames != PUBLISHED_SAMPLES or wav.samplerate != SAMPLE_RATE or wav.channels != 2:
            raise RuntimeError("Published WAV has an invalid sample count or channel layout")
        pending = temporary / "muxed.mp4"
        _media([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(video_only),
                "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0",
                "-frames:v", str(PUBLISHED_FRAMES), "-t", "5", "-c:v", "copy", "-c:a", "aac",
                "-profile:a", "aac_low", "-b:a", "192k", "-ar", str(SAMPLE_RATE), "-ac", "2",
                "-movflags", "+faststart", "-n", str(pending)])
        probe = json.loads(_media([ffprobe, "-v", "error", "-show_format", "-show_streams",
                                  "-of", "json", str(pending)]).stdout)
        validate_segment_probe(probe, width=width, height=height)
        _media([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(pending),
                "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"])
        boundaries = _media([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(pending),
                "-map", "0:v:0", "-vf", "select=eq(n\\,0)+eq(n\\,119)", "-fps_mode", "passthrough",
                "-frames:v", "2", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]).stdout
        if len(boundaries) != 2 * height * width * 3:
            raise RuntimeError("Could not extract the first and published last H264 frames")
        rgb = np.frombuffer(boundaries, dtype=np.uint8).reshape(2, height, width, 3).copy()
        pending.replace(video_path)
    return {"video_path": str(video_path), "audio_path": str(audio_path), "probe": probe,
            "strict_av_decode": True, "first_frame_rgb": rgb[0], "last_frame_rgb": rgb[1],
            "video_sha256": _file_sha256(video_path), "audio_wav_sha256": _file_sha256(audio_path)}


class ContinuationVAEBridge:
    """One rank-zero VAE instance; give each call its own output directory.

    A supplied decoder/media_publisher permits small CPU contract tests only;
    production constructs the bundled decoder and requires a CUDA device.
    """

    def __init__(self, *, model_root: Path, device="cuda:0", width: int = 480,
                 height: int = 864, segment_index_start: int = 0, decoder=None,
                 media_publisher=None, save_reconstruction: bool = True, crf: int = 12):
        self.device = torch.device(device)
        if self.device.type != "cuda" and decoder is None:
            raise ValueError("Production continuation VAE bridge requires CUDA")
        if (width < 32 or height < 32 or width % 32 or height % 32
                or segment_index_start < 0):
            raise ValueError("Bridge canvas must use positive 32px multiples and a nonnegative index")
        root = Path(model_root).expanduser().resolve(strict=True)
        self.video_root, self.audio_root = root / "FL2VA/video_vae", root / "FL2VA/audio_vae"
        if decoder is None:
            self.video_root = self.video_root.resolve(strict=True)
            self.audio_root = self.audio_root.resolve(strict=True)
            decoder = H3LatentDecoder(video_vae_root=self.video_root, audio_vae_root=self.audio_root,
                video_parallel_group=None, video_parallel_rank=0, video_parallel_world_size=1)
        self.decoder = decoder
        self.decoder.enable_video_vae_batched_tiles()
        self.decoder.enable_video_vae_cpu_temporal_output()
        self.decoder.enable_video_vae_keep_on_device_after_decode()
        self.decoder.video_vae.to(self.device).eval().requires_grad_(False)
        self.width, self.height = width, height
        self.segment_index = segment_index_start
        self.save_reconstruction = save_reconstruction
        self.crf = crf
        self.media_publisher = media_publisher or _publish_media

    @torch.inference_mode()
    def publish_segment(self, video_latents: torch.Tensor, audio_latents: torch.Tensor,
                        output_dir: Path) -> dict:
        started = time.monotonic()
        expected_video = (1, 24, 37, self.height // 16, self.width // 16)
        if tuple(video_latents.shape) != expected_video or tuple(audio_latents.shape) != (2, 32, 207):
            raise ValueError("Continuation bridge requires one native 37-video/207-audio-latent request")
        if (not video_latents.is_floating_point() or not audio_latents.is_floating_point()
                or not bool(torch.isfinite(video_latents).all())
                or not bool(torch.isfinite(audio_latents).all())):
            raise ValueError("Continuation latents must be finite floating-point tensors")
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if (output_dir / "last_frame.png").exists() or (output_dir / "continuation_receipt.json").exists():
            raise FileExistsError("Every segment needs a new output directory; refusing to overwrite QA")
        stem = f"segment_{self.segment_index:02d}"
        source_hashes = {"video_latents_sha256": _tensor_sha256(video_latents),
                         "audio_latents_sha256": _tensor_sha256(audio_latents)}
        decoded = self.decoder.decode_video(video_latents=video_latents, device=self.device,
                                             offload_after_decode=False)
        if (tuple(decoded.shape) != (1, 3, 124, self.height, self.width)
                or not decoded.is_floating_point() or not bool(torch.isfinite(decoded).all())):
            raise RuntimeError("VAE must decode 124 finite canonical floating-point RGB frames")
        published = decoded[:, :, :PUBLISHED_FRAMES]
        waveform, sample_rate = self.decoder.decode_audio(audio_latents=audio_latents, device=self.device)
        if (sample_rate != SAMPLE_RATE or tuple(waveform.shape[:2]) != (1, 2)
                or waveform.shape[-1] < PUBLISHED_SAMPLES or not bool(torch.isfinite(waveform).all())):
            raise RuntimeError("VAE must decode at least 160000 finite stereo samples at 32000Hz")
        native_samples = int(waveform.shape[-1])
        waveform = waveform[:, :, :PUBLISHED_SAMPLES].detach().cpu().float().contiguous()
        media = self.media_publisher(frames=published, waveform=waveform, output_dir=output_dir,
                                     stem=stem, crf=self.crf)
        first_rgb, last_rgb = media.pop("first_frame_rgb"), media.pop("last_frame_rgb")
        for rgb in (first_rgb, last_rgb):
            if rgb.dtype != np.uint8 or rgb.shape != (self.height, self.width, 3):
                raise RuntimeError("Published boundary RGB must be uint8 HWC at the target canvas")
        first_path, last_path = output_dir / "first_frame.png", output_dir / "last_frame.png"
        Image.fromarray(first_rgb).save(first_path)
        Image.fromarray(last_rgb).save(last_path)
        del decoded, published
        vae = self.decoder.video_vae
        autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
        reconstruction = None
        with torch.random.fork_rng(devices=[]):
            # Bundled posterior sampling explicitly draws CPU noise. Preserve
            # the caller's CPU state and leave all GPU RNG streams untouched.
            torch.random.default_generator.manual_seed(ENCODE_SEED)
            with autocast:
                encoded = vae.encode_images([last_rgb.copy()], use_fp16_latent=True)[0]
                raw = encoded.unsqueeze(0).half().float()
                if tuple(raw.shape) != (1, 24, 1, self.height // 16, self.width // 16):
                    raise RuntimeError("Published last-frame VAE encoding has an invalid shape")
                if self.save_reconstruction:
                    reconstruction = vae.decode_base(raw, frame_num=1, process_image=True)
                    reconstruction = vae.processor.revert_tensor(reconstruction)
        normalized = normalize_video_latent(raw, self.decoder.video_config).detach().cpu().contiguous()
        rows = minimax_h3_patchify_video_latent(normalized, patch_size=(1, 2, 2)).contiguous()
        expected_rows = (self.height // 32) * (self.width // 32)
        if tuple(rows.shape) != (expected_rows, 96) or rows.dtype != torch.float32 or not bool(torch.isfinite(rows).all()):
            raise RuntimeError("Invalid re-encoded first-frame condition rows")
        reconstruction_psnr = None
        reconstruction_path = None
        if reconstruction is not None:
            if reconstruction.ndim == 5 and reconstruction.shape[2] == 1:
                reconstruction = reconstruction[:, :, 0]
            if tuple(reconstruction.shape) != (1, 3, self.height, self.width):
                raise RuntimeError("Invalid published-frame VAE reconstruction")
            rebuilt = reconstruction[0].float().clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            reconstruction_path = output_dir / "last_frame_vae_reconstruction.png"
            Image.fromarray(rebuilt).save(reconstruction_path)
            mse = float(np.mean((last_rgb.astype(np.float32) - rebuilt.astype(np.float32)) ** 2))
            reconstruction_psnr = 10 * math.log10(255 ** 2 / max(mse, 1e-12))
        # Return ordinary CPU tensors, so callers can broadcast/copy the next
        # condition outside this inference-mode publication method as well.
        with torch.inference_mode(False):
            rows = rows.clone()
            normalized = normalized.clone()
            tail = published_audio_tail_rows(audio_latents).clone()
        receipt = {"method": "published_last_frame_native_VAE_continuation", "segment_index": self.segment_index,
            "fps": FPS, "native_frames": 124, "frames": PUBLISHED_FRAMES, "duration_seconds": 5.0,
            "sample_rate": SAMPLE_RATE, "audio_samples": PUBLISHED_SAMPLES,
            "native_audio_samples": native_samples, "native_frames_dropped_from_tail": 4,
            "last_frame_index": 119, "last_frame_source": "strictly_decoded_published_H264_frame_119",
            "first_frame_path": str(first_path), "last_frame_path": str(last_path),
            "first_frame_pixels_sha256": hashlib.sha256(first_rgb.tobytes()).hexdigest(),
            "last_frame_pixels_sha256": hashlib.sha256(last_rgb.tobytes()).hexdigest(),
            "last_frame_png_sha256": _file_sha256(last_path),
            "next_first_frame_rows_sha256": _tensor_sha256(rows),
            "next_first_frame_rows_shape": list(rows.shape), "vae_seed": ENCODE_SEED,
            "fp16_roundtrip_before_normalization": True,
            "reference_reconstruction_psnr_db": reconstruction_psnr,
            "reference_reconstruction_path": str(reconstruction_path) if reconstruction_path else None,
            "published_audio_tail_latent_slice": [160, 200], "audio_padding_latents_excluded": [200, 207],
            "published_audio_tail_rows_sha256": _tensor_sha256(tail),
            "video_vae_reused_for_decode_and_encode": True, "video_vae_offloaded": False,
            "video_vae_parallel_world_size": 1, "batched_spatial_tiles": True, "cpu_temporal_output": True,
            "video_decode_receipt": dict(self.decoder.last_video_decode_receipt or {}),
            "rgb_frame_replacement": False, "crossfade": False, "video_retiming": False,
            "video_vae_component": str(self.video_root), "audio_vae_component": str(self.audio_root),
            "wall_seconds": time.monotonic() - started, **source_hashes, **media}
        torch.save({"rows": rows, "normalized_latent": normalized, "receipt": receipt},
                   output_dir / "next_first_frame_condition.pt")
        _json(output_dir / "continuation_receipt.json", receipt)
        self.segment_index += 1
        return {"next_first_frame_rows": rows, "published_audio_tail_rows": tail,
                "video_path": media["video_path"], "audio_path": media["audio_path"],
                "first_frame_path": str(first_path), "last_frame_path": str(last_path),
                "fps": FPS, "frames": PUBLISHED_FRAMES, "audio_samples": PUBLISHED_SAMPLES,
                "receipt": receipt}


__all__ = ["ContinuationVAEBridge", "published_audio_tail_rows", "validate_segment_probe"]
