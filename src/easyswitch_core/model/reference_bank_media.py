# Adapted for EasySwitch inference.
"""Publish native H3 RGB frames without whole-video NumPy temporaries.

The quantization formula and x264 settings match output.save_h3_video_mp4.
Only one decoded frame is converted at a time; no frames are replaced, mixed,
interpolated or re-timed. Temporary files stay beside the requested output.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch


def native_rgb_frame(frameCHW: torch.Tensor) -> np.ndarray:
    """Return one contiguous uint8 HWC frame using the original NumPy formula."""
    if (not isinstance(frameCHW, torch.Tensor) or frameCHW.ndim != 3
            or frameCHW.shape[0] != 3 or min(frameCHW.shape[1:]) < 1):
        raise ValueError('native RGB frame must have shape[3,H,W] with positive H/W')
    if frameCHW.dtype not in (torch.uint8, torch.float16, torch.float32, torch.float64):
        raise ValueError('native NumPy RGB conversion requires uint8 or float16/32/64')
    frame = frameCHW.permute(1, 2, 0).detach().cpu().numpy()
    if frameCHW.dtype != torch.uint8:
        if not bool(np.isfinite(frame).all()):
            raise ValueError('native RGB frame contains nonfinite pixels')
        # Keep the source dtype, NumPy clipping/multiplication, and ties-to-even
        # rounding exactly as the original whole-video implementation.
        frame = (frame.clip(0, 1) * 255.0).round().astype('uint8')
    return np.ascontiguousarray(frame)


def _stderr(path: Path) -> str:
    if not path.exists():
        return ''
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 16000))
        return stream.read().decode('utf-8', errors='replace').strip()


def _close_stdin(process):
    try:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
    except (BrokenPipeError, OSError):
        pass


def save_h3_video_mp4_streaming(
    path: Path, *, frames: torch.Tensor, fps: int = 24,
    video_filter: str | None = None, published_frames: int | None = 120,
    crf: int = 12, verify_decode: bool = True,
) -> Path:
    """Atomically publish a video-only MP4, refusing to overwrite an output.

    Default native publication consumes the first120 of124 decoded frames.
    Arbitrary caller-provided filters are passed through as in the original
    function; this implementation adds no filter or image-processing step.
    """
    path = Path(path).resolve()
    if path.suffix.lower() != '.mp4':
        raise ValueError('H3 decoded output path must end in .mp4')
    if path.exists():
        raise FileExistsError('Refusing to overwrite published H3 video: ' + str(path))
    if (not isinstance(frames, torch.Tensor) or frames.ndim != 5
            or frames.shape[0] != 1 or frames.shape[1] != 3
            or min(frames.shape[2:]) < 1):
        raise ValueError('H3 decoded frames must have shape[1,3,T,H,W] with positive T/H/W')
    if frames.dtype not in (torch.uint8, torch.float16, torch.float32, torch.float64):
        raise ValueError('native NumPy RGB conversion requires uint8 or float16/32/64')
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('H3 video output requires a positive finite fps')
    if video_filter is not None and (not isinstance(video_filter, str) or not video_filter or published_frames is None):
        raise ValueError('filtered H3 video output requires a filter and published_frames')
    if published_frames is not None and (type(published_frames) is not int or published_frames < 1):
        raise ValueError('published H3 video frame count must be a positive integer')
    if type(crf) is not int or not 0 <= crf <= 51:
        raise ValueError('x264 CRF must be an integer between0 and51')
    count, height, width = map(int, frames.shape[2:])
    if video_filter is None and published_frames is not None and published_frames > count:
        raise ValueError('published frame count exceeds the decoded source')
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('ffmpeg is required to save H3 decoded video')
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    # The intermediate is on the output filesystem, permitting atomic hard-link
    # publication with no-overwrite semantics. Nothing uses a home-directory cache.
    with tempfile.TemporaryDirectory(prefix='.reference-bank-video-', dir=path.parent) as temporary:
        temporary = Path(temporary)
        encoded = temporary / 'video.mp4'
        error_log = temporary / 'encode.log'
        command = [ffmpeg, '-threads', '1', '-filter_threads', '1', '-filter_complex_threads', '1', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v',
                   f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0', '-an']
        if video_filter is not None:
            command.extend(('-vf', video_filter))
        if published_frames is not None:
            command.extend(('-frames:v', str(published_frames)))
        command.extend(('-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf),
                        '-pix_fmt', 'yuv420p', '-threads:v', '1', '-tune', 'zerolatency',
                        '-x264-params', 'threads=1:lookahead_threads=1:rc-lookahead=0:sync-lookahead=0',
                        str(encoded)))
        # When no filter is present, the encoder discards all source frames
        # after its output limit. Do not materialize or send those ignored frames.
        input_count = count if video_filter is not None or published_frames is None else published_frames
        with error_log.open('wb') as error_stream:
            process = subprocess.Popen(command, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=error_stream)
            try:
                for index in range(input_count):
                    frame = native_rgb_frame(frames[0, :, index])
                    try:
                        process.stdin.write(frame.tobytes(order='C'))
                    except BrokenPipeError:
                        # A filter may reach the requested output limit before
                        # consuming all input. Return code and frame-count checks
                        # below distinguish this normal stop from encoding errors.
                        break
                    del frame
                    if (index + 1) % 24 == 0 or index + 1 == input_count:
                        print(f'[reference-bank media] RGB frames written {index+1}/{input_count}', flush=True)
                _close_stdin(process)
                returncode = process.wait()
            except BaseException:
                _close_stdin(process)
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
        if returncode:
            raise RuntimeError('ffmpeg failed to encode H3 video: ' + _stderr(error_log))
        if not encoded.is_file() or encoded.stat().st_size == 0:
            raise RuntimeError('ffmpeg produced no encoded H3 video')
        if verify_decode:
            verify_log = temporary / 'decode.log'
            with verify_log.open('wb') as error_stream:
                result = subprocess.run([ffmpeg, '-v', 'error', '-xerror', '-i', str(encoded),
                    '-map', '0:v:0', '-f', 'null', '-'], check=False,
                    stdout=subprocess.DEVNULL, stderr=error_stream)
            if result.returncode:
                raise RuntimeError('H3 MP4 decode verification failed: ' + _stderr(verify_log))
            ffprobe = shutil.which('ffprobe')
            if ffprobe is None:
                raise RuntimeError('ffprobe is required to verify H3 frame publication')
            probe_log = temporary / 'probe.log'
            with probe_log.open('wb') as error_stream:
                result = subprocess.run([ffprobe, '-v', 'error', '-count_frames',
                    '-select_streams', 'v:0', '-show_streams', '-of', 'json', str(encoded)],
                    check=False, stdout=subprocess.PIPE, stderr=error_stream)
            if result.returncode:
                raise RuntimeError('H3 MP4 probe failed: ' + _stderr(probe_log))
            metadata = json.loads(result.stdout)
            streams = metadata.get('streams', [])
            expected_count = published_frames if published_frames is not None else count
            if (len(streams) != 1 or streams[0].get('codec_name') != 'h264'
                    or streams[0].get('pix_fmt') != 'yuv420p'
                    or int(streams[0].get('nb_read_frames', -1)) != expected_count):
                raise RuntimeError('H3 MP4 codec or published frame count differs')
        # link() fails atomically if another publisher created path while encoding.
        # The complete verified file is visible at once; no partial output is exposed.
        os.link(encoded, path)
    return path.resolve(strict=True)


__all__ = ['native_rgb_frame', 'save_h3_video_mp4_streaming']
