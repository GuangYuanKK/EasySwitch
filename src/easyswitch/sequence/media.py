"""Publish native five-second windows and concatenate their picture streams."""
from contextlib import contextmanager
from fractions import Fraction
import gc
import json
import os
from pathlib import Path
import subprocess
import sys


def assemble(parts, output, work):
    import numpy as np
    import soundfile as sf

    pcm, concat, target = work / "episode.wav", work / "pictures.ffconcat", work / "episode.mp4"
    sources = ["ffconcat version 1.0"]
    delay = 0

    def streams(path):
        result = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
        return {item["codec_type"]: item for item in json.loads(result)["streams"]}

    with sf.SoundFile(pcm, "w", samplerate=32000, channels=2, format="WAV", subtype="FLOAT") as dest:
        for video, audio in parts:
            with sf.SoundFile(audio) as waveform:
                if (len(waveform), waveform.samplerate, waveform.channels, waveform.subtype) != (160000, 32000, 2, "FLOAT"):
                    raise ValueError("Invalid five-second native waveform")
                for block in waveform.blocks(blocksize=65536, dtype="float32", always_2d=True):
                    if not np.isfinite(block).all():
                        raise ValueError("Nonfinite audio sample")
                    dest.write(block)
            stream = streams(video)["video"]
            if int(stream["nb_frames"]) != 120 or Fraction(stream["r_frame_rate"]) != 24:
                raise ValueError("Invalid native video window")
            delay = max(delay, int(stream["has_b_frames"]))
            # Our window directories are relative to the temporary episode directory.
            path = Path(video).resolve().relative_to(work.resolve()).as_posix()
            sources.extend(["file '" + path.replace("'", "'\\''") + "'", "duration 5"])
    concat.write_text("\n".join(sources) + "\n")
    seconds = len(parts) * 5
    timing = f"setts=pts=PTS:dts=(N-{delay})/(24*TB):duration=1/(24*TB)"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", "-f", "concat", "-safe", "0",
        "-i", str(concat), "-i", str(pcm), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-bsf:v", timing,
        "-c:a", "aac", "-b:a", "192k", "-ar", "32000", "-ac", "2", "-frames:v", str(seconds * 24),
        "-t", str(seconds), "-movie_timescale", "96000", "-avoid_negative_ts", "disabled", "-use_editlist", "1",
        "-movflags", "+faststart", "-n", str(target)], check=True)
    final = streams(target)
    video, audio = final["video"], final["audio"]
    if (int(video["nb_frames"]) != seconds * 24 or Fraction(video["avg_frame_rate"]) != 24
            or Fraction(video["duration"]) != seconds or Fraction(audio["duration"]) != seconds
            or (int(audio["sample_rate"]), audio["channels"]) != (32000, 2)):
        raise RuntimeError("Invalid final audio/video timeline")
    os.link(target, output)
    return output


@contextmanager
def decoder(model_root, work):
    """Use a separate CUDA process so sampling and VAE memory can be released independently."""
    read_fd, write_fd = os.pipe()
    args = [sys.executable, "-m", "easyswitch.sequence.media", str(model_root), str(work), str(write_fd)]
    try:
        process = subprocess.Popen(args, stdin=subprocess.PIPE, text=True, pass_fds=(write_fd,))
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    try:
        with os.fdopen(read_fd) as responses:
            def receive():
                line = responses.readline()
                if not line:
                    raise RuntimeError(f"VAE worker exited before publication (status {process.poll()})")
                return json.loads(line)

            def publish(index):
                process.stdin.write(str(index) + "\n")
                process.stdin.flush()
                return receive()

            if receive() != {"ready": True}:
                raise RuntimeError("VAE worker failed to initialize")
            yield publish
    finally:
        process.stdin.close()
        try:
            code = process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        if code and sys.exc_info()[0] is None:
            raise RuntimeError(f"VAE worker failed with status {code}")


def _serve(model_root, work, channel):
    import torch
    from easyswitch_core.model import continuation_vae
    from easyswitch_core.model.reference_bank_media import save_h3_video_mp4_streaming

    torch.cuda.set_device(0)
    continuation_vae.save_h3_video_mp4 = save_h3_video_mp4_streaming
    bridge = continuation_vae.ContinuationVAEBridge(model_root=model_root, device="cuda:0", save_reconstruction=False)
    bridge.decoder.video_vae.cpu()
    torch.cuda.empty_cache()
    encode = bridge.decoder.video_vae.encode_images

    def encode_boundary(*args, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        return encode(*args, **kwargs)

    bridge.decoder.video_vae.encode_images = encode_boundary
    print(json.dumps({"ready": True}), file=channel, flush=True)
    for line in sys.stdin:
        index = int(line)
        folder = work / f"window_{index:02}"
        data = torch.load(folder / "sample.pt", map_location="cpu", weights_only=True)
        frame = bridge.publish_segment(data["video"], data["audio"], folder)
        torch.save(frame["next_first_frame_rows"], folder / "boundary.pt")
        reply = {"video": frame["video_path"], "audio": frame["audio_path"]}
        del frame, data
        bridge.decoder.video_vae.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(reply), file=channel, flush=True)


if __name__ == "__main__":
    with os.fdopen(int(sys.argv[3]), "w") as channel:
        _serve(Path(sys.argv[1]), Path(sys.argv[2]), channel)
