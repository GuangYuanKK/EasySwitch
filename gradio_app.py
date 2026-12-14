#!/usr/bin/env python3
"""Local Gradio interface for the full-length EasySwitch demos."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from inference import CASES, ROOT, validate_case

WEIGHT_FLAGS = ("model-root", "lora", "adapter", "budget")
CSS = """
.gradio-container {max-width: 1060px !important; margin: auto;}
@media (max-width: 480px) {
    #references .grid-container {grid-template-columns: repeat(3, minmax(0, 1fr));}
    #references .caption-label {font-size: 11px; padding: 2px 4px; max-width: 95%;}
}
"""


def load_demos():
    """Use the manifests supported by the inference CLI, in its display order."""
    return {code: validate_case(ROOT / "demos" / code / "case.json") for code in CASES}


def describe(case):
    folder = ROOT / "demos" / case["code"]
    images, prompts = {}, []
    for window in case["windows"]:
        for ref in window["references"]:
            role = ref["role"]
            label = "Presenter" if role == "person" else f"Product {role.upper()}"
            images[label] = str(folder / ref["image"])
        start = window["start_seconds"]
        end = start + window["duration_seconds"]
        prompts.append(f"{start}–{end} s  ·  Seed {window['seed']}\n{window['prompt']}")
    gallery = [(path, label) for label, path in images.items()]
    return case["title"], gallery, "\n\n".join(prompts)


def run_case(code, output, weight_args, progress):
    if code not in CASES:
        raise gr.Error("Choose one of the bundled demos.")
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=output))
    video = run_dir / code / "video.mp4"
    log_path = run_dir / "inference.log"
    command = [sys.executable, "-u", str(ROOT / "inference.py"), "--case", code,
               "--output", str(run_dir), *weight_args]
    progress(None, desc=f"Checking {code} and model weights")
    detail = "No complete MP4 was written."
    with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            if line.strip():
                detail = line.strip()[:300]
            if line.startswith(("Generating ", "Window ", "Sampling window ")):
                log.flush()
                progress(None, desc=line.strip())
    if process.returncode or not video.is_file() or video.stat().st_size == 0:
        raise gr.Error(f"Generation failed for {code}. {detail}\nSee {log_path}")
    return str(video), f"Saved {code} to {video}"


def build_app(output, weight_args):
    demos = load_demos()
    choices = [(f"{code}  ·  {case['duration_seconds']} s", code) for code, case in demos.items()]
    first = next(iter(demos))
    title, images, prompts = describe(demos[first])

    def select(code):
        return *describe(demos[code]), None, ""

    def generate(code, progress=gr.Progress()):
        return run_case(code, output, weight_args, progress)

    with gr.Blocks(title="EasySwitch") as app:
        gr.Markdown("# EasySwitch\nChoose a demo to generate the complete video with audio. "
                    "Each segment uses the original prompt and fixed seed.")
        with gr.Row():
            with gr.Column(scale=3, min_width=300):
                case = gr.Dropdown(choices, value=first, label="Case", filterable=False)
                heading = gr.Markdown(title)
                refs = gr.Gallery(images, label="Reference images", elem_id="references",
                                  show_label=False, interactive=False, columns=3,
                                  height="fit-content", object_fit="contain", buttons=["fullscreen"])
                run = gr.Button("Generate full video", variant="primary")
                with gr.Accordion("Prompts and fixed seeds", open=False):
                    text = gr.Textbox(prompts, show_label=False, interactive=False, lines=10, max_lines=16)
            with gr.Column(scale=2, min_width=270):
                video = gr.Video(label="Generated video", interactive=False, height=510, buttons=["download"])
                status = gr.Textbox(label="Output", interactive=False)
        case.input(select, case, [heading, refs, text, video, status], queue=False)
        run.click(generate, case, [video, status], concurrency_limit=1)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "gradio")
    for flag in WEIGHT_FLAGS:
        parser.add_argument(f"--{flag}", type=Path, help=f"Override inference.py --{flag}")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    weights = []
    for flag in WEIGHT_FLAGS:
        path = getattr(args, flag.replace("-", "_"))
        if path is not None:
            weights.extend([f"--{flag}", str(path.expanduser().resolve())])
    app = build_app(output, weights)
    app.queue().launch(server_name="127.0.0.1", server_port=args.port, share=False,
                       allowed_paths=[str(ROOT / "demos"), str(output)],
                       blocked_paths=[str(ROOT / "weights")],
                       theme=gr.themes.Soft(primary_hue="indigo"), footer_links=[], css=CSS)


if __name__ == "__main__":
    main()
