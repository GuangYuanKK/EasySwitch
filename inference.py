#!/usr/bin/env python3
"""Generate the bundled EasySwitch audiovisual demos on one Hopper GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
CASES = ('A-S007', 'A-S013', 'A-S014', 'A-S016', 'A-S028', 'A-S029', 'E014', 'H001', 'H009', 'H018')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def validate_case(path):
    data = json.loads(path.read_bytes())
    if data['code'] != path.parent.name or (data['width'], data['height'], data['fps']) != (480, 864, 24):
        raise ValueError(f'Invalid case identifier or dimensions in {path}')
    if data['protocol'] == 'dual_pair':
        from easyswitch.dual.pipeline import read_windows
        read_windows(path)
    elif data['protocol'] == 'sequence':
        from easyswitch.sequence.conditions import manifest_inputs
        manifest_inputs(path)
    else:
        raise ValueError('Unknown generation protocol')
    elapsed = 0
    for window in data['windows']:
        if window['start_seconds'] != elapsed or window['duration_seconds'] != (15 if data['protocol'] == 'dual_pair' else 5):
            raise ValueError(f'Nonconsecutive intervals in {path}')
        elapsed += window['duration_seconds']
        if digest_text(window['prompt']) != window['prompt_sha256'] or type(window['seed']) is not int:
            raise ValueError(f'Invalid prompt or seed in {path}')
        for ref in window['references']:
            image = (path.parent / ref['image']).resolve(strict=True)
            if digest(image) != ref['sha256']:
                raise ValueError(f'Image checksum differs for {image}')
    if elapsed != data['duration_seconds']:
        raise ValueError(f'Window durations differ from the complete duration in {path}')
    if 'first_frame_image' in data:
        frame = (path.parent / data['first_frame_image']).resolve(strict=True)
        if digest(frame) != data['first_frame_sha256']:
            raise ValueError(f'Initial frame checksum differs in {path}')
    return data


def digest_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def validate_weights(paths):
    root = paths['model_root']
    for component in ('transformer', 'text_encoder', 'tokenizer', 'video_vae', 'audio_vae'):
        if not (root / 'FL2VA' / component).is_dir():
            raise FileNotFoundError(f'Missing {root / "FL2VA" / component}. Follow the model download command in README.md.')
    # Both large networks are sharded. Check every indexed shard before allocating GPU memory.
    for component in ('transformer', 'text_encoder'):
        folder = root / 'FL2VA' / component
        choices = ('diffusion_pytorch_model.safetensors.index.json', 'model.safetensors.index.json') if component == 'transformer' else ('model.safetensors.index.json',)
        index = next((folder / name for name in choices if (folder / name).is_file()), folder / choices[0])
        if not index.is_file():
            raise FileNotFoundError(index)
        for shard in set(json.loads(index.read_bytes())['weight_map'].values()):
            relative = Path(shard)
            if relative.is_absolute() or '..' in relative.parts or not (folder / relative).is_file():
                raise ValueError(f'Invalid model shard {shard}')
    catalog = json.loads((ROOT / 'weights/EasySwitch/weights.json').read_bytes())
    for key in ('lora_path', 'adapter_path', 'budget_path'):
        path = paths[key]
        if not path.is_file():
            raise FileNotFoundError(f'Missing EasySwitch weights {path}')
        if digest(path) != catalog[key]['sha256']:
            raise ValueError(f'The selected {key} differs from the bundled EasySwitch weights')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('all', *CASES), default='all', help='Bundled demo identifier, or all ten in order')
    parser.add_argument('--model-root', type=Path, default=ROOT / 'weights/MiniMax-H3', help='MiniMax-H3 download containing FL2VA/')
    parser.add_argument('--lora', type=Path, default=ROOT / 'weights/EasySwitch/easyswitch_lora.safetensors')
    parser.add_argument('--adapter', type=Path, default=ROOT / 'weights/EasySwitch/easyswitch_adapter.safetensors')
    parser.add_argument('--budget', type=Path, default=ROOT / 'weights/EasySwitch/easyswitch_budget.safetensors')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs', help='Each case creates OUTPUT/CASE/video.mp4')
    parser.add_argument('--validate-only', action='store_true', help='Check bundled prompts, image bytes, timing and seeds on CPU')
    args = parser.parse_args()
    selected = CASES if args.case == 'all' else (args.case,)
    manifests = [(code, ROOT / 'demos' / code / 'case.json') for code in selected]
    for code, manifest in manifests:
        case = validate_case(manifest)
        print(f'{code}: {case["duration_seconds"]} seconds, {len(case["windows"])} windows, inputs verified', flush=True)
    if args.validate_only:
        return
    paths = dict(model_root=args.model_root.resolve(), lora_path=args.lora.resolve(), adapter_path=args.adapter.resolve(), budget_path=args.budget.resolve())
    validate_weights(paths)
    for name in ('ffmpeg', 'ffprobe'):
        if not shutil.which(name):
            raise FileNotFoundError(f'Install FFmpeg with libx264 and AAC encoding support, including {name}')
    if sys.version_info < (3, 10) or sys.version_info >= (3, 12):
        raise RuntimeError('Use Python 3.10 or 3.11 for GPU inference')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0)[0] < 9:
        raise RuntimeError('Expose one NVIDIA Hopper GPU with CUDA_VISIBLE_DEVICES, for example CUDA_VISIBLE_DEVICES=0')
    args.output = args.output.resolve()
    for code in selected:
        if (args.output / code).exists():
            raise FileExistsError(f'{args.output / code} exists. Choose a fresh --output directory.')
    os.environ['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT / 'src'), os.environ.get('PYTHONPATH'))))
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    os.environ.setdefault('EASYSWITCH_ATTENTION_BACKEND', 'flash_attn_2')
    for code, manifest in manifests:
        print(f'Generating {code}', flush=True)
        config = json.loads(manifest.read_bytes())
        if config['protocol'] == 'dual_pair':
            from easyswitch.dual import generate
            video = generate(manifest, **paths, output_dir=args.output / code)
        else:
            from easyswitch.sequence import run
            video = run(manifest, paths, args.output / code)
        print(f'Completed {code}: {video}', flush=True)


if __name__ == '__main__':
    main()
