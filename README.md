# EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars

**Guangyuan Li**<sup>1,3</sup>, Shuolin Xu<sup>2,3</sup>, Xiaoda Yang<sup>1</sup>, Lei Zhao<sup>1,&#42;</sup>, Wei Xing<sup>1</sup>, Xiaobin Hu<sup>3,&#42;</sup>, Shuicheng Yan<sup>3</sup>

<sup>1</sup> Zhejiang University &nbsp; <sup>2</sup> Bournemouth University &nbsp; <sup>3</sup> National University of Singapore

<sup>&#42;</sup> Corresponding authors.

<p class="whitespace-nowrap" style="white-space:nowrap;overflow-x:auto"><img src="https://huggingface.co/LuckyLiGY/EasySwitch/resolve/main/assets/icons/arxiv.png" alt="" width="20" height="20" class="inline-block align-middle m-0" style="display:inline-block;vertical-align:middle;margin:0">&nbsp;<a href="https://arxiv.org/abs/2612.05000">Paper</a>&nbsp;·&nbsp;<img src="https://huggingface.co/LuckyLiGY/EasySwitch/resolve/main/assets/icons/easyswitch.svg" alt="" width="20" height="20" class="inline-block align-middle m-0" style="display:inline-block;vertical-align:middle;margin:0">&nbsp;<a href="https://guangyuankk.github.io/easyswitch/">Project&nbsp;Page</a>&nbsp;·&nbsp;<img src="https://huggingface.co/LuckyLiGY/EasySwitch/resolve/main/assets/icons/github.svg" alt="" width="20" height="20" class="inline-block align-middle m-0" style="display:inline-block;vertical-align:middle;margin:0">&nbsp;<a href="https://github.com/GuangYuanKK/EasySwitch">Code</a>&nbsp;·&nbsp;<img src="https://huggingface.co/LuckyLiGY/EasySwitch/resolve/main/assets/icons/hugging-face.svg" alt="" width="20" height="20" class="inline-block align-middle m-0" style="display:inline-block;vertical-align:middle;margin:0">&nbsp;<a href="https://huggingface.co/LuckyLiGY/EasySwitch">Weights</a>&nbsp;·&nbsp;<img src="https://huggingface.co/LuckyLiGY/EasySwitch/resolve/main/assets/icons/hugging-face.svg" alt="" width="20" height="20" class="inline-block align-middle m-0" style="display:inline-block;vertical-align:middle;margin:0">&nbsp;<a href="https://huggingface.co/datasets/LuckyLiGY/EasySwitch-Bench">Bench</a>&nbsp;·&nbsp;<img src="https://huggingface.co/LuckyLiGY/EasySwitch/resolve/main/assets/icons/hugging-face.svg" alt="" width="20" height="20" class="inline-block align-middle m-0" style="display:inline-block;vertical-align:middle;margin:0">&nbsp;<a href="https://huggingface.co/spaces/LuckyLiGY/EasySwitch">Space</a></p>

![EasySwitch teaser showing reference switching and revisiting over 120 seconds](assets/teaser.png)

Reference switching and revisiting over a 120-second A → B → C → D → A → B → C → D sequence, with 15-second stages. Red and green dashed boxes mark lost and preserved reference consistency, respectively.

## Abstract

Although existing streaming avatar methods support continuous audio-visual generation, they still face challenges in applications such as e-commerce advertising. These applications require avatars to switch between reference subjects and faithfully reproduce them when revisited, while maintaining avatar and background consistency. However, reference subject information may be lost as temporal context evolves, and its use during generation may unintentionally alter the avatar or background, leading to long-horizon inconsistency. To address these challenges, we propose EasySwitch, which decouples persistent reference storage from content-dependent reference use. Specifically, we design a persistent reference memory that retains semantic and appearance features by reference ID across video chunks. Meanwhile, we introduce a content-adaptive reference modulator that selectively fuses these features according to the content being generated. We construct EasySwitch-bench to evaluate reference switching and revisiting. Experiments on this benchmark and two public datasets show improved reference fidelity, avatar similarity, and visual quality over the evaluated baselines. Our code will be made publicly available.

## Overview

A streaming presenter picks up a product, puts it down and introduces another. When the first product returns, it should still look the same, and the presenter's face and surroundings should remain consistent throughout the shot. EasySwitch stores each reference's semantic and appearance features under a persistent ID. A content-adaptive reference modulator selects how much of the requested reference to use as each new video chunk is generated.

![EasySwitch architecture showing how reference features are stored by ID and recalled during streaming generation](https://guangyuankk.github.io/easyswitch/assets/figures/overview.png)

## Installation

Use Linux, Python 3.10 or 3.11, CUDA 12.8, and one NVIDIA Hopper GPU. The inference configuration has been checked on an H800 with 80 GB GPU memory and 64 GiB host memory. The complete base-model download is approximately 144 GB. Allow additional disk space for download caches, intermediate tensors, and outputs.

Clone the repository and run the following commands from its root, which contains `inference.py`, `requirements.txt`, `src/`, and `demos/`.

```bash
git clone https://github.com/GuangYuanKK/EasySwitch.git
cd EasySwitch

conda create -n easyswitch python=3.11 -y
conda activate easyswitch

pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# FlashAttention compilation requires the CUDA toolkit, nvcc, and a C++ compiler.
pip install wheel packaging psutil ninja
MAX_JOBS=4 pip install flash-attn==2.8.3 --no-build-isolation

pip install -e .
conda install -c conda-forge "ffmpeg>=5.1" libsndfile -y
```

Both `ffmpeg` and `ffprobe` must be available on `PATH`. FFmpeg must support H.264/libx264 and AAC. The inference entry point defaults to FlashAttention 2, matching the bundled demo configurations.

```bash
python -c "import torch, flash_attn; print(torch.cuda.get_device_name())"
```

## Download Weights

The following download commands populate the `weights/EasySwitch/` and `weights/MiniMax-H3/` directories included in the repository.

### MiniMax H3 base model

Download the **`FL2VA/` partition of `MiniMaxAI/MiniMax-H3`**. It supplies the generation backbone, Qwen image/text encoder, video VAE, audio VAE, processor, and tokenizer. Preserve the downloaded directory structure. The command pins the base-model revision used to check the component configurations and weight indexes. [Base model](https://huggingface.co/MiniMaxAI/MiniMax-H3)

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "model_index.json" "FL2VA/*" "LICENSE" \
  --local-dir weights/MiniMax-H3
```

If the Hub requests authentication, run `hf auth login` with an account that has access. To reuse an existing download, pass `--model-root /path/to/MiniMax-H3`, pointing to the directory that contains `FL2VA/`.

### EasySwitch inference weights

Download all three EasySwitch weight files and their checksum manifest into `weights/EasySwitch/`. [EasySwitch weights](https://huggingface.co/LuckyLiGY/EasySwitch/tree/main)

```bash
hf download LuckyLiGY/EasySwitch \
  --include "easyswitch_*.safetensors" "weights.json" \
  --local-dir weights/EasySwitch
```

After downloading the weights, the inference script uses the following layout by default.

```text
EasySwitch/
├── inference.py
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── easyswitch/
│   └── easyswitch_core/
├── demos/
│   ├── A-S007/
│   │   ├── case.json
│   │   ├── person.jpg
│   │   ├── A.jpg
│   │   ├── B.jpg
│   │   ├── C.jpg
│   │   └── D.jpg
│   └── ...
└── weights/
    ├── EasySwitch/
    │   ├── easyswitch_lora.safetensors
    │   ├── easyswitch_adapter.safetensors
    │   ├── easyswitch_budget.safetensors
    │   └── weights.json
    └── MiniMax-H3/
        ├── model_index.json
        └── FL2VA/
            ├── model_index.json
            ├── transformer/
            ├── text_encoder/
            ├── tokenizer/
            ├── processor/
            ├── video_vae/
            └── audio_vae/
```

## Run Inference

The source directory includes ten demo configurations with input images, exact prompts, and fixed seeds. Image paths are resolved relative to each case's `case.json`. Outputs use a 480 × 864 canvas at 24 fps, with 32 kHz stereo audio.

### Validate demo inputs

This command checks the images, prompts, seeds, and window timing on CPU.

```bash
python inference.py --case all --validate-only
```

### Run the local Gradio app (optional)

After installing the inference dependencies and downloading the weights, run the following commands from the repository root.

```bash
python -m pip install "gradio==6.17.3" "huggingface-hub>=0.34,<1"
CUDA_VISIBLE_DEVICES=0 python gradio_app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860), choose a **Case**, review the reference images, and click **Generate full video**. The app calls `inference.py` for the complete 30, 45, or 60 seconds using the prompts and fixed seeds in the selected `case.json`. It runs one job at a time on your GPU.

Each run saves `outputs/gradio/<run>/<case>/video.mp4` and `outputs/gradio/<run>/inference.log`. Use `--port` to change the local port or `--output` to change the parent directory. The app also accepts the same weight paths as the command line.

### Run a single demo

```bash
# A 30-second switch between two product pairs.
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --case A-S007 --output outputs/demo_run

# A 45-second A → B → A product-revisit sequence.
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --case H018 --output outputs/recall_run

# A 60-second sequence featuring four products.
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --case E014 --output outputs/four_products
```

### Run all ten demos

The cases run sequentially on the selected GPU.

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --case all --output outputs/all_demos
```

Each result is saved to `OUTPUT/CASE/video.mp4`, for example `outputs/all_demos/A-S007/video.mp4`. Choose a fresh `--output` directory for each experiment. Each run encodes its inputs again and continues from its own generated frame and audio boundary.

| Case | Duration | Reference sequence |
|---|---|---|
| `A-S007` | 30 s | Digital clock + glass jar → game controller + French press |
| `A-S013` | 30 s | Wireless charger + folding phone stand → instant camera + bamboo phone stand |
| `A-S014` | 30 s | Peeler + French press → mini flashlight + mini zip pouch |
| `A-S016` | 30 s | Game controller + soap dispenser → digital clock + oversized mug |
| `A-S028` | 30 s | Glass jar + bamboo phone stand → soap dispenser + digital clock |
| `A-S029` | 30 s | Portable speaker + French press → mini flashlight + glass jar |
| `E014` | 60 s | Stainless-steel kettle → game controller → portable speaker → striped glass jug |
| `H001` | 45 s | Pale-green dropper bottle → amber dropper bottle → original pale-green bottle |
| `H009` | 45 s | Dark-green square bottle → clear silver-cap bottle → original dark-green bottle |
| `H018` | 45 s | Green pump bottle → black serum bottle → original green pump bottle |

### Use custom weight locations

`--model-root` accepts the base-model directory. The three EasySwitch weight arguments accept individual files.

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --case E014 \
  --model-root /data/models/MiniMax-H3 \
  --lora /data/models/EasySwitch/easyswitch_lora.safetensors \
  --adapter /data/models/EasySwitch/easyswitch_adapter.safetensors \
  --budget /data/models/EasySwitch/easyswitch_budget.safetensors \
  --output outputs/custom_weights
```

## EasySwitch-Bench

Each 60-second case follows one presenter through four products in order (A → B → C → D). For each product, the presenter has five seconds to introduce it, five to show it and five to put it away. Each case includes a presenter reference, four ordered product references, English visual instructions and Mandarin narration text.

| Presenter references | Product references | Four-product groups | Cases | Five-second windows |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 1,000 | 250 | 500 | 6,000 |

The paper also evaluates revisiting over 120 seconds by presenting A → B → C → D a second time. The dataset card includes the file layout, a Python example for reading a case and the evaluation protocol. [Explore EasySwitch-Bench](https://huggingface.co/datasets/LuckyLiGY/EasySwitch-Bench)

## Video comparisons

Press play to watch either method here. Select a case title to play both videos in sync and see the input references.

| Case and reference sequence | EasySwitch | TaoMate-R1 |
| :--- | :---: | :---: |
| **[Everyday objects, two at a time](https://guangyuankk.github.io/easyswitch/#result-featured-01)**<br>AnchorCrafter-test · 30 s<br>Digital clock and glass jar → game controller and mini french press | <video src="https://github.com/user-attachments/assets/766839a1-0859-4ab5-91ba-cd654c562339" controls></video> | <video src="https://github.com/user-attachments/assets/0ebb68a3-5408-4977-b622-1fe720deb2b9" controls></video> |
| **[From charging gear to camera gear](https://guangyuankk.github.io/easyswitch/#result-featured-02)**<br>AnchorCrafter-test · 30 s<br>Wireless charger and folding phone stand → instant camera and bamboo phone stand | <video src="https://github.com/user-attachments/assets/0c47a7bf-33bb-4748-b326-f66f36ec78c0" controls></video> | <video src="https://github.com/user-attachments/assets/696a0ae8-44dc-4e6f-9d28-e2eef27976f9" controls></video> |
| **[Kitchen tools to pocket essentials](https://guangyuankk.github.io/easyswitch/#result-featured-03)**<br>AnchorCrafter-test · 30 s<br>Peeler and french press → mini flashlight and mini zip pouch | <video src="https://github.com/user-attachments/assets/52945a64-6ef0-4448-b307-8feaafddcd9f" controls></video> | <video src="https://github.com/user-attachments/assets/ee1b9ff5-a04a-4c14-8183-a57c47fa2337" controls></video> |
| **[Game controller to digital clock](https://guangyuankk.github.io/easyswitch/#result-featured-04)**<br>AnchorCrafter-test · 30 s<br>Game controller and soap dispenser → digital clock and oversized mug | <video src="https://github.com/user-attachments/assets/b675544d-18f2-4169-be13-b102ccaee190" controls></video> | <video src="https://github.com/user-attachments/assets/63a53897-e734-4d65-9fb0-6ac76f5edd2d" controls></video> |
| **[Glass, bamboo, and everyday tools](https://guangyuankk.github.io/easyswitch/#result-featured-05)**<br>AnchorCrafter-test · 30 s<br>Glass jar and bamboo phone stand → soap dispenser and digital clock | <video src="https://github.com/user-attachments/assets/20da2d73-0324-4a5b-b4c9-e9f8de606090" controls></video> | <video src="https://github.com/user-attachments/assets/329bb19c-a153-4ea6-8f80-2ae3a570fec8" controls></video> |
| **[From speaker to flashlight](https://guangyuankk.github.io/easyswitch/#result-featured-06)**<br>AnchorCrafter-test · 30 s<br>Portable speaker and french press → mini flashlight and glass jar | <video src="https://github.com/user-attachments/assets/9ae4fae5-fa29-42d9-8860-0fc6f1ba0af0" controls></video> | <video src="https://github.com/user-attachments/assets/0d694d15-59d6-40b3-b0d9-75f65db80096" controls></video> |
| **[Four objects over one minute](https://guangyuankk.github.io/easyswitch/#result-featured-07)**<br>EasySwitch-bench · 60 s<br>Stainless-steel kettle → game controller → portable speaker → striped glass jug | <video src="https://github.com/user-attachments/assets/1c1a4c01-f0b4-455c-b5e4-ee68a768cd49" controls></video> | <video src="https://github.com/user-attachments/assets/a134310b-1e1d-4a9d-9cac-55fbeebd49ab" controls></video> |
| **[Bottle switching and return](https://guangyuankk.github.io/easyswitch/#result-featured-08)**<br>HOIVG-Bench · 45 s<br>A → B → A | <video src="https://github.com/user-attachments/assets/58b24963-b42c-48af-b395-32e998d80a26" controls></video> | <video src="https://github.com/user-attachments/assets/60fc5c87-a426-4315-b3dd-7af626f2c5ba" controls></video> |
| **[Perfume bottle switching](https://guangyuankk.github.io/easyswitch/#result-featured-09)**<br>HOIVG-Bench · 45 s<br>A → B → A | <video src="https://github.com/user-attachments/assets/ab7d419b-0600-4899-bace-08d8bd9d5fc4" controls></video> | <video src="https://github.com/user-attachments/assets/dad70701-20fb-4d34-908e-c3a4b76196a3" controls></video> |
| **[Serum bottle switching](https://guangyuankk.github.io/easyswitch/#result-featured-10)**<br>HOIVG-Bench · 45 s<br>A → B → A | <video src="https://github.com/user-attachments/assets/52ba7e80-f987-4833-8e5d-02e46ee277c3" controls></video> | <video src="https://github.com/user-attachments/assets/8b90f1de-a280-41b7-8bd8-e91b1567cf64" controls></video> |

## License

The base model and derived inference components are subject to the MiniMax H3 Community License supplied with the weights. Apache-licensed components retain their respective license terms. Dataset assets retain their original ownership and applicable terms. [License](https://huggingface.co/LuckyLiGY/EasySwitch/blob/main/LICENSE)

## Citation

```bibtex
@article{li2026easyswitch,
  title={EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars},
  author={Li, Guangyuan and Xu, Shuolin and Yang, Xiaoda and Zhao, Lei and Xing, Wei and Hu, Xiaobin and Yan, Shuicheng},
  journal={arXiv preprint arXiv:2612.05000},
  year={2026}
}
```
