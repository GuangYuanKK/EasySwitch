# EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars

**Guangyuan Li**, Shuolin Xu, Xiaoda Yang, Lei Zhao, Wei Xing, Xiaobin Hu, Shuicheng Yan

[<img src="assets/icons/easyswitch.svg" alt="" width="20" height="20" align="absmiddle"> Project page](https://guangyuankk.github.io/easyswitch/) · [<img src="assets/icons/arxiv.png" alt="" width="20" height="20" align="absmiddle"> Paper on arXiv](https://arxiv.org/abs/2612.05000) · [<img src="assets/icons/hugging-face.svg" alt="" width="20" height="20" align="absmiddle"> EasySwitch-Bench on Hugging Face](https://huggingface.co/datasets/LuckyLiGY/EasySwitch-Bench)

A streaming presenter picks up a product, puts it down and introduces another. When the first product returns, it should still look the same, and the presenter's face and surroundings should remain consistent throughout the shot. EasySwitch stores each reference's semantic and appearance features under a persistent ID. A content-adaptive reference modulator selects how much of the requested reference to use as each new video chunk is generated.

![EasySwitch architecture showing how reference features are stored by ID and recalled during streaming generation](https://guangyuankk.github.io/easyswitch/assets/figures/overview.png)

**New!! We will release the code in the next few days.**

## EasySwitch-Bench

Each 60-second case follows one presenter through four products in order (A → B → C → D). For each product, the presenter has five seconds to introduce it, five to show it and five to put it away. Each case includes a presenter reference, four ordered product references, English visual instructions and Mandarin narration text.

| Presenter references | Product references | Four-product groups | Cases | Five-second windows |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 1,000 | 250 | 500 | 6,000 |

The paper also evaluates revisiting over 120 seconds by presenting A → B → C → D a second time. The dataset card includes the file layout, a Python example for reading a case and the evaluation protocol. [Explore EasySwitch-Bench](https://huggingface.co/datasets/LuckyLiGY/EasySwitch-Bench)

## Video comparisons

Press play to watch either method here. Select a case title to play both videos in sync and see the input references.

| Case and reference sequence | EasySwitch | Baseline |
| :--- | :---: | :---: |
| **[Everyday objects, two at a time](https://guangyuankk.github.io/easyswitch/#result-featured-01)**<br>AnchorCrafter-test · 30 s<br>Digital clock and glass jar → game controller and mini french press | <video src="https://github.com/user-attachments/assets/766839a1-0859-4ab5-91ba-cd654c562339" controls></video> | **TaoMate-R1**<br><video src="https://github.com/user-attachments/assets/0ebb68a3-5408-4977-b622-1fe720deb2b9" controls></video> |
| **[From charging gear to camera gear](https://guangyuankk.github.io/easyswitch/#result-featured-02)**<br>AnchorCrafter-test · 30 s<br>Wireless charger and folding phone stand → instant camera and bamboo phone stand | <video src="https://github.com/user-attachments/assets/0c47a7bf-33bb-4748-b326-f66f36ec78c0" controls></video> | **TaoMate-R1**<br><video src="https://github.com/user-attachments/assets/696a0ae8-44dc-4e6f-9d28-e2eef27976f9" controls></video> |
| **[Kitchen tools to pocket essentials](https://guangyuankk.github.io/easyswitch/#result-featured-03)**<br>AnchorCrafter-test · 30 s<br>Peeler and french press → mini flashlight and mini zip pouch | <video src="https://github.com/user-attachments/assets/52945a64-6ef0-4448-b307-8feaafddcd9f" controls></video> | **TaoMate-R1**<br><video src="https://github.com/user-attachments/assets/ee1b9ff5-a04a-4c14-8183-a57c47fa2337" controls></video> |
| **[Game controller to digital clock](https://guangyuankk.github.io/easyswitch/#result-featured-04)**<br>AnchorCrafter-test · 30 s<br>Game controller and soap dispenser → digital clock and oversized mug | <video src="https://github.com/user-attachments/assets/b675544d-18f2-4169-be13-b102ccaee190" controls></video> | **TaoMate-R1**<br><video src="https://github.com/user-attachments/assets/63a53897-e734-4d65-9fb0-6ac76f5edd2d" controls></video> |
| **[Glass, bamboo, and everyday tools](https://guangyuankk.github.io/easyswitch/#result-featured-05)**<br>AnchorCrafter-test · 30 s<br>Glass jar and bamboo phone stand → soap dispenser and digital clock | <video src="https://github.com/user-attachments/assets/20da2d73-0324-4a5b-b4c9-e9f8de606090" controls></video> | **TaoMate-R1**<br><video src="https://github.com/user-attachments/assets/329bb19c-a153-4ea6-8f80-2ae3a570fec8" controls></video> |
| **[From speaker to flashlight](https://guangyuankk.github.io/easyswitch/#result-featured-06)**<br>AnchorCrafter-test · 30 s<br>Portable speaker and french press → mini flashlight and glass jar | <video src="https://github.com/user-attachments/assets/9ae4fae5-fa29-42d9-8860-0fc6f1ba0af0" controls></video> | **TaoMate-R1**<br><video src="https://github.com/user-attachments/assets/0d694d15-59d6-40b3-b0d9-75f65db80096" controls></video> |
| **[Four objects over one minute](https://guangyuankk.github.io/easyswitch/#result-featured-07)**<br>EasySwitch-bench · 60 s<br>Stainless-steel kettle → game controller → portable speaker → striped glass jug | <video src="https://github.com/user-attachments/assets/1c1a4c01-f0b4-455c-b5e4-ee68a768cd49" controls></video> | **TaoMate**<br><video src="https://github.com/user-attachments/assets/a134310b-1e1d-4a9d-9cac-55fbeebd49ab" controls></video> |
| **[Bottle switching and return](https://guangyuankk.github.io/easyswitch/#result-featured-08)**<br>HOIVG-Bench · 45 s<br>A → B → A | <video src="https://github.com/user-attachments/assets/58b24963-b42c-48af-b395-32e998d80a26" controls></video> | **TaoMate**<br><video src="https://github.com/user-attachments/assets/60fc5c87-a426-4315-b3dd-7af626f2c5ba" controls></video> |
| **[Perfume bottle switching](https://guangyuankk.github.io/easyswitch/#result-featured-09)**<br>HOIVG-Bench · 45 s<br>A → B → A | <video src="https://github.com/user-attachments/assets/ab7d419b-0600-4899-bace-08d8bd9d5fc4" controls></video> | **TaoMate**<br><video src="https://github.com/user-attachments/assets/dad70701-20fb-4d34-908e-c3a4b76196a3" controls></video> |
| **[Serum bottle switching](https://guangyuankk.github.io/easyswitch/#result-featured-10)**<br>HOIVG-Bench · 45 s<br>A → B → A | <video src="https://github.com/user-attachments/assets/52ba7e80-f987-4833-8e5d-02e46ee277c3" controls></video> | **TaoMate**<br><video src="https://github.com/user-attachments/assets/8b90f1de-a280-41b7-8bd8-e91b1567cf64" controls></video> |

## Citation

```bibtex
@article{li2026easyswitch,
  title={EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars},
  author={Li, Guangyuan and Xu, Shuolin and Yang, Xiaoda and Zhao, Lei and Xing, Wei and Hu, Xiaobin and Yan, Shuicheng},
  journal={arXiv preprint arXiv:2612.05000},
  year={2026}
}
```
