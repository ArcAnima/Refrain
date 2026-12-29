![Refrain by SnapRef](assets/hero.png)

# Refrain: A Variable-Depth Looped DiT with Native Reference Conditioning

*Guide characters and art style with up to eight reference images using SnapRef.*

<p align="center">
  <a href="https://huggingface.co/0ppxnhximxr/Refrain#choose-your-weights"><img src="https://img.shields.io/badge/HF-Model_weights-e9c046?style=flat-square&amp;logo=huggingface&amp;logoColor=ffcc4d" height="23" alt="Model weights · BF16 and FP8"></a>&nbsp;<a href="https://github.com/ArcAnima/Refrain"><img src="https://img.shields.io/badge/GitHub-Nodes-24292f?style=flat-square&amp;logo=github&amp;logoColor=white" height="23" alt="Refrain on GitHub"></a>
  <a href="https://civitai.com/models/3097695/refrain?modelVersionId=3537927"><img src="https://img.shields.io/badge/Civitai-Refrain-1769ff?style=flat-square" height="23" alt="Refrain on Civitai"></a>&nbsp;<a href="https://ko-fi.com/luis3207"><img src="https://img.shields.io/badge/Ko--fi-Support-ff5e5b?style=flat-square&amp;logo=kofi&amp;logoColor=white" height="23" alt="Support SnapRef on Ko-fi"></a>&nbsp;<a href="https://discord.gg/9JfBRpAmPZ"><img src="https://img.shields.io/badge/Discord-5865F2?style=flat-square&amp;logo=discord&amp;logoColor=white" height="23" alt="Join the SnapRef Discord"></a>
</p>

<p align="center">
  <a href="https://ko-fi.com/luis3207"><picture>
    <source media="(max-width: 560px)" srcset="assets/support-compact.svg">
    <img src="assets/support.svg" width="100%" alt="Please support SnapRef! So far, I’ve covered 99.9% of SnapRef’s development costs out of pocket. Your support helps pay for GPU time for the next training run. Support SnapRef on Ko-fi">
  </picture></a>
</p>

<p align="center">
  <img src="ComfyUI/input/refrain_ribbon.webp" width="23%" alt="Reference A. A blonde woman with a turquoise bow and a cream sweater.">
  <img src="ComfyUI/input/refrain_hat.png" width="23%" alt="Reference B. A woman with black hair, a black hat and a green coat.">
  <img src="assets/winter-terrace.png" width="49%" alt="Winter terrace. The two women stand together in falling snow, each holding a warm drink.">
</p>

<details>
<summary>Winter terrace · FP8 · 3 passes</summary>

**Studio** opens with both pictures, the prompt and the seed already set. To recreate the [full image](assets/winter-terrace.png), change **BF16 → FP8**, **Auto → Native FP8** and **2 → 3 passes** on a supported GPU.

- **References** · Character & Style, Two characters on, First on left, Middle blocks, divider 0.50. Both strengths and Fidelity are 1.0.
- **Sampler** · Euler / simple, 28 steps, CFG 4.5, denoise 1.0, seed `586462246297190`.
- **Image** · 1216 × 832, batch 1, Standard memory.

**Prompt**

> masterpiece, best quality, score_7, safe, 2girls, two adult women, close friends, side by side, both faces clearly visible, waist up, holding hot drinks in ceramic mugs on the snowy terrace of an alpine lodge, snowflakes falling, distant mountains, blue winter daylight

**Negative prompt**

> worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration, text, watermark, nsfw, nude

</details>

[Install](#install) · [Studio](#studio) · [Compare](#compare-passes) · [Benchmarks](#benchmarks) · [Memory](#engines-and-memory) · [Model card](https://huggingface.co/0ppxnhximxr/Refrain)

## Install

1. Use **Code → Download ZIP** and extract the repository.
2. Close ComfyUI. Copy the contents of the included [ComfyUI folder](ComfyUI/) into your ComfyUI directory. You should see `custom_nodes/Refrain/__init__.py`.
3. Add the [model files](#model-files), restart ComfyUI and refresh the browser. Open **Refrain → Studio** from the workflow library.

### Model files

Download **one checkpoint**, the text encoder and the VAE. Save them under `ComfyUI/models/` with their original filenames.

| Download | Folder |
|---|---|
| [Refrain BF16](https://huggingface.co/0ppxnhximxr/Refrain/resolve/main/Refrain-BF16.safetensors?download=true) · 5.79 GB | `refrain/` |
| [Refrain FP8](https://huggingface.co/0ppxnhximxr/Refrain/resolve/main/Refrain-FP8.safetensors?download=true) · 3.14 GB | `refrain/` |
| [Qwen3 0.6B text encoder](https://huggingface.co/circlestone-labs/Anima/resolve/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/split_files/text_encoders/qwen_3_06b_base.safetensors) | `text_encoders/` |
| [Qwen Image VAE](https://huggingface.co/circlestone-labs/Anima/resolve/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/split_files/vae/qwen_image_vae.safetensors) | `vae/` |

<details>
<summary>File names and upgrades</summary>

```text
ComfyUI/models/
├── refrain/
│   ├── Refrain-BF16.safetensors
│   └── Refrain-FP8.safetensors
├── text_encoders/
│   └── qwen_3_06b_base.safetensors
└── vae/
    └── qwen_image_vae.safetensors
```

Only one checkpoint is required. If you have the previous single-file release, rename it and verify the [checksum](MODELS.sha256). The weights are unchanged.

Before updating, move the old node folder outside `custom_nodes/`. Save your own workflows under distinct names so the bundled examples cannot overwrite them.

</details>

## Studio

In [Studio](ComfyUI/user/default/workflows/Refrain/Studio.json), select your checkpoint on **Refrain · Model**. Run the bundled scene with **Auto** and **2 passes**. Then keep the seed and both references fixed and move the scene to a train carriage at dusk.

| On Refrain · References | What to put in the prompt |
|---|---|
| Text only | Describe everything. The node keeps your pictures for later. |
| Character & Style | Describe the action and setting. The reference supplies the outfit and style. |
| Character | Describe the scene, new outfit or art style. |
| Style | Describe the subject and composition. |
| Mix | Choose a role per card. Describe what the cards leave open. |

**Strength** controls one picture. Set it to zero to skip that card. **Fidelity** affects all pictures. Lower it from 1 if the pose follows the reference too closely.

<details>
<summary>Image inputs, batches and AVIF</summary>

Load a picture on a card or connect an `IMAGE` cable to `image_a`. Each connection reveals the next socket. A cable overrides its card until disconnected. Each image in a batch counts toward the limit of eight and inherits the slot’s role and strength.

For AVIF, the loader tries Pillow first. If Pillow cannot identify the image, the loader checks the file header and uses PyAV to read the first frame. This also works with AVIF files saved under a PNG or JPEG extension.

</details>

### Two characters and a shared style

Leave **Two characters** off for multiple views of one person. Turn it on for two people, with one picture each. Both routes are in the same checkpoint.

1. Select **Mix**. Set cards **A** and **B** to **Char**. Choose **C&S** on either card to keep more of that picture’s look.
2. Load artwork on **C** and choose **Style**. Both people share it. You can add up to six style pictures in total.
3. Start with **First on left**, **Middle blocks**, divider **0.50** and **2 passes**. Mention both people and their action in the prompt.

![At two passes, the left and right sides read separate character cards during calls 9–32. Both read the shared style from call 15.](assets/snapref-mix.gif)

[Still diagram](assets/snapref-mix.png) · Each filled cell shows when a side can read a card.

**First** means the first active character card. The two people can still swap sides. Try **Free** when they cross or overlap.

<details>
<summary>Reading the diagram and loop monitor</summary>

With the settings above, the left side reads A and the right side reads B during calls 9–32. Outside that interval, both sides can read both people. Both can read style C from call 15 onward. These call numbers apply to two passes.

In **Refrain · Loop Monitor**, switch **Capture** from **Off** to **Every block** or **Repeated blocks**. The preview approximates the first image from the positive branch and can skip frames under load. Leave capture off when measuring speed or memory.

</details>

## Compare passes

[Compare.json](ComfyUI/user/default/workflows/Refrain/Compare.json) shares the seed, prompt, starting latent, references and sampler across three model nodes. Set **all three** to the same checkpoint and engine. Keep the sampler at 28 steps.

| Output A | Output B | Output C |
|:---:|:---:|:---:|
| 1 pass | 2 passes | 3 passes |
| 28 calls | 40 calls | 52 calls |

Each call runs a full transformer block. **Main** repeats individual blocks throughout the model. With **Two characters** on, **Duo** repeats the middle twelve as a group. [See the two routes](https://huggingface.co/0ppxnhximxr/Refrain#how-the-passes-work).

## Benchmarks

**Try one pass for quick iterations.** It had the lowest median time across 264 cases on a GH200. With free placement, both characters matched in 74 of 80 scenes. Studio opens at two passes.

| BF16 setup | Time ↓ | Peak VRAM ↓ | Both IDs ↑ | Outfit F1 ↑ | Style ↑ |
|---|---:|---:|---:|---:|---:|
| Anima Base v1.0 + v3 | 4.30 s | **12.86 GiB** | 62/80 | 0.698 | 0.412 |
| Anima-2.9B + v3 | 5.84 s | 17.33 GiB | 64/80 | 0.703 | 0.388 |
| Refrain · 1 pass | **4.00 s** | 16.66 GiB | **74/80** | **0.754** | **0.485** |
| Refrain · 2 passes | 5.60 s | 20.33 GiB | 71/80 | 0.729 | 0.478 |
| Refrain · 3 passes | 7.17 s | 24.00 GiB | 70/80 | 0.739 | 0.482 |

Anima Base with SnapRef v3 used the least memory and had the highest scene-cue score (95.6% vs. 93.7% for one pass). **Both IDs** counts scenes where CCIP identified both requested characters among 20 candidates, in either order. Outfit F1 measures clothing tag overlap in 40 cases. Style measures CSD cosine similarity in 32 cases. [Scoring method and limitations](https://huggingface.co/0ppxnhximxr/Refrain#evaluation).

**For two people side by side**, turn on [Two characters](#two-characters-and-a-shared-style), choose **First on left** or **First on right**, and use **Middle blocks** with the divider at **0.50**. At two passes, both identities and their requested sides matched in **78/80** scenes. Adding a shared style image gave **17/20** in a separate set.

<details>
<summary>GH200 setup and repeated runs</summary>

The table shows median workflow time per image and peak PyTorch allocation across a mix of references and resolutions. Peaks include cached data and can exceed what a single scene needs. We used one GH200, PyTorch 2.11.0, CUDA 13.0, batch 1, about 1 MP, Euler / simple, 28 steps and CFG 4.5. Refrain used BF16, Auto and Standard memory. We excluded warm-up and included decoding and PNG saving.

**Changing only the seed** lets ComfyUI reuse the prompt and reference inputs. These are medians of three new seeds after one setup image per scene. Each column represents one fixed scene.

| BF16 setup | Text only | One character | Two characters |
|---|---:|---:|---:|
| Anima Base v1.0 + v3 | 2.67 s | 3.72 s | 4.01 s |
| Anima-2.9B + v3 | 3.73 s | 5.01 s | 5.35 s |
| Refrain · 1 pass | 2.71 s | 3.27 s | 3.61 s |
| Refrain · 2 passes | 3.90 s | 4.81 s | 5.09 s |
| Refrain · 3 passes | 5.09 s | 6.36 s | 6.58 s |

</details>

## Engines and memory

Start with **Auto**. It runs BF16 directly. With an FP8 file, it tries native execution and falls back to BF16 if the kernel check fails.

After a run, read the **Loaded** line on Refrain · Model. `W8A8` means selected projections ran in native FP8. `FP8 decoded` means the node unpacked the file for BF16 computation.

**Balanced** keeps a smaller reference cache on the GPU. **Minimum VRAM** streams reference features from host RAM. Both require **Native FP8** without Speed. Other engines use **Standard**.

<details>
<summary>Engine compatibility and Speed</summary>

- **Eager** runs in BF16 and decodes FP8 files.
- **Native FP8** requires NVIDIA Hopper (SM90), Triton and compatible PyTorch kernels. Selecting it explicitly reports an error if the check fails. With a BF16 file, the node quantizes weights at load time.
- **Speed** merges low-rank updates. With an FP8 file, it tries the merged native path and falls back to Eager if unsupported.
- **Native FP8 + Speed** requires the native kernels and more than 50 GiB of device memory in this build.

</details>

<details>
<summary>GH200 measurements · VRAM and time</summary>

| Images | Standard | Balanced | Minimum VRAM |
|---:|---:|---:|---:|
| 0 | 7.61 | 5.83 | 5.13 |
| 1 | 8.76 | 6.49 | 5.15 |
| 2 | 9.79 | 6.66 | 5.20 |
| 8 | 10.91 | 6.80 | 5.20 |

Sampled process peaks in **GiB**, including decoding. Each combination started in a fresh ComfyUI process. We used Native FP8, 1216 × 832, batch 1, two passes, Euler / simple, 28 steps and CFG 4.5. Each reference was about 0.44 megapixels. The rows cover text only, one character, two characters, then two characters with six styles.

With eight pictures, the median of two warm runs was **4.39 s** on Standard, **4.41 s** on Balanced and **4.97 s** on Minimum VRAM. Offloading increases host RAM use. Larger inputs, existing caches and different GPUs can change these figures.

</details>

## Troubleshooting

- **Missing workflows or pictures** · Drag Studio or Compare onto the canvas and save it to your profile. Copy the [sample pictures](ComfyUI/input/) into `ComfyUI/input/` and refresh.
- **AVIF fails to open** · If Pillow lacks AVIF support, check that PyAV (`av`) is installed in ComfyUI’s Python environment.
- **Hash mismatch** · Match the filename to the selected checkpoint and verify the [checksums](MODELS.sha256).
- **Compare runs out of memory** · Compare can keep multiple models loaded. Run Studio once per pass count with a fixed seed.

Tested on NVIDIA GH200 with [ComfyUI 81ede54](https://github.com/Comfy-Org/ComfyUI/commit/81ede5430d11d1b4020e8bf0d84fbf990896696e), Python 3.12 and PyTorch 2.11.0+cu130.

## License and attribution

Refrain is an independent modification of [Anima](https://huggingface.co/circlestone-labs/Anima) through [Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B). CircleStone Labs LLC grants rights to the model and its derivatives directly under the [CircleStone Labs Non-Commercial License v1.2](LICENSE.md). Section 2(e) covers generated outputs. See the [attribution and modification notice](NOTICE.txt).

[Built on NVIDIA Cosmos](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
