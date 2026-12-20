# Sammie-Roto 2 — panda fork (2.3.3+panda.4.0)

A personal fork of [Sammie-Roto 2](https://github.com/Zarxrax/Sammie-Roto-2) by Zarxrax, based on version **2.3.3**. It adds segmentation and matting models to the original app. Everything else works as upstream: see the original README below.

> **Models are downloaded the first time you use them.** Sammie checks for each file and downloads only what is missing, after asking. A copy that already has every file in place (such as an offline or air-gapped install) never touches the network; the code is the same. SAM3 and LTX Alpha are gated on Hugging Face: request access on their pages and log in on the computer once (`hf auth login`, or set `HF_TOKEN`). MEMatte is only on Google Drive, so it has to be placed by hand. The [Models](#models) section lists every file and where it goes.

> **Portable packages** for Linux, Windows and macOS (app + Python, nothing to install; models download on first use) are on Hugging Face: [lomasta/Sammie-Roto-Panda](https://huggingface.co/lomasta/Sammie-Roto-Panda).

Tested on Rocky Linux with NVIDIA GPUs (RTX 4060 8 GB and RTX 5000 32 GB, CUDA 13.0, PyTorch 2.10), on Windows with an NVIDIA GPU, and on Apple Silicon Macs.

## What's new

**2.3.3+panda.4.0**
- **Colour management for EXR and DPX** (OpenColorIO, built into OpenImageIO). Opening EXR/DPX footage asks for its colourspace and a working display/view, and the viewer gets an OCIO display/view selector. EXR export can write the original pixels and a premultiplied foreground in any output colourspace. A new 10-bit DPX sequence export writes a matte, or colour with the matte as alpha. Sequences keep the footage's frame numbers. See [Colour management](#colour-management-exr-and-dpx-panda4).
- **New matting models:** BiRefNet and BiRefNet HR, RVM (MobileNetV3 and ResNet50), MODNet, and RMBG-1.4. They are steered by the SAM masks like LTX Alpha, and are fast (0.06-1 s per frame on an 8 GB GPU).
- **Models grouped by licence** in the Matting tab: *Commercial use* and *Research / non-commercial*, with each licence in the tooltip and a table in the README. Check LTX's licence for your use.
- **LTX-2 updated to v1.6.3**, about 15% faster. A **Full** (non-distilled) quality option uses the 39 GiB dev model; it is several times slower and, in our tests, its mattes are nearly identical to Distilled.
- **Model folders without symlinks:** `model_paths.yaml` lists folders laid out like `checkpoints/`, searched in order, with downloads going to the one marked `is_default`. One model store can be shared by several machines, air-gapped ones included. See `model_paths.yaml.example`.
- Downloads can be verified by SHA-256 as well as MD5. Updating the LTX-2 code keeps the old copy as `<folder>.previous`.

**2.3.3+panda.3.0**
- **CorridorKey matting.** Corridor Digital's [CorridorKey 2.0](https://github.com/nikopueringer/CorridorKey2.0), made for green and blue screen. The tracked SAM masks are its per-frame hint, so SAM picks the subject and CorridorKey keys it. Besides the matte it predicts the clean foreground colour: the new **CorridorKey-FG**, **CorridorKey-Despill** and **CorridorKey-Despill-Alpha** views and export types appear after a CorridorKey run. Options: hint trust, window size (Auto / 8 / 24 / 48 / 80), carry matte between windows, and despill strength (applied when viewing or exporting).
- **Matte one object at a time.** A dropdown next to "Combine All Objects" picks the object to matte; the other objects' mattes are kept, so objects can be processed and exported one by one.
- LTX Alpha: 25-frame batches for short shots (batches must be 8n+1 frames) and 0 crossfade overlap.
- **One code base for online and offline installs.** SAM3, LTX Alpha (NVIDIA) and CorridorKey now download their missing files on first use, like the upstream models, including the LTX-2 and CorridorKey code at the tested commits. Every file is checked on its own and verified by MD5, and files already in place are never downloaded again. Gated repositories use your Hugging Face login and explain what to do when access is missing.

**2.3.3+panda.2.1**
- Windows and macOS: `install_dependencies.bat` works from a git clone (venv) and `run_sammie.bat` was added; detectron2 is optional, so Sammie starts without it; LTX Alpha uses bf16 on non-NVIDIA GPUs and disables float16 autocast, which can overflow this model.
- Apple Silicon: LTX Alpha uses a bf16 copy of the fused transformer, made from the fp8 file with `tools/build_ltx_bf16_fused.py` (exact; the mattes are bit-identical to fp8).
- ViTMatte and MEMatte need only detectron2's Python code, not its C++ extension, so they also work where detectron2 can't be compiled.
- Launchers call `python3.12` directly, so portable copies that lost their symlinks (for example on exFAT drives) still start.
- Fixed: reopening a SAM3 session with several objects on one frame failed with `maskmem_features in conditioning outputs cannot be empty`, and tracking failed after it.

**2.3.3+panda.2**
- **LTX Alpha matting.** A new matting model built on Lightricks' [LTX-2.5 IC-LoRA Alpha-Gen](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen). Sammie grows and feathers the SAM mask, premultiplies the frame onto black, and the model mattes what remains. The Matting tab has resolution (576 / 736 / 1088 / Full), batch size (49 / 97 / 121 / 145 frames) and crossfade overlap (2 / 4 / 8 / 16 frames) options, like VideoMaMa.
- Runs fully offline: the empty text prompt is pre-encoded once, so the 24 GiB Gemma text encoder is never loaded at runtime.
- Optional fp8 build of the transformer with the LoRA fused in (21.9 GiB instead of 39.1 + 1.2 GiB; a two-batch test ran 2.7× faster).
- Fixed: a fresh install crashed on startup with `Unrecognized SAM2 model name: 'Base'`.

**2.3.3+panda.1**
- **SAM3** segmentation model.
- **ViTMatte** (S and B, DIS) and **MEMatte** (ViT-S, ViT-B, and the real-world model) image matting models.

## Platform support

| | Linux + NVIDIA | Windows + NVIDIA | macOS (Apple Silicon) |
|---|---|---|---|
| Upstream features, SAM3 | tested | tested | tested |
| ViTMatte, MEMatte | tested | tested; needs detectron2 (see below) | needs detectron2 (see below) |
| LTX Alpha | tested (8 GB and 32 GB GPUs) | tested | tested; bf16 only (no fp8); needs 64 GB+ unified memory |
| CorridorKey | tested (8 GB GPU) | not tested | not supported (needs CUDA) |
| BiRefNet, RVM, MODNet, RMBG-1.4 | tested (8 GB GPU) | tested (CPU) | not tested |
| LTX Alpha Full quality | tested (8 GB GPU) | not tested | not tested |
| Colour management (EXR/DPX) | tested | tested (colour library) | not tested |

Without detectron2 Sammie still starts; only ViTMatte and MEMatte are unavailable. ViTMatte and MEMatte use only detectron2's Python code, not its compiled C++ extension, so if the build fails (Windows needs Visual Studio, macOS the Xcode command line tools), copying the `detectron2` folder of the [pinned commit](https://github.com/facebookresearch/detectron2/tree/02b5c4e295e990042a714712c21dc79b731e8833) into `site-packages` and running `pip install fvcore iopath pycocotools` is enough.

## Installation

### Linux and macOS

```bash
git clone https://github.com/lukaszomasta/Sammie-Roto-Panda.git
cd Sammie-Roto-Panda
bash install_dependencies.sh
./run_sammie.command
```

The installer creates `venv/`, installs PyTorch (choose CUDA 13.0 for RTX cards), the requirements and detectron2 (needs a C++ compiler; on macOS run `xcode-select --install` first), and offers to install the LTX-2 code (see [LTX Alpha setup](#ltx-alpha-setup)) and the CorridorKey code (see [CorridorKey setup](#corridorkey-setup)).

### Windows

1. Install [Python 3.12](https://www.python.org/downloads/) and [git](https://git-scm.com/download/win). For ViTMatte and MEMatte, also install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with "Desktop development with C++".
2. Clone the repository (or download it as a zip):
   ```bat
   git clone https://github.com/lukaszomasta/Sammie-Roto-Panda.git
   cd Sammie-Roto-Panda
   ```
3. Run `install_dependencies.bat` and answer its questions, then start Sammie with `run_sammie.bat`.

The installer uses the embedded Python from the upstream release zip if `python-3.12.8-embed-amd64\` is present; otherwise it creates `venv\`.

## Models

All paths are relative to the Sammie folder, or to any folder listed in `model_paths.yaml` (see below).

### Model folders (panda.4)

Models don't have to live in `checkpoints/`. Copy `model_paths.yaml.example` to `model_paths.yaml` next to `sammie_main.py` and list other folders, the same way ComfyUI's `extra_model_paths.yaml` works. No symlinks are needed:

```yaml
studio_share:
    base_path: /aistore/models/sammie-roto2   # laid out like checkpoints/
    is_default: true                          # missing files are downloaded here
    ltx_alpha: /fast_nvme/models/ltx_alpha    # optional: one model folder elsewhere
```

Each folder has the same layout as `checkpoints/`. Every file is looked up in the listed folders in order, then in `checkpoints/`. A model can be split between folders, for example the LTX transformer on a share and its VAEs on the local disk. Models that load from a folder (SAM3, VideoMaMa, MiniMax-Remover, CorridorKey) use the first folder that has all of their files. Missing files are downloaded into the first folder marked `is_default: true` that exists on this machine (into `checkpoints/` if none does), and folders that don't exist are skipped, so one file can list the same share under its Linux path and its Windows path (`'\\server\share\models'`). Paths may be absolute, relative to the Sammie folder, or use `~` and `$VARIABLES`. Set `SAMMIE_MODEL_PATHS` to keep the file somewhere else. **Settings → Models** shows the search order and opens the file.

This lets several machines, including air-gapped ones, share one central model store, and the Sammie folder no longer has to carry tens of GB of weights.

### Upstream models

SAM2, EfficientTAM, MatAnyone, MatAnyone2, MiniMax-Remover and VideoMaMa work as in upstream: Sammie offers to download them the first time you use them.

### SAM3 (panda.1)

Gated: request access at [facebook/sam3](https://huggingface.co/facebook/sam3) first. Downloaded on first use when you are logged in to Hugging Face; otherwise place the files yourself:

| File | Put it in |
|---|---|
| `config.json`, `model.safetensors`, `merges.txt`, `processor_config.json` | `checkpoints/sam3/` |

### ViTMatte and MEMatte (panda.1)

| Model | Files | Source | Put it in |
|---|---|---|---|
| ViTMatte | `ViTMatte_S_DIS.pth`, `ViTMatte_B_DIS.pth` | [nielsr/vitmatte-checkpoints](https://huggingface.co/nielsr/vitmatte-checkpoints) | `checkpoints/vitmatte/` |
| MEMatte | `MEMatte_ViTS_DIM.pth` ([Google Drive](https://drive.google.com/file/d/122p3sdhJVb7vg4IXELeC9C3HEG9Mlh5z/view)), `MEMatte_ViTB_DIM.pth` ([Google Drive](https://drive.google.com/file/d/1NOV64zMSFtoKPASqvEvxQKI_PRY9m5IA/view)), `MEMatte.pth`: the real-world (AIM-500) ViT-S model, saved under this name ([Google Drive](https://drive.google.com/file/d/1R5NbgIpOudKjvLz1V9M9SxXr1ovAmu3u/view)) | [MEMatte repository](https://github.com/linyiheng123/MEMatte) | `checkpoints/mematte/` |

### LTX Alpha (panda.2)

Gated: accept the license on both Lightricks repositories first.

| File | Source | Size (GiB) | Needed for |
|---|---|---|---|
| `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | 39.1 | setup (or runtime without the fp8 build) |
| `ltx-2.5-video-vae-bf16.safetensors` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | 1.4 | runtime |
| `ltx-2.5-audio-vae-bf16.safetensors` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | 0.3 | runtime (loaded, never used) |
| `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | 24.5 | setup only |
| `ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors` | [Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen) | 1.2 | setup (or runtime without the fp8 build) |
| `ltx-2.5-22b-dev-transformer-bf16.safetensors` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (`diffusion_models/`) | 39.1 | **Full** quality only |

Put everything except Gemma in `checkpoints/ltx_alpha/`. Gemma can live anywhere; it's only read once.

On NVIDIA GPUs you normally don't need these: when files are missing, Sammie offers to download the prebuilt fp8 files (see the shortcut below; gated, needs a Hugging Face login with access to both repositories), the two VAEs and the LTX-2 code.

**Quality: Distilled or Full (panda.4).** The Matting tab's *LTX Quality* setting picks the model. *Distilled* (default) is the distilled LTX-2.5 transformer with 8 denoising steps. *Full* is the non-distilled LTX-2.5 transformer with Lightricks' own alpha-gen recipe (`ltx_pipelines.alpha_gen`: one stage, about 30 steps, CFG 1, STG off), about 4x slower. The first time you choose Full, Sammie offers to download the 39 GiB dev transformer and the Alpha-Gen LoRA (gated, verified by SHA-256); the LoRA is then fused in at load time. To make a smaller copy that loads faster, run `tools/build_ltx_fp8_fused.py --quality full` (and `tools/build_ltx_bf16_fused.py --quality full` for Apple Silicon); Sammie uses `ltx-2.5-22b-dev-alpha-gen-0.9-fp8-fused.safetensors` when it is there. The VAEs and the empty-prompt file are shared by both qualities.

### BiRefNet, RVM, MODNet and RMBG-1.4 (panda.4)

Downloaded on first use; to install offline, place the files yourself. These models have no mask input: Sammie crops each frame to the SAM-tracked object and limits the matte to the object's grown, feathered SAM mask, so they matte only the object you selected.

| Model | File | Source | Put it in |
|---|---|---|---|
| BiRefNet | `BiRefNet-matting.safetensors` (`model.safetensors`, renamed) | [ZhengPeng7/BiRefNet-matting](https://huggingface.co/ZhengPeng7/BiRefNet-matting) | `checkpoints/birefnet/` |
| BiRefNet HR | `BiRefNet_HR-matting.safetensors` (`model.safetensors`, renamed) | [ZhengPeng7/BiRefNet_HR-matting](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting) | `checkpoints/birefnet/` |
| RVM MobileNetV3 / ResNet50 | `rvm_mobilenetv3.pth`, `rvm_resnet50.pth` | [RobustVideoMatting releases](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0) | `checkpoints/rvm/` |
| MODNet | `modnet_photographic_portrait_matting.ckpt` | [MODNet](https://github.com/ZHKKKe/MODNet) (official copy on Google Drive; Sammie downloads the identical-name mirror [DavG25/modnet-pretrained-models](https://huggingface.co/DavG25/modnet-pretrained-models)) | `checkpoints/modnet/` |
| RMBG-1.4 | `model.safetensors`, `briarmbg.py` | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | `checkpoints/rmbg14/` |

BiRefNet HR works at 2048 px and needs about 5 GB of VRAM; the others need 1.6 GB or less. RVM and MODNet are trained on people.

### Which models allow commercial use

The Matting tab lists models in two groups. This is a summary, not legal advice; read each licence. A permissive code or weights licence is not enough on its own: BiRefNet, RVM, ViTMatte and MEMatte are listed as research-only because their weights were trained on datasets licensed for research only.

| Model | Licence | Commercial use |
|---|---|---|
| LTX Alpha | LTX-2.x Community License | Yes under US $10M annual revenue; larger organisations need a licence from Lightricks |
| CorridorKey | Corridor Key Licence | Yes on your own work; not for resale; over US $20M revenue needs paid seats |
| MODNet | Apache-2.0; trained on the authors' own data | Yes |
| MatAnyone, MatAnyone2 | S-Lab License 1.0 | No |
| BiRefNet, BiRefNet HR | MIT (code and weights); matting weights trained on research-only datasets (AIM-500, Distinctions-646, AM-2k, P3M-10k and others) | No |
| RVM | GPL-3.0 (code and weights); trained partly on Distinctions-646 and Adobe Image Matting, research-only datasets | No |
| ViTMatte | MIT (code), Apache-2.0 (weights); trained on Distinctions-646, a research-only dataset | No |
| MEMatte | MIT (code); trained on Composition-1k and AIM-500, research-only datasets | No |
| VideoMaMa | CC BY-NC 4.0; Stable Video Diffusion weights under the Stability AI Community License | No |
| RMBG-1.4 | BRIA RMBG-1.4 licence | No, without a paid licence from BRIA |

## LTX Alpha setup

**Shortcut: prebuilt files.** [lomasta/LTX-2.5-22b-Alpha-Gen-fp8-fused](https://huggingface.co/lomasta/LTX-2.5-22b-Alpha-Gen-fp8-fused) (gated: accept the LTX-2.x license there) has the fp8 transformer with the LoRA already fused and the encoded empty prompt. Put `ltx-2.5-22b-distilled-alpha-gen-0.9-fp8-fused.safetensors` and `empty_prompt_embeddings.safetensors` in `checkpoints/ltx_alpha/` together with the two VAEs from Lightricks/LTX-2.5, do step 1 below, and skip steps 2 and 3. You then don't need the bf16 transformer, the LoRA or Gemma.

To build the files yourself instead:

1. **Install the LTX-2 code.** Answer `y` when `install_dependencies.sh` asks, or run:
   ```bash
   LTX_REF=c3a7efb18256cba2d76cc32f5b47811d7c9ad642
   venv/bin/pip install --no-deps \
     "ltx-core @ git+https://github.com/Lightricks/LTX-2.git@${LTX_REF}#subdirectory=packages/ltx-core" \
     "ltx-pipelines @ git+https://github.com/Lightricks/LTX-2.git@${LTX_REF}#subdirectory=packages/ltx-pipelines"
   ```
   On Windows, use `venv\Scripts\pip` instead of `venv/bin/pip`, with the same arguments on one line. On Apple Silicon also run `venv/bin/pip install "mps-sdpa>=0.2.0"`. This is the exact LTX-2 revision Sammie was tested with (v1.6.3).

2. **Encode the empty prompt** (once; CPU, about 23 GB RAM and 6–8 minutes):
   ```bash
   venv/bin/python tools/encode_ltx_empty_prompt.py --gemma /path/to/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
   ```
   This writes `checkpoints/ltx_alpha/empty_prompt_embeddings.safetensors`. After this, you can delete the Gemma file.

3. **Optional, recommended: build the fp8 transformer** with the LoRA fused in (about 2.5 minutes with a CUDA GPU; needs about 32 GB RAM):
   ```bash
   venv/bin/python tools/build_ltx_fp8_fused.py              # Distilled
   venv/bin/python tools/build_ltx_fp8_fused.py --quality full   # Full (dev transformer)
   ```
   This writes `checkpoints/ltx_alpha/ltx-2.5-22b-distilled-alpha-gen-0.9-fp8-fused.safetensors`. Sammie uses it automatically when present, and you can then delete the bf16 transformer and the LoRA. The mattes match the unfused model within about 0.6/255 on average.

4. Put a copy of the [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) next to the weights.

When everything is in place, `checkpoints/ltx_alpha/` holds the video VAE, the audio VAE, `empty_prompt_embeddings.safetensors`, and either the fp8 fused transformer (NVIDIA), the bf16 fused transformer (other GPUs), or the bf16 transformer + LoRA. If something is missing, Sammie lists exactly what when you load the model.

**Apple Silicon.** Apple GPUs have no fp8, so a Mac needs a bf16 transformer. The faster option is the bf16 fused file: get the fp8 fused file (step 3, or the prebuilt shortcut above) and expand it, which needs no GPU and little RAM:
```bash
venv/bin/python tools/build_ltx_bf16_fused.py
```
This writes `checkpoints/ltx_alpha/ltx-2.5-22b-distilled-alpha-gen-0.9-bf16-fused.safetensors` (39.1 GiB), and you can then delete the fp8 file on the Mac. The expansion is exact: the mattes are bit-identical to the fp8 build. Without it, Sammie falls back to the bf16 transformer + LoRA. The model lives in unified memory, so plan on 64 GB or more.

**Hardware.** GPUs with 30 GiB of VRAM or more keep the whole model on the GPU. Smaller GPUs stream the transformer from system RAM. An 8 GB RTX 4060 with 62 GB RAM runs a 992×576 crop in batches of 49 frames (about 2.5 minutes per batch, 5.1 GiB VRAM peak). Resolutions of 1088 and above may run out of memory.

## CorridorKey setup

Sammie downloads the code and all weights (public, no login needed) the first time you use CorridorKey, after asking. To set it up by hand instead, for example for an offline copy:

1. **Install the code.** Answer `y` when `install_dependencies.sh` asks, or run:
   ```bash
   git clone https://github.com/nikopueringer/CorridorKey2.0.git CorridorKey2.0
   git -C CorridorKey2.0 checkout 485f5e9ab759ead6138cc990776184b59d6ea971
   venv/bin/pip install --no-deps "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@83bfa5bda008803f6521ce9547f94023b8afeddd"
   ```
   The checkout must be in `CorridorKey2.0/` inside the Sammie folder. It includes the MoGe code.

2. **Get the weights** (4.8 GB in all) and put them in `checkpoints/corridorkey/`, keeping these subfolders:

   | Files | Source | Put it in |
   |---|---|---|
   | `corridorkey_v2.safetensors` (2.7 GB), `foundation_stats.safetensors` | [nikopueringer/CorridorKey2.0](https://huggingface.co/nikopueringer/CorridorKey2.0) | `checkpoints/corridorkey/weights/` |
   | the whole repository except `*.pth.tar`, at revision `c0457f5dc26ca145f954cd4fc5bb6114e5705ad8` (1.7 GB) | [nvidia/C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M) | `checkpoints/corridorkey/vfms/cradio/C-RADIOv4-SO400M/` |
   | `model.pt` at revision `ca5f0e07ff01d3e5a364c1d954ed12ee1814b368` (0.4 GB) | [Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal) | `checkpoints/corridorkey/vfms/moge/` |
   | [`pretrain_rvm_small16_256_204031069.npz`](https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_small16_256_204031069.npz) (0.3 GB) | Google DeepMind [representations4d](https://github.com/google-deepmind/representations4d) | `checkpoints/corridorkey/vfms/rvm/` |

   C-RADIO, MoGe and RVM are frozen feature extractors that CorridorKey was trained on, so all three are needed. If something is missing, Sammie lists it when you load the model.

**Hardware.** NVIDIA GPUs only (RTX 30-series or newer). With the window set to Auto, CorridorKey picks the largest window that fits in free VRAM. An 8 GB RTX 4060 runs 1920×912 footage at about 2 frames/s (4-frame windows). Larger windows are more stable over time: on a 32 GB card expect around 48 frames at 1080p. "Internal Resolution" scales the frames down before matting.

## Colour management: EXR and DPX (panda.4)

EXR and DPX footage (a single frame or a sequence) is colour-managed with OpenColorIO, which comes built into OpenImageIO; nothing extra to install.

- **Opening footage.** Sammie asks for the footage's **input colourspace** (guessed from the file: OCIO file rules, a colourspace name in the file name, then scene-linear for float EXR) and a **working display / view**. The models and the viewer work on 8-bit frames made through that display/view, for example ACEScg through *sRGB - Display / ACES 2.0 - SDR 100 nits*. The original files stay referenced by the session, so keep them where they are.
- **Viewer.** An **OCIO** display and view selector appears next to the View selector. It changes only what is shown; the models keep the working display/view.
- **EXR export.** Mattes are written as data, one layer per object. *Include original frame as layer* writes the original pixels (not the 8-bit working frames). *Include premultiplied foreground (RGBA)* writes R, G, B, A: the original colour, or CorridorKey's foreground after a CorridorKey run, multiplied by the matte. The foreground goes back to scene colour through the inverse of the working view, accurate to about 0.5 %. **Output colourspace** sets the space of the colour channels. It defaults to the footage's own colourspace.
- **DPX export (10-bit).** A matte as a one-channel file, or colour with the matte as straight alpha (*Segmentation-Alpha*, *Matting-Alpha*, and the CorridorKey types). The output colourspace defaults to the footage's own, or ACEScct when the footage is linear, since 10-bit integers suit linear light badly.
- Sequence exports from EXR/DPX footage keep the footage's frame numbers (for example 1001-1100).
- **OCIO config** (Settings > General): the default is the `$OCIO` environment variable if it is set, otherwise the built-in ACES studio config (`ocio://studio-config-latest`, which has the camera log spaces). You can also choose the built-in CG config or a studio `.ocio` file.

Video and 8-bit image footage works as before. For those, EXR/DPX exports treat the frames as sRGB and can convert them to another output colourspace.

## Licenses

- **Sammie-Roto** and this fork's code: [GPL-3.0](LICENSE).
- **LTX-2 code and weights** (Lightricks): [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). Not included in this repository. Among other terms, organizations with annual revenue of $10M or more need a paid commercial license from Lightricks.
- **CorridorKey 2.0** code and weights (Corridor Digital): Corridor Key Licence, a variant of CC BY-NC-SA 4.0. Not included in this repository. You may use it on commercial work, but you may not sell it or charge for access to it; organizations with more than US $20M annual revenue need a paid seat per user. Its foundation models have their own licenses: C-RADIOv4 (NVIDIA Open Model License), MoGe-2 (MIT), RVM small, the Recurrent Video MAE from Google DeepMind (Apache 2.0 code, CC BY 4.0 weights; not the Robust Video Matting model below).
- **ViTMatte** code in `sammie/vitmatte/`: MIT ([LICENSE](sammie/vitmatte/LICENSE)). **MEMatte** code in `sammie/mematte/`: MIT, as stated in its README ([LICENSE](sammie/mematte/LICENSE)).
- **BiRefNet** code in `sammie/birefnet/`: MIT ([LICENSE](sammie/birefnet/LICENSE)). **Robust Video Matting** code in `sammie/rvm/`: GPL-3.0 ([LICENSE](sammie/rvm/LICENSE)). **MODNet** code in `sammie/modnet/`: Apache-2.0 ([LICENSE](sammie/modnet/LICENSE)).
- The weights of **BiRefNet-matting, RVM, ViTMatte and MEMatte** carry permissive licences, but they were trained on research-only matting datasets, so Sammie lists them under *Research / non-commercial* (see [Which models allow commercial use](#which-models-allow-commercial-use)).
- **RMBG-1.4** (BRIA AI): BRIA RMBG-1.4 licence, non-commercial. Neither its code nor its weights are in this repository; both are downloaded from BRIA's Hugging Face repository when you choose the model.
- **Gemma 4** is released under Apache 2.0. It is only used once, to make the LTX empty-prompt embedding, and is never shipped or loaded by Sammie.
- **SAM3** (Meta) and the upstream models' weights are covered by their own licenses; check each source before use.

This fork is not affiliated with Zarxrax, Lightricks, Corridor Digital, BRIA AI, NVIDIA, Microsoft, Meta or Google.

---

*The original Sammie-Roto 2.3.3 README follows.*

# Sammie-Roto 2
**S**egment **A**nything **M**odel with **M**atting **I**ntegrated **E**legantly

![Sammie-Roto 2 screenshot](https://github.com/user-attachments/assets/bc2c99c8-4039-49f1-94ed-65f104a83e8d)

[![GitHub Downloads](https://img.shields.io/github/downloads/Zarxrax/Sammie-Roto-2/total)](https://github.com/Zarxrax/Sammie-Roto-2/releases)
[![GitHub Code License](https://img.shields.io/github/license/Zarxrax/Sammie-Roto-2)](LICENSE)
[![Discord](https://img.shields.io/discord/1437589475369811970?label=Discord&color=blue)](https://discord.gg/jb5qrFyGFF)

**Please add a Github Star if you find it useful!**

Sammie-Roto 2 is an easy-to-use, cross-platform desktop application for AI assisted masking of video clips. It has 3 primary functions:
- Video Segmentation using [SAM2](https://github.com/facebookresearch/sam2)
- Video Matting using [MatAnyone](https://github.com/pq-yang/MatAnyone), [MatAnyone 2](https://github.com/pq-yang/MatAnyone2), and [VideoMaMa](https://github.com/cvlab-kaist/VideoMaMa)
- Video Object Removal using [MiniMax-Remover](https://github.com/zibojia/MiniMax-Remover)

Sammie-Roto 2 is free and open source, but runs models produced by several external projects and organizations. Some models may have restrictions on commercial usage. Please check with the relevant model provider if you have questions regarding licensing.

### Updates
**Full Changelog can be seen under [releases](https://github.com/Zarxrax/Sammie-Roto-2/releases)**
- [04/17/2026] 2.3.3 - Several large performance optimizations, and colorspace conversions are now handled correctly.
- [04/10/2026] 2.3.2 - Improved temporal stability for VideoMaMa.
- [04/02/2026] 2.3.1 - Added a live preview during segmentation while holding the shift key.
- [03/27/2026] 2.3.0 - Added VideoMaMa model, added option to combine objects when matting, fixed major segmentation bug, and more.
- [03/08/2026] 2.2.0 - Added MatAnyone2 model.
- [01/18/2026] 2.1.1 - Rebuilt the export dialog, slightly faster application startup, bug fixes.
- [12/16/2025] 2.1.0 - Added In/Out markers. Modifying points no longer deletes tracking data. Enabled half-precision for much faster segmentation. Added EfficientTAM model.
- [11/23/2025] 2.0.0 - First stable release. Includes several new features and bugfixes. New quick-start video tutorial and [Discord server](https://discord.gg/jb5qrFyGFF).
- [10/31/2025] Release of Sammie-Roto 2 Beta.

### Documentation and Tutorials:
## [Wiki Documentation and usage guide](https://github.com/Zarxrax/Sammie-Roto-2/wiki)

[![Quick Start Video](https://img.youtube.com/vi/m0iZpxsZJcE/0.jpg)](https://www.youtube.com/watch?v=m0iZpxsZJcE)

*This video does not cover new features and changes added since version 2.0

### Installation (Windows):
- Download latest version from [releases](https://github.com/Zarxrax/Sammie-Roto-2/releases)
- Extract the zip archive to any location that doesn't restrict write permissions (so not in Program Files)
- Run 'install_dependencies.bat' and follow the prompt.
- Run 'run_sammie.bat' to launch the software.

Everything is self-contained in the Sammie-Roto folder. If you want to remove the application, simply delete this folder. You can also move the folder.

### Installation (Linux, Mac)
- MacOS users: Make sure Homebrew is installed.
- Ensure [Python](https://www.python.org/) is installed (version 3.10 or higher, 3.12 recommended)
- Download latest version from [releases](https://github.com/Zarxrax/Sammie-Roto-2/releases)
- Extract the zip archive.
- Open a terminal and navigate to the Sammie-Roto folder that you just extracted from the zip.
- Execute the following command: `bash install_dependencies.sh` then follow the prompt.
- MacOS users: double-click "run_sammie.command" to launch the program. Linux users: `bash run_sammie.command` or execute the file however you prefer.

### Acknowledgements
* [SAM 2](https://github.com/facebookresearch/sam2)
* [EfficientTAM](https://github.com/yformer/EfficientTAM)
* [MatAnyone](https://github.com/pq-yang/MatAnyone) & [MatAnyone2](https://github.com/pq-yang/MatAnyone2)
* [Wan2GP](https://github.com/deepbeepmeep/Wan2GP) (for optimized MatAnyone code)
* [VideoMaMa](https://github.com/cvlab-kaist/VideoMaMa)
* [MiniMax-Remover](https://github.com/zibojia/MiniMax-Remover)
* Some icons by [Yusuke Kamiyamane](http://p.yusukekamiyamane.com/)
