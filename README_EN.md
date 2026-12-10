# Personal-Compute-Lab: A Personal Compute Laboratory

A personal compute laboratory for ordinary people: **it works as an AI teaching aid, as a hardware experiment platform, and as an actual production tool.**
Every experiment runs on your own machine and every number comes from a real measurement. Anything that cannot run gets its blocker written down — **no fabricated benchmarks, no invented quality claims, no made-up training curves.**

Current version: **v0.2.1** (scientific review + production capability + training fundamentals + compute economics + Chinese workbench)

**Project Status: Learning Project / Completed / Not Actively Maintained.**

> This is a personal learning, compute-exploration and experience-sharing project — not a commercial product. All results reflect one specific hardware and software configuration and do not represent other machines. v0.2.1 is the closing milestone; no long-term maintenance, dependency upgrades, cross-platform support or bug fixes are promised. The Chinese README (`README.md`) is the primary document.

![Workbench](docs/screenshots/workbench_run.png)

## Questions this project answers

- What can this GPU actually do, and what can it not do?
- Why does "GPU is faster than CPU" stop being true on small tasks?
- What do one image, one video, and one audio clip really cost in electricity and machine depreciation?
- How large a model fits in 6 GB of VRAM, and can it be fine-tuned?
- Tutorials say "use FP16, it is faster" — is that true on *this* card?

## Verified environment

- Windows 11, Python 3.13.14
- PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.24
- NVIDIA GTX 1660 Ti Max-Q, 6 GB, compute capability 7.5 (Turing, **has Tensor Cores**), driver 581.80
- Intel i7-9750H (6 cores / 12 threads), 7.8 GB system RAM
- FFmpeg 8.1.1 full build (`libx264` and `h264_nvenc` both available)

AMD / Intel / Apple Silicon are **not verified** and are not claimed as supported. See `docs/HARDWARE_MATRIX.md`.

## Experiments (16, all really run on this machine)

| ID | Experiment | Script | Measured headline |
|---|---|---|---|
| 01 | CPU vs GPU matmul | `benchmark.py` | 7.42× at N=4096; at N≤256 both are in the same order of magnitude (GPU pays ~41 µs launch overhead) |
| 02 | AI image super-resolution | `exp02_image_enhance.py` | CPU 29.19 s vs GPU 0.647 s (45×); FP16 unusable on this box |
| 03 | Video encode, CPU vs NVENC | `exp03_video_encode.py` | 720p: 2.665 s → 0.892 s (2.99×), slightly lower quality at equal bitrate |
| 04 | Speech to text | `exp04_speech_to_text.py` | Whisper tiny CER 0.333 on synthetic speech; TXT/SRT export |
| 05 | Batch image pipeline | `modules/image_batch/batch_pipeline.py` | 61.2 images/min on GPU; same image 17× slower on CPU |
| 06 | AI background removal | `modules/bg_remove/remove_bg.py` | U-2-Net 0.63 s/image, 0.98% soft-edge pixels; GrabCut is hard-edged |
| 07 | Video super-resolution | `modules/video_sr/video_sr.py` | 11.44 s per 720p frame, 875 MiB VRAM (tile=192) |
| 08 | Local LLM inference (Ollama) | `modules/ollama/ollama_probe.py` | TTFT 22.8 ms, 248 tok/s, 461 MiB VRAM (0.5B model) |
| 09 | Tensor size vs VRAM | `modules/training/tensor_vram.py` | `elements × bytes` matches measurement exactly; training VRAM = params × 4.13 |
| 10 | Data transfer cost | `modules/training/transfer_cost.py` | H2D 5.3–6.0 GB/s; moving 256 MiB ≈ 7.9× a 2048 matmul |
| 11 | Autograd and gradient descent | `modules/training/autograd_lab.py` | Analytic derivative equals autograd exactly; lr=1.05 diverges |
| 12 | MNIST training | `modules/training/mnist_train.py` | GPU 35.4 s / CPU 56.1 s, 98.4% val accuracy; R4 decomposition: 5.95× on pure compute, 93% of the epoch is spent waiting for data |
| 13 | SHA-256 and proof of work | `modules/hash/pow_lab.py` | 270–352 MiB/s hashing, ~0.61 MH/s PoW; **no pool, no wallet** |
| 14 | Compute cost calculator | `modules/cost/cost_model.py` | 1000 images on GPU = ¥208.61, dominated by labour |
| 15 | Text to image (tiny-sd) | `modules/sd/sd_probe.py` | 8 steps in 8.14 s, 1386 MiB VRAM |
| 16 | LoRA fine-tuning feasibility | `modules/training/lora_check.py` | Trainable params down to 4.55%, VRAM 43.0 vs 53.7 MiB, 2.4× faster per step |

## Important: three v0.1 conclusions were wrong

v0.1 shipped three claims that do not survive a controlled experiment. v0.2 overthrows and rewrites them. Full reasoning: **`docs/V02_REVIEW.md`**.

| v0.1 claim | What the re-test showed |
|---|---|
| GPU is 4.11× slower at N=128 | At small sizes CPU and GPU are the same order of magnitude; cross-process spread is 18.9–77.1 µs. The real GPU cost is a **~41 µs dispatch overhead** |
| CPU and GPU outputs are "completely identical" | **Not pixel-identical**: 0.0274% of pixels differ by 1 level, cross-compared PSNR 88.53 dB |
| FP16 overflowed because the card lacks Tensor Cores | The card **does** have Tensor Cores. Root cause is the **cuDNN fp16 convolution kernel computing garbage when input channels ≥128** (0 non-finite after disabling cuDNN) |
| Whisper tiny is 1.34× slower on GPU | Across 6 conditions **GPU was faster every time**; end-to-end 1.2–1.9×, encoder 8.7× — the autoregressive decoder is the bottleneck |

## Quick start (Windows)

```bat
:: one-shot install (minimal) + launch the workbench
start_windows.bat

:: full install: image / speech / cutout / diffusion / MNIST experiments
start_windows.bat install full

:: launch only (dependencies already installed)
start_windows.bat start
.venv\Scripts\python.exe workbench\server.py

:: run the 32 self-checks / remove the virtual environment
start_windows.bat test
start_windows.bat uninstall
```

Open `http://127.0.0.1:8765`. In the UI you can read live hardware telemetry (temperature / power / utilization), pick an experiment, tune parameters, upload your own material, run it, watch the streaming log and model-download progress, cancel it, compare before/after, and download the report and data files.

**It binds to 127.0.0.1 only, never 0.0.0.0, and has no sharing or tunnelling feature.**

![Material upload and experiment parameters](docs/screenshots/workbench_upload.png)

Manual install:

```bat
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements\torch-cu130.txt
.venv\Scripts\python.exe -m pip install -r requirements\base.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp02.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp05.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp06.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp15.txt
```

Run a single experiment from the command line:

```bat
.venv\Scripts\python.exe review\review02_image.py
.venv\Scripts\python.exe modules\image_batch\batch_pipeline.py --input exp05_inputs --device cuda
.venv\Scripts\python.exe modules\training\mnist_train.py --epochs 2 --device both
.venv\Scripts\python.exe modules\cost\cost_model.py --service-price 1.0
```

Uninstall (removes the venv and generated outputs, keeps your source and weights):

```bat
start_windows.bat uninstall
```

## Directory layout

```
Personal-Compute-Lab/
├── lablib/                 shared library: hwinfo (device/telemetry), timing (3 timing methods), registry (experiment registry)
├── modules/                v0.2 experiment modules, grouped by capability
│   ├── image_batch/        batch enhance / denoise / resize / format conversion + synthetic test assets
│   ├── bg_remove/          AI cutout + GrabCut fallback
│   ├── video_sr/           video super-resolution
│   ├── ollama/             local LLM inference probe
│   ├── sd/                 text-to-image
│   ├── training/           VRAM / transfer / autograd / MNIST / LoRA
│   ├── hash/               SHA-256 and proof of work
│   └── cost/               cost analysis
├── review/                 independent audit scripts (v0.2, never overwrite historical data)
├── workbench/              Chinese workbench (server.py + index.html)
├── docs/                   review report, concept map, hardware matrix, tutorial, screenshots
├── tests/                  automated tests
├── exp*_outputs/           real artifacts and results.json per experiment
├── weights/                Real-ESRGAN weights (not versioned)
└── *.py                    v0.1 experiment scripts (kept verbatim, not refactored)
```

## Safety and privacy

- All test media is generated procedurally or comes from an FFmpeg test source. **No private photos or recordings.**
- Inputs are read-only; outputs go to separate directories and never overwrite sources.
- No pool connection, no wallet, no background daemon; no voltage changes, no overclocking.
- Result files have local absolute paths stripped; no serial numbers, usernames or API keys.
- The workbench listens on loopback only and uploads nothing.
- Uploaded material stays under `exp*_inputs/` on your own disk and is rejected if the suffix or size is outside the allow-list.

See `SECURITY.md` and `SECURITY_REVIEW.md`.

## Models and licenses

| Model / tool | Source | License | Size |
|---|---|---|---|
| RealESRGAN_x4plus.pth | xinntao/Real-ESRGAN release | Code BSD-3-Clause; weights not separately licensed — check before commercial use | 64 MiB |
| Whisper tiny / base | OpenAI | MIT | 72 / 139 MiB |
| u2net.onnx | danielgatis/rembg release | U-2-Net Apache-2.0; rembg MIT | 176 MiB |
| tiny-sd | segmind/tiny-sd (HF) | Per its model card — check before commercial use | ≈1 GB |
| qwen2.5:0.5b | Ollama library | Per its model card (Apache-2.0) | 398 MB |
| Ollama 0.40.21 | GitHub release zip | MIT | 1.74 GB |
| FFmpeg 8.1.1 full | Gyan build | LGPL/GPL depending on build | not redistributed |

Project code is MIT, see `LICENSE`. Full inventory: `THIRD_PARTY_LICENSES.md`.

## Documentation

- `docs/V02_REVIEW.md` — **independent review and revision record (start here)**
- `docs/TUTORIAL.md` — step-by-step beginner walkthrough from zero
- `docs/CONCEPTS.md` — concept map: NumPy / Pandas / PyTorch / CUDA / Tokenizer / Transformers / PEFT
- `docs/HARDWARE_MATRIX.md` — hardware compatibility matrix and VRAM budget
- `CHECKPOINT.md` — current state snapshot and how to continue
- `CHANGELOG.md` — version history
- `V02_验收报告.md` — acceptance report (done / not verified / real data / release advice)
- `REPRODUCE.md`, `TROUBLESHOOTING.md`, `CONTRIBUTING.md`, `ROADMAP.md`
- `实验报告.html`, `P0_实验报告.html` — v0.1 visual reports (historical archive)

## How to read a result file

Every `results.json` carries enough context to be re-checked rather than trusted:

```jsonc
{
  "device": { "name": "NVIDIA GeForce GTX 1660 Ti ...", "vram_total_mib": 6144, "compute_capability": "7.5" },
  "method": { "timer": "perf_counter", "warmup": 3, "repeat": 5, "sync": "torch.cuda.synchronize" },
  "rows": [ /* ... */ ],
  "limits": [ "no temporal consistency", "fp16 unavailable: cuDNN fp16 conv broken at C>=128" ]
}
```

Missing metrics are written as `N/A` with a reason instead of being filled in with a guess.
