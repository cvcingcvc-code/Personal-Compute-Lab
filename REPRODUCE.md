# 可复现命令与数据文件（v0.2）

**目标：任何人拿到这个目录，都能把每个数字重新跑出来。**

## 一、环境锁定

本机实测版本：

- Windows 11，Python 3.13.14
- torch 2.14.1+cu130，CUDA 13.0，cuDNN 9.24
- numpy 2.5.5，matplotlib 3.11.2，Pillow 13.0.0
- openai-whisper 20250625，rembg 2.0.90，onnxruntime 1.32.0
- diffusers 0.43.0，transformers 5.27.0，torchvision 0.29.1
- FFmpeg 8.1.1 Gyan full build（含 libx264 与 h264_nvenc）
- 驱动 581.80，GTX 1660 Ti Max-Q 6 GB，i7-9750H 6C/12T，系统内存 7.8 GB

依赖清单在 `requirements/`，按实验拆分。全量一次性安装用 `requirements/v02-all.txt`。

## 二、安装

一键（最小集，能跑矩阵乘法 / 哈希 / 成本 / 工作台）：

```bat
start_windows.bat install
```

全量（图片、语音、抠图、文生图、MNIST）：

```bat
start_windows.bat install full
```

手动：

```bat
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements\torch-cu130.txt
.venv\Scripts\python.exe -m pip install -r requirements\base.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp05.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp06.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp12.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp15.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp04.txt
```

干净环境实测：不带 `--system-site-packages` 的新 venv，只装 torch + base，
**4 分 02 秒**装完，`torch.cuda.is_available()` 为 True，32 项自检全绿，工作台正常提供 16 个实验。

## 三、模型与外部工具（不进版本库）

| 资源 | 获取方式 | 体积 | 校验 |
|---|---|---|---|
| RealESRGAN_x4plus.pth | `curl -L -o weights\RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth` | 64 MiB | 67,040,989 字节；SHA256 `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` |
| Whisper tiny | `whisper.load_model("tiny")` 自动下载到 `%USERPROFILE%\.cache\whisper` | 72 MiB | SHA256 `65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9` |
| Whisper base | `whisper.load_model("base")` 同上 | 139 MiB | 按官方发布 |
| u2net.onnx | `rembg` 首次运行自动下载到 `%USERPROFILE%\.u2net` | 176 MiB | 按 danielgatis/rembg 发布 |
| qwen2.5:0.5b | `tools\ollama\ollama.exe pull qwen2.5:0.5b` | 398 MB | OLLAMA_LLM_LIBRARY=cuda_v12 才能用 GPU |
| tiny-sd | diffusers 首次从 HuggingFace 下载 | ≈1 GB | 需要能访问 huggingface.co |
| FFmpeg | 自备，需在 PATH 中且含 libx264 / h264_nvenc | — | `ffmpeg -hide_banner -encoders \| findstr nvenc` |

Ollama 用官方 zip 解压到 `tools/ollama/`，不通过 pip 安装。

## 四、逐个实验的复现命令

### 复核脚本（对应 `docs/V02_REVIEW.md` 的 R1–R3）

```bat
.venv\Scripts\python.exe review\review01_matmul.py        :: 三种计时法 + 跨进程波动 + 发令开销
.venv\Scripts\python.exe review\review01b_thread_effect.py :: 验证"CUDA 上下文拖慢 CPU"假说
.venv\Scripts\python.exe review\review02_image.py          :: 逐像素比对 + 权重统计 + 激活追踪 + cuDNN 开关 + 通道扫描
.venv\Scripts\python.exe review\review03_whisper.py        :: tiny/base × 8/24/48 秒，阶段拆分
.venv\Scripts\python.exe review\review04_mnist_dataloader.py :: R4：MNIST 三段拆解 × num_workers × 3 次重复（约 15 分钟）
.venv\Scripts\python.exe review\show_review01.py           :: 打印 review01 摘要
```

输出：`review/review01_matmul.json`、`review01b_thread_effect.json`、`review02_image.json`、`review03_whisper.json`、`review04_mnist_dataloader.json`。

> R4 只需重算结论文字（不重新测量）时用 `--recompute-only`，秒级完成。

### 16 个实验

```bat
:: 01 矩阵乘法
.venv\Scripts\python.exe benchmark.py --sizes 128 512 1024 2048 4096 --repeats 5 --warmup 3

:: 02 单图超分
.venv\Scripts\python.exe exp02_image_enhance.py --cpu-repeats 2 --gpu-repeats 5 --tile 0

:: 03 视频编码
.venv\Scripts\python.exe exp03_video_encode.py

:: 04 语音转写
.venv\Scripts\python.exe exp04_speech_to_text.py --model tiny

:: 05 图片批量（先造素材，或直接用自己的目录）
.venv\Scripts\python.exe modules\image_batch\make_assets.py
.venv\Scripts\python.exe modules\image_batch\batch_pipeline.py --input exp05_inputs --device cuda --ops enhance --tile 256
.venv\Scripts\python.exe modules\image_batch\batch_pipeline.py --input exp05_inputs --device cpu --ops denoise,resize,convert --width 640 --format webp

:: 06 背景去除
.venv\Scripts\python.exe modules\bg_remove\remove_bg.py --input exp06_inputs --mode both

:: 07 视频超分
.venv\Scripts\python.exe modules\video_sr\video_sr.py --input exp03_inputs\source_720p30_8s.mp4 --max-frames 8 --scale 2 --tile 192

:: 08 本地推理（需先把 Ollama 放好并设好后端）
set OLLAMA_LLM_LIBRARY=cuda_v12
.venv\Scripts\python.exe modules\ollama\ollama_probe.py --model qwen2.5:0.5b --runs 3

:: 09 张量显存
.venv\Scripts\python.exe modules\training\tensor_vram.py

:: 10 传输成本
.venv\Scripts\python.exe modules\training\transfer_cost.py

:: 11 自动求导
.venv\Scripts\python.exe modules\training\autograd_lab.py

:: 12 MNIST
.venv\Scripts\python.exe modules\training\mnist_train.py --epochs 2 --batch 128 --device both

:: 13 哈希与 PoW（纯 CPU，不联网、不挖矿）
.venv\Scripts\python.exe modules\hash\pow_lab.py --seconds 10 --difficulty 4

:: 14 成本模型
.venv\Scripts\python.exe modules\cost\cost_model.py --price-per-kwh 0.6 --gpu-price 2000 --service-price 1.0

:: 15 文生图
.venv\Scripts\python.exe modules\sd\sd_probe.py --prompt "a red apple on a wooden table, soft light, photo" --steps 8 --size 384

:: 16 LoRA（已注册为独立实验，工作台可点）
.venv\Scripts\python.exe modules\training\lora_check.py --rank 8 --steps 30
```

## 五、数据文件对照表

| 文件 | 内容 |
|---|---|
| `results.json` / `results.csv` | 实验 01 矩阵乘法真实耗时 |
| `exp02_results.json` / `.csv` | 图片增强耗时、显存、PSNR/SSIM、模型校验和 |
| `exp03_results.json` / `.csv` | 视频编码耗时、体积、PSNR/SSIM、编码器检测 |
| `exp04_results.json` / `.csv` | 语音识别耗时、CER、显存、字幕输出 |
| `exp05_outputs/results.json` | 批量图片：每张的分阶段耗时、吞吐、显存 |
| `exp06_outputs/results.json` | 抠图：耗时、软边占比、provider 列表、GPU 阻塞原因 |
| `exp07_outputs/results.json` | 视频超分：单帧耗时、显存峰值、输出尺寸 |
| `exp08_outputs/comparison.json` | Ollama：TTFT、token/s、显存、CPU/GPU 对照 |
| `exp09_outputs/results.json` | 张量与显存：理论 vs 实测、训练倍率 |
| `exp10_outputs/results.json` | H2D/D2H 带宽、pinned 对照、换算成矩阵乘次数 |
| `exp11_outputs/results.json` | 解析导数 vs autograd、学习率扫描、链式深度 |
| `exp12_outputs/results.json` | MNIST：每 epoch 的 loss/acc、CPU/GPU 耗时 |
| `exp13_outputs/results.json` | 哈希吞吐、PoW 尝试次数、功耗与电费估算、安全声明 |
| `exp14_outputs/cost_report.json` | 成本分项、场景模拟、measured/assumed 标记 |
| `exp15_outputs/results.json` | 文生图：步数耗时、显存峰值、图片路径 |
| `exp16_outputs/results.json` | LoRA：可训练参数占比、显存、每步耗时 |

`exp*_inputs/` 与 `exp*_outputs/` 里的多媒体文件由脚本重新生成，不入库。

## 六、自检

```bat
start_windows.bat test
:: 或
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

32 项，覆盖五类：

1. **基线未被破坏**——实验 01 的 N=4096 数值必须仍是 486.205 / 61.814 ms；
2. **v0.2 数据自洽**——逐像素差异确实存在、fp16 根因证据存在、Whisper 六个条件 GPU 全快、
   显存公式吻合、LoRA 可训练参数下降、成本模型区分实测与假设；
3. **注册表一致**——每条字段完整、`verified` 必须有结果文件、id 唯一；
4. **工作台安全**——参数白名单、上传拒绝非法类型与路径穿越、进度识别不到就返回 None、默认只绑回环；
5. **隐私与许可**——无绝对路径、无明文密钥、模型 URL 为 HTTPS、`.gitignore` 覆盖大文件。

## 七、复现说明

- 数字会随机器、驱动、室温、是否插电变化。本项目给的是**一次可复现的实测**，不是标准答案。
- 小尺寸矩阵乘法的跨进程波动可达 18.9–77.1 µs，**不要用它下倍数结论**。
- 所有 GPU 计时都做了 `torch.cuda.synchronize()`；模型加载、数据搬运、计算、文件 I/O 分开记录。
- 测不到的指标写 `N/A` 并附原因，不用估算值顶替。
