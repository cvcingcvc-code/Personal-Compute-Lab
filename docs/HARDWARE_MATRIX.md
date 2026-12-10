# 硬件兼容性矩阵

**只声明本机实际验证过的组合。** 没有实测过的格子写"未验证"，不写"应该可以"。

验证机：Windows 11（10.0.26300）｜Intel i7-9750H（6 核 12 线程）｜7.8 GB 内存｜NVIDIA GTX 1660 Ti Max-Q 6 GB（TU116，计算能力 7.5，24 SM，带 Tensor Core）｜驱动 581.80｜Python 3.13.14｜PyTorch 2.14.1+cu130｜cuDNN 9.24｜FFmpeg 8.1.1 full build。

## 一、按功能

| 功能 | NVIDIA CUDA（本机） | 纯 CPU（本机） | AMD ROCm | Intel Arc / oneAPI | Apple Silicon |
|---|---|---|---|---|---|
| 矩阵乘法基准 | ✅ 已验证 | ✅ 已验证 | 未验证 | 未验证 | 未验证 |
| 图片超分 Real-ESRGAN | ✅ 已验证（fp32） | ✅ 已验证（29.19 s/张） | 未验证 | 未验证 | 未验证 |
| 图片超分 fp16 | ❌ **不可用**（cuDNN 缺陷，见 R2） | ❌ 不适用 | 未验证 | 未验证 | 未验证 |
| 图片批量流水线 | ✅ 已验证（61.2 张/分） | ✅ 已验证 | 未验证 | 未验证 | 未验证 |
| AI 抠图 U-2-Net | ❌ 未验证（onnxruntime 为 CPU 版） | ✅ 已验证（0.63 s/张） | 未验证 | 未验证 | 未验证 |
| 视频编码 NVENC | ✅ 已验证（2.99× 于 x264） | ✅ libx264 已验证 | 未验证 | 未验证 | 未验证 |
| 视频超分（逐帧分块） | ✅ 已验证（11.4 s/720p 帧） | 未验证（预计极慢） | 未验证 | 未验证 | 未验证 |
| Whisper 语音识别 | ✅ 已验证（encoder 快 8.7×） | ✅ 已验证 | 未验证 | 未验证 | 未验证 |
| Ollama 本地推理 | ⚠️ 需设 `OLLAMA_LLM_LIBRARY=cuda_v12` | ✅ 已验证（246 tok/s） | 未验证 | 未验证 | 未验证 |
| Stable Diffusion 文生图 | ✅ 已验证（tiny-sd，1386 MiB） | 未验证 | 未验证 | 未验证 | 未验证 |
| MNIST 训练 | ✅ 已验证（val 98.4%） | ✅ 已验证（val 98.5%） | 未验证 | 未验证 | 未验证 |
| LoRA 微调机制 | ✅ 已验证（自建小模型） | 未验证 | 未验证 | 未验证 | 未验证 |
| SHA-256 / PoW | — 不适用（无 GPU 实现） | ✅ 已验证（约 0.78 MH/s） | — | — | — |

## 二、按软件版本

| 组件 | 本机版本 | 备注 |
|---|---|---|
| PyTorch | 2.14.1+cu130 | 需与 CUDA 版本匹配；CPU 版也能跑本项目的非 GPU 模块 |
| torchvision | 0.29.1+cu130 | 仅 MNIST 需要 |
| cuDNN | 9.24 | **fp16 卷积在输入通道 ≥128 时算错**，见 R2 |
| FFmpeg | 8.1.1 full build | 需含 `libx264` 与 `h264_nvenc`；`ffmpeg -encoders` 自查 |
| onnxruntime | 1.32.0（CPU） | 可用 provider 仅 `AzureExecutionProvider`/`CPUExecutionProvider` |
| openai-whisper | 已装（tiny/base 权重） | 模型缓存在 `~/.cache/whisper/` |
| Ollama | 0.40.21（zip 免安装） | 默认 cuda_v13 后端崩溃，cuda_v12 正常 |
| diffusers | 0.43.0 | tiny-sd 需 `torch_dtype=float16` |

## 三、已知阻塞（不是"没做"，是"做了但环境不允许"）

| 项目 | 现象 | 根因 | 证据 |
|---|---|---|---|
| 图片 fp16 推理 | 输出大面积 NaN | cuDNN fp16 卷积内核缺陷（通道 ≥128） | `review/review02_image.json → channel_sweep` |
| Ollama 默认启动 | `llama-server exit status 5` | 默认选 cuda_v13 后端，本机崩溃 | `tools/ollama_cuda12.log` 与 `exp08_outputs/comparison.json` |
| 抠图 GPU 加速 | provider 列表无 CUDA | 装的是 CPU 版 onnxruntime | `exp06_outputs/results.json → backend` |
| ComfyUI 集成 | 未安装 | 需独立环境与自定义节点 | `exp15_outputs/results.json → comfyui` |
| 7B 模型 LoRA | 显存不足 | fp16 权重 14 GB > 6 GB | `exp16_outputs/results.json → estimates` |

## 四、显存预算速查（6 GB 卡实际可用约 5.0–5.5 GB）

| 任务 | 实测/估算峰值 | 来源 |
|---|---:|---|
| 4096 矩阵乘法 | 200 MiB | `results.json` |
| Real-ESRGAN 单图 360×270 | 545–747 MiB | `exp05_outputs/results.json` |
| 视频超分 720p（tile=192） | 875 MiB | `exp07_outputs/results.json` |
| Whisper base | 363 MiB | `review/review03_whisper.json` |
| tiny-sd 384×384 出图 | 1386 MiB | `exp15_outputs/results.json` |
| Ollama qwen2.5:0.5b | 461 MiB | `nvidia-smi` + `/api/ps` |
| 33.6M 参数 MLP 训练（Adam） | 657 MiB | `exp09_outputs/results.json` |
| 7B LoRA（估算） | ≈15 GB | `exp16_outputs/results.json` |

## 五、复现你的机器

```bash
# 1) 看硬件与 CUDA
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv

# 2) 看 FFmpeg 是否支持你要的编码器
ffmpeg -hide_banner -encoders | grep -E "nvenc|libx264"

# 3) 跑本项目的自检（会告诉你哪些模块在当前环境可用）
python -m unittest discover -s tests -v

# 4) 用工作台看实时状态
python workbench/server.py
```
