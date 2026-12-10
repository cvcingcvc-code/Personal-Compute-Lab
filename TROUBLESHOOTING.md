# 故障排查（v0.2）

按"症状 → 自查 → 真实原因"组织。每条都对应本机真实踩过的坑，不是通用建议。

---

## 安装与启动

### 双击 `start_windows.bat` 一闪而过 / 报 python 不是命令

`start_windows.bat` 用 `python` 命令行，PATH 里没有就会立刻退出。

自查：

```bat
python --version
where python
```

重装 Python 时勾选 **Add Python to PATH**。或在项目里手动执行：

```bat
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements\torch-cu130.txt
.venv\Scripts\python.exe -m pip install -r requirements\base.txt
```

### 装依赖卡在下载 / 报 SSL 错误

常见原因是残留代理变量。当前 shell 里清空（大小写都要）：

```bat
set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set http_proxy=
set https_proxy=
set all_proxy=
```

实测：`edge-tts`、Whisper 模型下载在设置了 `WSS_PROXY` 时会失败，清空后正常。

### 想确认环境没坏

```bat
start_windows.bat test
```

跑 32 项自检，不需要 GPU，不需要重跑实验，约 20–30 秒。全绿再往下查。

---

## 工作台

### 浏览器打不开 `127.0.0.1:8765`

1. 看命令行窗口有没有 `GPU Lab 工作台已启动`。没有就是启动失败，先看那里的报错。
2. 端口被占用（常见于上一个进程没退干净）：

```bat
.venv\Scripts\python.exe workbench\server.py --port 8770
```

3. **不要**为了"能远程访问"把 `--host` 改成 `0.0.0.0`。本项目刻意只绑回环地址。

### 上传素材被拒绝

界面会直接给出原因，对应规则：

| 提示 | 原因 | 处理 |
|---|---|---|
| 不支持的文件类型 | 只收 png/jpg/jpeg/webp/bmp/mp4/mov/wav/mp3/m4a/flac/txt | 先转格式 |
| 文件超过 64 MiB 上限 | 单文件上限 | 压缩或裁剪 |
| 该实验不接受上传素材 | 注册表里该实验没有 `input_dir` | 换有素材目录的实验 |
| 文件名只能包含中英文… | 名字里有 `\|` `&` `;` 等字符 | 改名 |

同名文件**不会被覆盖**，自动加 `_1`、`_2`。基线素材因此永远是原样。

### 日志里没有进度条

模型下载进度是从日志文本里识别的（百分比 / 已传体积 / 速度）。
识别不到就整块不显示——**这是设计，不是 bug**。不会给你一个编出来的百分比。

### 关掉浏览器再打开，结果没了

任务记录在内存里，服务重启就清空。结果文件本身还在 `exp*_outputs/`，
界面左侧"历史结果"会列出磁盘上的真实文件。

---

## GPU 与 CUDA

### `torch.cuda.is_available()` 返回 False

依次查：

```bat
nvidia-smi
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

| 现象 | 含义 | 处理 |
|---|---|---|
| `nvidia-smi` 无输出 | 没驱动或没 NVIDIA 卡 | 装驱动，或接受纯 CPU 运行 |
| `torch.version.cuda` 是 `None` | 装成了 CPU 版 torch | 按 `requirements/torch-cu130.txt` 从官方 cu130 索引重装 |
| 有 CUDA 版本但 `is_available()` False | 驱动过旧，或被 `CUDA_VISIBLE_DEVICES` 屏蔽 | 升级驱动；检查环境变量 |

实验脚本会在结果里写明具体原因，**不会伪造 GPU 数据**。

### 温度高 / 功耗上不去 / 比教程慢很多

笔记本常见。查：

```bat
nvidia-smi -q -d TEMPERATURE,POWER,CLOCK
```

撞温度墙会降频；用电池不插电也会限功耗。
本项目只在插电、普通室温下测过，**不保证复现同一数字**。

---

## 精度与数值问题

### 图片增强用 FP16 出 NaN / Inf

**别急着归因于"没有 Tensor Core"。** v0.1 就是这么写的，v0.2 复核推翻了：

- 本机 GTX 1660 Ti Max-Q **有** Tensor Core（计算能力 7.5）。
- 权重最大值 4.8157，理论余量 13602 倍，**不是溢出**。
- 把输入或权重各缩小 1/16，非有限值数量**一点没变**（257,223）→ 证明与数值范围无关。
- **关掉 cuDNN**（`torch.backends.cudnn.enabled = False`）后输出完全正常（0 个非有限值，最大差 0.0023）。
- 通道扫描定位边界：输入通道 3 / 32 / 64 正常，**128 / 192 / 256 全坏**。

结论：**cuDNN 的 fp16 卷积内核在本机环境（sm_75 + CUDA 13.0 + cuDNN 9.24）下，
输入通道 ≥128 时算错。** 而且即使算对，fp16 比 fp32 慢 4.7–7.5 倍，**没有使用价值**。

处理：本项目所有实验默认 FP32。不要为了"更快"强行开 fp16。

完整证据：`review/review02_image.json`、`docs/V02_REVIEW.md` 的 R2 段。

### 显存不足（CUDA out of memory）

按顺序试：

1. **降分块**：256 → 192 → 128 → 64。分块越小显存越省，代价是每块可用上下文变少。
2. **降分辨率**：先缩到能塞进去的尺寸，处理完再放大（两次放大不如一次，但能跑通）。
3. **降批次**：训练类减小 batch size。

图片批量处理内置自动降 tile 重试，次数写在 `oom_retries` 里。
**不要把 OOM 当成"实验完成"。**

---

## 各实验的已知阻塞

### 背景去除没有 GPU 加速

本机装的是 `onnxruntime==1.32.0`（CPU 版），可用 provider 只有
`AzureExecutionProvider`、`CPUExecutionProvider`，**没有 CUDA provider**。
这是实测结果，已写进 `exp06_outputs/results.json` 的 `gpu_blocker` 字段。

想开 GPU：改装 `onnxruntime-gpu`，并与 CUDA 12 的 cuDNN 匹配。**本项目未验证这条路。**

### 视频超分很慢、而且会闪

720p 单帧 11.44 秒是真实值（tile=192，显存 875 MiB）。
闪烁是因为逐帧独立处理、**没有时序一致性约束**——这是已知局限，不是 bug。
专业做法需要光流或时序模块，本项目未实现。

### Ollama 启动就崩：`llama-server process has terminated: exit status 5`

本机实测：默认 `cuda_v13` 后端崩溃。先看设备：

```bat
tools\ollama\llama-server.exe --list-devices
```

修复方式（本机验证有效）：

```bat
set OLLAMA_LLM_LIBRARY=cuda_v12
```

推断是 CUDA 13 后端与本机环境不兼容；**这条是排除法结论，未定位到上游 issue**。
纯 CPU 路径可用 `set CUDA_VISIBLE_DEVICES=` 强制走 CPU。

### 0.5B 模型 GPU 和 CPU 速度差不多

TTFT 22.8 ms（GPU）vs 20.1 ms（CPU），248 vs 246 tok/s。这不是配置错误：
模型太小，瓶颈在调度与内存带宽，不在算力。**换更大模型才可能显出差距**，
但 6 GB 显存能跑的上限有限。

### Whisper 在 GPU 上更慢？

先确认你测的是什么。v0.2 的 6 个条件（tiny/base × 8/24/48 秒）里，**GPU 全部更快**，
端到端 1.2–1.9 倍，**编码器 8.7 倍**。

如果你测出 GPU 更慢，按顺序查：

1. **是否含模型加载时间？** 首次 `load_model()` 会把权重搬上显存，算进去就失真。
   本项目把 decode / Mel / H2D / encoder / 端到端分开记。
2. **音频是否短于一帧？** Whisper 固定 30 秒窗口，8 秒和 24 秒音频都是 1 个窗口，
   计算量相同。音频更长才会增加窗口数。
3. **是否只测了一两次？** GPU 首次调用有编译与分配开销，必须预热后再计时。

### Whisper 模型下载失败

首次运行从 Azure 下载（tiny 72 MiB / base 139 MiB）。有残留代理就失败，清空代理变量后重试。

### 7B 模型 LoRA 微调可以吗

**本机不行。** fp16 权重约 14 GB，显存只有 6 GB。
本项目只在玩具规模模型上验证了 LoRA 机制（可训练参数 4.55%）。
真实 7B 需要 QLoRA 4bit 量化或更大显存，**这条未验证**，不要当成可用。

---

## 数据与报告

### `results.json` 里出现 `N/A`

表示该项测不到（没权限、硬件不支持、工具缺失），**并附有原因**。
这是刻意设计：宁可写 `N/A`，也不填一个"看起来合理"的数字。

### 自检失败：`声明 verified 但没有 result_file`

该实验被标成"已实测"但结果文件不存在。要么真的跑一遍，要么把状态改回 `unverified`。
不允许两边不一致——这是自检在设计上要抓的东西。

### 报告里的数字和我跑的不一样

正常。不同机器、不同驱动、不同温度、插不插电都会变。
本项目给的是**一次可复现的实测**，不是标准答案。要看方法学是否一致，见 `REPRODUCE.md`。
