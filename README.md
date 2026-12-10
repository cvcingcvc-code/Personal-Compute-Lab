# Personal-Compute-Lab · 个人算力探索实验室

**一个用真实本地实验回答「我这台电脑的算力到底能干什么」的个人项目。**

所有数字都来自本机实测，跑不动的地方写明阻塞原因，不做任何虚构跑分。

| 项目 | 内容 |
|---|---|
| 版本 | **v0.2.1**（阶段性结项） |
| 平台 | Windows 11 · Python 3.13.14 · PyTorch 2.14.1+cu130 |
| 硬件 | Intel i7-9750H · NVIDIA GTX 1660 Ti Max-Q 6 GB · 7.8 GB RAM |
| 实验数 | 16 个，全部在本机真实运行 |
| 自检 | 32 项，`start_windows.bat test` 可跑，无需 GPU |
| 许可证 | 代码 MIT；第三方组件与模型见 `THIRD_PARTY_LICENSES.md` |

---

## 一、项目简介

本项目是一套**可以自己动手跑通**的本地算力实验集，同时具备三种用途：

1. **AI 科普教材** —— 用可复现的实验解释 CPU、GPU、CUDA、显存、推理加速之间的关系，而不是只给结论。
2. **硬件实验平台** —— 同一份脚本换台机器即可重测，用来判断「别人的跑分在你这里是否成立」。
3. **实际生产工具** —— 批量图片处理、AI 抠图、视频超分、语音转写、本地大模型推理都能直接用于真实文件。

包含三块内容：

- **16 个实验**（矩阵乘法、图片超分、视频编码、语音识别、批量图像、抠图、视频超分、Ollama 推理、显存模型、数据传输、自动求导、MNIST、SHA-256/PoW、成本核算、文生图、LoRA）
- **一份独立复核**（`docs/V02_REVIEW.md`）—— 用对照实验推翻了本项目 v0.1 的三处错误结论
- **一个中文本地工作台**（`workbench/`）—— 只监听 `127.0.0.1`，可看硬件遥测、选实验、传素材、跑任务、取消、看前后对比

## 二、项目初心

> 我们每天都在使用 AI，却很少真正了解自己的电脑拥有多少算力，以及这些算力究竟能够做什么。
>
> 我创建这个项目，是为了通过真实的本地实验，探索个人消费级电脑的计算能力，理解 CPU、GPU、CUDA、AI 推理、图像处理及硬件加速之间的关系。
>
> 与其只学习理论，不如亲自动手验证。希望通过记录自己的学习过程，也能帮助其他对 AI 和计算机算力感兴趣的朋友。
>
> 保持好奇，动手验证，以教代学。

## 三、真实硬件环境

下表是本机实测环境，**所有数据均在此环境产生**：

| 项 | 实测值 |
|---|---|
| 操作系统 | Windows 11（10.0.26300） |
| Python | 3.13.14 |
| PyTorch / CUDA / cuDNN | 2.14.1+cu130 / 13.0 / 9.24 |
| GPU | NVIDIA GeForce GTX 1660 Ti with Max-Q Design |
| 显存 | 6144 MiB |
| 计算能力 | **7.5**（Turing，24 SM，**具备 Tensor Core**） |
| 驱动 | 581.80 |
| CPU | Intel Core i7-9750H @ 2.60 GHz（6 核 12 线程） |
| 系统内存 | 7.8 GB（可用常低于 1 GB，这是真实约束） |
| FFmpeg | 8.1.1 full build（`libx264` 与 `h264_nvenc` 均可用） |

> AMD / Intel / Apple Silicon **完全未验证**，本项目不对其作任何支持声明。详见 `docs/HARDWARE_MATRIX.md`。

## 四、CPU 与 GPU 的作用

用一句实测结论概括：**GPU 不是「更快的 CPU」，而是「擅长吞吐、不擅长小任务」的处理器。**

| 维度 | CPU（i7-9750H） | GPU（GTX 1660 Ti） |
|---|---|---|
| 适合的任务 | 串行逻辑、数据加载、文件读写、调度 | 大规模并行数值计算（矩阵乘、卷积） |
| 本机实测算力 | 282.7 GFLOPS（4096³ 矩阵乘） | 2223.4 GFLOPS（同一算子） |
| 单次发令开销 | 可忽略 | **约 41 µs**（固定成本） |
| 显存/内存 | 与系统内存共享，容量大 | 6 GB 独立显存，容量小且需显式搬运 |
| 小任务表现 | 更快（N=128 时 CPU 18 µs vs GPU 74 µs） | 被发令开销拖累 |

具体机制：

1. **并行度差异** —— GPU 有 24 个 SM、数千个 CUDA 核心，一次能同时算上万个元素；CPU 只有 6 核 12 线程。
2. **发令开销** —— 每次把任务交给 GPU 都要经过驱动排队，实测约 **41 µs**。任务本身只要几微秒时，这个开销就是纯亏。
3. **数据搬运成本** —— 数据要先从内存拷到显存，实测 PCIe 带宽 **5.3–6.0 GB/s**。搬 256 MiB 约需 43 ms，相当于 7.9 次 2048³ 矩阵乘的耗时。
4. **显存是硬上限** —— 模型和中间结果都必须塞进 6 GB，超了就 OOM，只能分块或换小模型。
5. **数值精度有坑** —— 本机 FP16 卷积在 cuDNN 下会算错（详见第九节的局限说明），「用 FP16 更快」这句话在这里并不成立。

## 五、已完成的算力实验

16 个实验，全部在本机真实运行，产物与原始数据均已保留在仓库中。

| 编号 | 实验 | 脚本 | 真实结论摘要 |
|---|---|---|---|
| 01 | CPU/GPU 矩阵乘法 | `benchmark.py` | N=4096 时 GPU 快 7.87 倍（单次计时）/ 7.42 倍（批量摊薄）；N≤256 时 CPU 更快 |
| 02 | AI 图片超分修复（Real-ESRGAN） | `exp02_image_enhance.py` | CPU 29.19 s vs GPU 0.647 s（45.1×）；FP16 在本机产出 NaN |
| 03 | 视频编码 CPU vs NVENC | `exp03_video_encode.py` | 720p 2.665 s → 0.892 s（2.99×），同码率画质略低 |
| 04 | 语音转文字（Whisper） | `exp04_speech_to_text.py` | tiny 模型 CER 0.333（合成语音），导出 TXT/SRT |
| 05 | 图片批量处理 | `modules/image_batch/batch_pipeline.py` | GPU 61.18 张/分（均 980.8 ms/张）；同图 CPU 慢 17.1× |
| 06 | AI 背景去除 | `modules/bg_remove/remove_bg.py` | U-2-Net 0.63 s/张，软边像素占 0.98%；GrabCut 为硬边 |
| 07 | 视频超分辨率（分块） | `modules/video_sr/video_sr.py` | 720p 单帧 11.44 s，显存 875 MiB（tile=192），输出 2560×1440 |
| 08 | Ollama 本地推理 | `modules/ollama/ollama_probe.py` | TTFT 22.8 ms、248 tok/s、显存 461 MiB（0.5B 模型） |
| 09 | 张量规模与显存 | `modules/training/tensor_vram.py` | 实测显存与「元素数×字节数」完全吻合；训练显存 = 参数 × 4.13 |
| 10 | 数据传输成本 | `modules/training/transfer_cost.py` | H2D 5.3–6.0 GB/s；搬 256 MiB ≈ 7.9 次 2048³ 矩阵乘 |
| 11 | 自动求导与梯度下降 | `modules/training/autograd_lab.py` | 解析导数与 autograd 完全一致；lr=1.05 发散 |
| 12 | MNIST 神经网络训练 | `modules/training/mnist_train.py` | GPU 35.4 s / CPU 56.1 s，验证准确率 98.4% |
| 13 | SHA-256 与工作量证明 | `modules/hash/pow_lab.py` | 哈希吞吐 270–352 MiB/s，PoW 约 0.61 MH/s；不连矿池、不碰钱包 |
| 14 | 算力成本计算器 | `modules/cost/cost_model.py` | 1000 张图成本 208.61 元，其中人工假设占绝大部分 |
| 15 | 文生图（tiny-sd） | `modules/sd/sd_probe.py` | 8 步 8.14 s，显存 1385.8 MiB |
| 16 | LoRA 微调可行性 | `modules/training/lora_check.py` | 可训练参数 4.55%；显存 43.0 vs 53.7 MiB；每步快 2.4× |

> 编号 01–04 为 v0.1 完成的实验，脚本与原始数据**保持原样未重构**；编号 05–16 为 v0.2 新增。

## 六、CPU/GPU 性能对比

同一台机器、同一份数据、同一套计时方式（含预热与多次重复），汇总如下：

| 任务 | CPU | GPU | GPU 加速比 | 备注 |
|---|---:|---:|---:|---|
| 4096³ 矩阵乘（单次计时） | 486.205 ms | 61.814 ms | **7.87×** | `results.json` 原始均值 |
| 4096³ 矩阵乘（批量摊薄法） | 440.2 ms | 59.3 ms | **7.42×** | 复核重测，扣掉发令与同步开销 |
| 128³ 矩阵乘 | 0.018 ms | 0.074 ms | **0.24×**（GPU 更慢） | 任务比 41 µs 发令开销还小 |
| Real-ESRGAN 超分 360×270→4× | 29.19 s | 0.647 s | **45.1×** | 计算密集，GPU 优势最大 |
| 批量图像流水线（单张） | 4281.6 ms | 251.0 ms | **17.1×** | 含预处理与编码 |
| 视频编码 720p | 2.665 s | 0.892 s | **2.99×** | CPU 画质略优（同码率） |
| MNIST 1 epoch（纯计算） | 11.19 s | 1.88 s | **5.95×** | 数据预置于显存 |
| MNIST 1 epoch（真实训练 nw=0） | 34.93 s | 27.21 s | **1.28×** | GPU 有 93.1% 时间在等数据 |
| MNIST 1 epoch（各自最优配置） | 34.93 s | 14.17 s | **2.47×** | GPU 需 `num_workers=4` |
| Whisper base 转录 24 s 音频 | 2.911 s | 1.857 s | **1.57×** | 编码器快 8.7×，解码器串行拖累端到端 |
| Ollama qwen2.5:0.5b 首 Token | 20.1 ms | 22.8 ms | **≈1.0×** | 0.5B 太小，GPU 无优势 |

**这张表最想传达的一件事**：加速比不是显卡的固有属性，而是「任务规模 × 数据布局 × 模型结构」共同决定的。同一个 6 GB 显卡，在超分上是 45 倍，在小矩阵上是 0.24 倍。

## 七、AI 图像及视频处理实验中实际完成的部分

只列出**真实跑通并保留了产物**的功能。没跑的一律不写。

### 图片

| 功能 | 状态 | 实测 |
|---|---|---|
| 批量增强 / 去噪 / 缩放 / 格式转换（PNG·WebP） | ✅ 已跑通 | GPU 61.18 张/分；OOM 自动减半 tile |
| AI 抠图（rembg + U-2-Net + pymatting alpha matting） | ✅ 已跑通 | 0.633 s / 0.659 s 两张，输出透明 PNG，软边自然 |
| GrabCut 降级抠图（无 AI 依赖） | ✅ 已跑通 | 硬边，适合简单主体 |
| Real-ESRGAN 超分修复（全程/分块） | ✅ 已跑通 | 0.647 s，CPU/GPU 逐像素差异 287/1,048,576 |
| 文生图（segmind/tiny-sd，8 步） | ✅ 已跑通 | 8.14 s，显存 1385.8 MiB |

### 视频

| 功能 | 状态 | 实测 |
|---|---|---|
| CPU x264 vs GPU NVENC 编码对比 | ✅ 已跑通 | 2.665 s → 0.892 s，PSNR/SSIM 均有记录 |
| 视频超分（逐帧 + 分块 tile=192） | ✅ 已跑通 | 11.44 s/帧，显存 875 MiB，720p→2560×1440 |
| 音频轨道抽取 → Whisper 转写 → SRT | ✅ 已跑通 | 端到端链路可用 |

### 明确未完成

| 项 | 原因 |
|---|---|
| ComfyUI 集成 | 未安装，仅做过接口与显存可行性评估，**不宣称可用** |
| 抠图 GPU 加速 | `onnxruntime` 为 CPU-only 构建（providers 只有 `AzureExecutionProvider`/`CPUExecutionProvider`） |
| 视频超分时域一致性 | 逐帧独立推理，无光流/时序约束，快速运动画面会出现闪烁（已在报告中声明） |

## 八、真实工作台截图

以下截图由无头 Chrome 渲染真实运行中的本地工作台得到，画面为真实任务输出，非示意图。

**主界面：AI 背景去除实验，含硬件遥测、原理讲解、实时日志与结果对比**

![工作台主界面](docs/screenshots/workbench_run.png)

**素材上传与参数区：支持上传自有素材，重名自动加序号，不覆盖基线素材**

![素材上传与实验参数](docs/screenshots/workbench_upload.png)

> 截图标题栏显示的是项目内部代号「GPU Lab」，即本项目开发期的旧名称，功能与代码与本仓库一致。

## 九、实验结果及其局限性

### 我们主动纠正了自己 v0.1 的三个错误结论

这是本项目最有价值的部分——**结论被自己的实验推翻并重写**。完整过程见 `docs/V02_REVIEW.md`。

| 原结论（v0.1） | 复核后的结论（v0.2） |
|---|---|
| GPU 在 N=128 时慢 4.11 倍 | 小矩阵上两者同量级，跨进程计时波动 18.9–77.1 µs；GPU 的真实代价是约 **41 µs 发令开销**，不是「算得慢」 |
| CPU 与 GPU 输出「完全一致」 | **不是逐像素一致**：0.0274% 的像素差 1 个色阶，互比 PSNR 88.53 dB，文件哈希不同 |
| FP16 溢出是因为缺少 Tensor Core | 该卡**有** Tensor Core（计算能力 7.5）；根因是 **cuDNN 的 fp16 卷积在输入通道 ≥128 时算错**，关闭 cuDNN 后结果正确 |
| Whisper tiny 在 GPU 上慢 1.34 倍 | 6 个条件下 **GPU 全部更快**；端到端 1.2–1.9×，编码器 8.7×，瓶颈在串行解码器 |

### 已知局限性（照实记录，不做修饰）

1. **样本极窄** —— 单机、单卡、单一软件版本。所有结论只在这套环境成立，换驱动或换卡都可能变。
2. **小任务上 GPU 无优势** —— 任务耗时低于约 41 µs 时，GPU 一定更慢。
3. **FP16 在本机不可用** —— cuDNN fp16 卷积输入通道 ≥128 时产生 NaN/Inf，且比 fp32 慢 4.7–7.5 倍。
4. **MNIST 的 1.6× 不是显卡的锅** —— 拆解后 GPU 有 93.1% 时间在等数据；纯计算其实快 5.95×。
5. **Ollama 默认后端崩溃** —— 默认 `cuda_v13` 后端 `llama-server` 直接退出（exit status 5），必须强制 `OLLAMA_LLM_LIBRARY=cuda_v12`。
6. **0.5B 模型看不出 GPU 收益** —— 模型太小，瓶颈在调度而非计算。
7. **6 GB 显存装不下 7B 微调** —— LoRA 可行性验证用的是小模型；7B 需 QLoRA 量化，本轮未验证。
8. **系统内存只有 7.8 GB** —— 可用常低于 1 GB，加载大模型会失败，这是本机真实约束。
9. **视频超分无时域一致性** —— 逐帧推理，快速运动会闪烁。
10. **成本模型是模拟，不是盈利预测** —— 电价 0.6 元/度、显卡 2000 元 / 6000 小时折旧、人工 0.20833 元/张**均为假设值**；「毛利率 79.14%」是假设收入下的算术结果，**不构成任何收益承诺**。
11. **AMD / Intel / Apple Silicon 未验证** —— 无硬件可测，不作支持声明。
12. **实验 13 不涉及真实挖矿** —— 只做离线 SHA-256 与 PoW 教学，不连矿池、不用钱包。

## 十、项目目录结构

```
Personal-Compute-Lab/
├── README.md / README_EN.md      中文主文档与英文版
├── LICENSE                        MIT（仅覆盖本仓库代码）
├── THIRD_PARTY_LICENSES.md        第三方组件、模型与许可证清单
├── SECURITY.md / SECURITY_REVIEW.md   安全边界与发布前审查记录
├── CHANGELOG.md / CHECKPOINT.md   版本变更与进度快照
├── REPRODUCE.md                   逐实验复现命令
├── TROUBLESHOOTING.md / ROADMAP.md / CONTRIBUTING.md
├── start_windows.bat               一键安装 / 启动 / 测试 / 卸载
├── serve_local.py                  本地报告入口（转交工作台）
├── benchmark.py                    实验 01：互斥的多尺寸矩阵乘基准
├── exp02_image_enhance.py          实验 02：Real-ESRGAN 超分
├── exp03_video_encode.py           实验 03：x264 vs NVENC
├── exp04_speech_to_text.py         实验 04：Whisper 语音转写
├── generate_report.py / generate_p0_report.py
├── lablib/                         共享库：hwinfo（硬件/遥测）、timing（三种计时法）、registry（实验注册表）
├── modules/                        v0.2 新增实验，按能力分类
│   ├── image_batch/                批量增强/去噪/缩放/格式转换 + 测试素材生成
│   ├── bg_remove/                  AI 抠图 + GrabCut 降级
│   ├── video_sr/                   视频超分（分块）
│   ├── ollama/                     本地大模型推理探测
│   ├── sd/                         文生图
│   ├── training/                   显存/传输/自动求导/MNIST/LoRA
│   ├── hash/                       SHA-256 与工作量证明
│   └── cost/                       成本分析
├── review/                         独立复核脚本与原始复核数据
├── workbench/                      中文工作台（server.py + index.html）
├── docs/                           复核报告、概念地图、兼容矩阵、新手教程、截图
├── tests/                          32 项自动化自检
├── requirements/                   按实验拆分的固定版本依赖
└── exp*_outputs/ · results*.json   各实验的真实产物与测量数据
```

**不进版本库的内容**（按需下载或由脚本重新生成）：`.venv/`、`weights/`（模型权重）、`data/`（MNIST 数据集）、`tools/`（Ollama/FFmpeg 二进制）、`exp*_inputs/`（测试素材）、以及其他多媒体产物。

## 十一、基础运行与复现方式

### 环境要求

- Windows 10/11，Python 3.10+（本机实测 3.13.14）
- NVIDIA 显卡 + 驱动（无 GPU 时部分实验会自动退回 CPU，并在结果里标注 `device: cpu`）
- 磁盘：最小安装约 1 GB；装全部实验依赖约 5 GB；另需模型权重约 2.5 GB

### 一键流程

```bat
:: 安装最小依赖集并启动工作台（默认打开 http://127.0.0.1:8765）
start_windows.bat

:: 安装全部实验依赖（图片/抠图/语音/文生图/MNIST）
start_windows.bat install full

:: 只启动工作台
start_windows.bat start

:: 跑 32 项自检（不需要 GPU，约 30 秒）
start_windows.bat test

:: 卸载虚拟环境（会二次确认）
start_windows.bat uninstall
```

工作台只绑定 `127.0.0.1`，**不监听 0.0.0.0，不含任何上传或公网分享功能**，所有素材留在本机。

### 手动安装

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements\torch-cu130.txt
.venv\Scripts\python.exe -m pip install -r requirements\base.txt
.venv\Scripts\python.exe -m pip install -r requirements\exp02.txt   :: 按需
```

### 跑单个实验

```bat
.venv\Scripts\python.exe benchmark.py --sizes 128 256 1024 2048 4096
.venv\Scripts\python.exe modules\image_batch\batch_pipeline.py --input exp05_inputs --device cuda
.venv\Scripts\python.exe modules\training\mnist_train.py --epochs 2 --device both
.venv\Scripts\python.exe modules\cost\cost_model.py --service-price 1.0
```

### 复现说明

- 完整逐实验命令：**`REPRODUCE.md`**
- 依赖分文件固定版本：`requirements/*.txt`
- 模型来源与下载地址：`THIRD_PARTY_LICENSES.md`（**权重不入库，需按链接自行下载**）
- 首次安装已在干净虚拟环境（无 `--system-site-packages`）验证：约 4 分 02 秒，`torch.cuda.is_available()` 为 True，32 项自检全通过

> 复现时请先读 `TROUBLESHOOTING.md`，里面记录了本项目实际踩过的坑（cuDNN fp16 缺陷、Ollama 后端选择、代理环境变量、Windows 下 `num_workers` 反而更慢等）。

## 十二、新手教程入口

**`docs/TUTORIAL.md` —— 零基础操作教程，10 步从装环境到跑出第一个真实结果**，包含每一步该看到什么、看到别的说明什么。

配套概念文档：

- `docs/CONCEPTS.md` —— NumPy / Pandas / PyTorch / CUDA / Tokenizer / Transformers / PEFT 各自解决什么问题、本项目哪里用到
- `docs/HARDWARE_MATRIX.md` —— 硬件兼容性矩阵与显存预算速查（哪些格子是实测、哪些是未验证，一目了然）

## 十三、实验报告入口

⚠️ 报告是**静态 HTML**，GitHub 页面不会直接渲染。请**下载后用浏览器打开**（本项目不部署 GitHub Pages）。

| 报告 | 内容 |
|---|---|
| `实验报告.html` | 实验 01：CPU/GPU 矩阵乘法完整报告与图表 |
| `P0_实验报告.html` | 实验 02/03/04：图片、视频、语音 |
| `V02_验收报告.html` | v0.2 验收：完成项、未验证项、真实数据、发布建议 |
| `V02_复核报告.html` | 独立复核记录：三处结论如何被推翻 |

原始数据可直接查看：`results.json`、`exp02_results.json` … `exp16_outputs/results.json`、`review/*.json`、`exp14_outputs/cost_report.md`。

## 十四、第三方依赖与许可证

**本仓库代码采用 MIT 许可证**（见 `LICENSE`），仅覆盖 `Personal-Compute-Lab` 自身的代码。

**不包含**任何第三方模型权重或可执行程序；这些文件需自行按官方来源下载：

| 组件 / 模型 | 许可证 | 用途 | 是否入库 |
|---|---|---|---|
| PyTorch · NumPy · Matplotlib · Pillow | Apache-2.0 / BSD / Matplotlib License / MIT-CMU | 全部计算 | 依赖，不打包 |
| openai-whisper | MIT | 语音识别 | 依赖，权重自动下载 |
| Real-ESRGAN（代码） | BSD-3-Clause | 网络结构参考（本项目自行实现 RRDBNet） | 仅参考，未复制 |
| RealESRGAN_x4plus.pth（权重） | 官方**未对权重单独声明许可**，按仓库 LICENSE 理解 | 超分模型 | **不入库**（64 MiB） |
| GFPGAN | 主体 Apache-2.0，但含 CC BY-NC-SA 4.0 / NVIDIA 非商业条款 | 人脸修复 | **默认关闭、未启用、不入库** |
| rembg / U-2-Net | MIT / Apache-2.0 | AI 抠图 | 依赖，权重自动下载 |
| segmind/tiny-sd | 按模型卡使用（商用前自查） | 文生图 | 不入库（≈1 GB） |
| Ollama / qwen2.5:0.5b | MIT / Apache-2.0 | 本地推理 | 不入库（1.74 GB） |
| FFmpeg（Gyan full build） | GPLv3+（`--enable-gpl --enable-version3`） | 视频编码 | **不随仓库分发**，需自行安装 |

> **不重新授权任何第三方内容。** 上述组件的著作权归各自作者所有，本项目仅记录其来源与许可条款。
> 完整版本号与备注见 `THIRD_PARTY_LICENSES.md`。若你要商用，请自行确认模型权重与 FFmpeg 构建的许可条件。

## 十五、项目维护状态及免责声明

> 本项目仅为个人学习、算力探索、技术实验及经验分享项目，并非商业级产品。
>
> 所有实验结果仅代表特定硬件、软件环境及测试条件下的实际表现，不代表其他设备的性能。
>
> v0.2.1 为本项目的阶段性结项版本。项目不承诺长期维护、持续更新、依赖升级、跨平台兼容、Bug 修复或技术支持。
>
> 后续出现的 GitHub Actions 警告、普通依赖兼容问题及非安全性报错，不属于本项目的持续维护范围。
>
> 欢迎参考、学习及独立复现实验。

**Project Status: Learning Project / Completed / Not Actively Maintained.**

其他边界：

- 不连矿池、不使用钱包、不执行真实挖矿；不修改电压、不超频、无后台常驻。
- 仓库内测试素材全部由脚本程序化生成或来自 FFmpeg 测试源，**不含任何私人照片、录音或视频**。
- 原始输入只读，输出写入独立目录，不覆盖源文件。
- 已清理本机绝对路径、用户名与设备序列号；结果文件仅保留 GPU 型号、驱动版本等公开硬件信息。
- 若发现安全问题，见 `SECURITY.md` 所述联系方式与处理方式。

---

**目录**：`docs/V02_REVIEW.md`（先看这个，复核记录）· `docs/TUTORIAL.md`（新手教程）· `REPRODUCE.md`（复现命令）· `CHECKPOINT.md`（当前状态）
