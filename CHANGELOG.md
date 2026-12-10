# CHANGELOG

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号用语义化版本。

## [0.2.1] — 2026-12-10

> v0.2 收尾补丁：把验收报告里挂着的"未验证/未完成"逐条清掉，并修掉两份旧文档里
> 已被 v0.2 推翻的说法。没有新增实验结论，只有补测、补文档、补工程。

### 新增：复核 R4（把推断变成测量）

- `review/review04_mnist_dataloader.py`：MNIST 单轮耗时三段拆解
  - `fetch_only`（只走数据管道 + H2D）、`pure_compute`（数据全在显存）、`full`（正常训练）× `num_workers` 0/2/4 × CPU/GPU
  - 结论：GPU 侧一轮里约 **80% 时间不在计算**；纯计算 GPU 比 CPU 快 **3.26×**，默认配置下真实训练只快 **1.63×**（与 v0.1 的 1.6× 对齐）
  - 关键反直觉发现：**Windows 上 `num_workers>0` 反而更慢**（spawn + 跨进程拷贝代价超过解码收益），nw=0 仍是最快；CPU 侧 nw=4 才有效（1.59×）
  - 数据：`review/review04_mnist_dataloader.json`、`.png`

### 新增：注册表补漏

- `lora` 实验正式登记进 `lablib/registry.py`（此前只有 `exp16_outputs/results.json`，工作台点不到）；实验总数 15 → **16**

### 新增：工作台补全（用户明确要求的两个功能）

- `POST /api/upload?exp=<id>`：素材上传。类型白名单（12 种）、单文件 64 MiB 上限、
  文件名净化、**重名自动加序号不覆盖基线素材**、目标目录必须是注册表声明的 `input_dir`
- `GET /api/inputs?exp=<id>`：列出该实验的现有素材（界面显示用）
- `parse_progress()`：从日志识别模型下载进度（tqdm / huggingface_hub / ollama 三种写法）；
  **识别不到返回 None，界面整块隐藏，不编造百分比**
- `workbench/index.html`：新增素材上传区 + 进度条组件
- `lablib/registry.py`：为 5 个接受素材的实验补 `input_dir` 声明

### 新增：安装 / 卸载 / 教程

- `start_windows.bat` 重写为四模式：默认（装最小集+启动）、`install [full]`、`start`、`test`、`uninstall`、`help`
- `serve_local.py` 改为转交 `workbench/server.py`（旧命令仍可用，不再维护第二套静态服务）
- `docs/TUTORIAL.md`：新手操作教程（10 步，从装到跑出第一个真实结果，含判断跑分真伪的四条准则）
- `CONTRIBUTING.md` 按 `modules/` + 注册表流程重写
- `REPRODUCE.md` 补齐 16 个实验的逐条命令与数据文件对照
- `ROADMAP.md` 重写：P1/P2 标为已完成，新增 v0.3 候选（硬件覆盖、时序一致性、结构化进度 API）
- `README_EN.md` 按中文版**对等重写**（16 个实验表、三处修正结论、安装/卸载、许可证表）

### 修订（旧文档里已被推翻的说法）

- `TROUBLESHOOTING.md`：删除"FP16 溢出因缺少 Tensor Core"（改为 cuDNN 缺陷 + 通道边界证据）；
  删除"Whisper tiny 在 GPU 上更慢是正常的"（改为 6 条件下 GPU 全快，并给出"如果你测出更慢"的三步自查）
- `start_windows.bat`：不再只装到 exp04，改为覆盖 v0.2 依赖，并区分最小/全量
- `requirements/v02-all.txt`：`openai-whisper` 改为 `-r exp04.txt` 引用，避免未锁定版本

### 数据（新增）

- `review/review04_mnist_dataloader.json`、`review/review04_mnist_dataloader.png`

### 测试

- 32 项（原 27 项）：新增素材上传拒绝非法类型 / 路径穿越 / 重名不覆盖、进度解析三格式、注册表 `input_dir` 校验、R4 拆解必须是多次采样

### 已知未完成（与 0.2.0 相同，未变）

- ComfyUI 未安装（仅做接口可行性判断）
- 抠图 GPU 加速未验证（onnxruntime 为 CPU 版）
- 7B 级 LoRA 未验证（显存不足，估算已给出）
- AMD / Intel / Apple Silicon 全部未验证

## [0.2.0] — 2026-12-09

### 新增：独立复核（任务一）

- `review/review01_matmul.py`：矩阵乘法计时精度审计（计时器分辨率、空同步、发令开销、CUDA Event vs 墙上时间 vs 批量摊薄、跨进程重复性）
- `review/review01b_thread_effect.py`：验证"CUDA 上下文拖慢 CPU 计时"这一假设（结论：推翻）
- `review/review02_image.py`：Real-ESRGAN 逐像素比对 + FP16 溢出逐层定位 + 通道数扫描
- `review/review03_whisper.py`：Whisper 三档音频长度 × 两种模型规模的阶段拆分
- `docs/V02_REVIEW.md`：修订记录（原结论 → 复核方法 → 实测 → 修订结论）

### 新增：实际生产能力（任务二）

- `modules/image_batch/batch_pipeline.py`：批量超分/去噪/缩放/格式转换，含阶段计时与 OOM 自动降 tile
- `modules/image_batch/make_assets.py`：程序化生成测试素材
- `modules/bg_remove/remove_bg.py`：U-2-Net 抠图输出透明 PNG + GrabCut 降级路径
- `modules/video_sr/video_sr.py`：逐帧分块视频超分
- `modules/ollama/ollama_probe.py`：首 Token 延迟 / 生成速度 / 显存
- `modules/sd/sd_probe.py`：tiny-sd 文生图 + ComfyUI 可行性评估

### 新增：模型训练教学（任务三）

- `modules/training/tensor_vram.py`：张量元素数 × dtype → 显存，训练显存放大倍数
- `modules/training/transfer_cost.py`：H2D/D2H 带宽、pinned 内存、传输 vs 计算等价换算
- `modules/training/autograd_lab.py`：解析导数 vs autograd、学习率扫描、梯度爆炸
- `modules/training/mnist_train.py`：MNIST 训练与 loss/准确率曲线
- `modules/training/lora_check.py`：LoRA 机制验证与显存/可训练参数对比
- `docs/CONCEPTS.md`：NumPy / Pandas / PyTorch / CUDA / Tokenizer / Transformers / PEFT 概念地图

### 新增：算力经济（任务四）

- `modules/hash/pow_lab.py`：SHA-256 吞吐量与工作量证明（纯教学，不连矿池）
- `modules/cost/cost_model.py`：单图/批量/视频/语音/推理成本，电费+折旧+人工，收入模拟

### 新增：统一工作台（任务五）

- `workbench/server.py`：标准库 HTTP 服务，仅绑定 127.0.0.1，任务排队/流式日志/取消/产物浏览
- `workbench/index.html`：浅色中文界面（硬件状态、实验中心、参数表单、原理讲解、实时日志、前后对比、报告下载）
- `lablib/registry.py`：实验注册表，工作台与测试共用同一份声明

### 新增：工程与交付（任务六）

- `lablib/`：`hwinfo`（硬件/遥测）、`timing`（统计与三种计时法）、`registry`
- `docs/screenshots/`：真实界面截图（无头浏览器渲染）
- `docs/HARDWARE_MATRIX.md`：兼容性矩阵与阻塞清单
- `CHANGELOG.md`、`CHECKPOINT.md`
- `tests/` 扩充：注册表一致性、结果文件可解析、无绝对路径、无明文密钥、工作台接口

### 修订（影响旧结论）

- **R1**：删除"GPU 在 N=128 慢 4.11 倍"的定量结论，改为"小矩阵量级相当 + GPU 约 41 µs 固定开销"；补充跨进程波动 18.9–77.1 µs
- **R2**：删除"CPU 与 GPU 输出完全一致"，改为"0.0274% 像素差 1 级，互比 PSNR 88.53 dB"
- **R2**：删除"FP16 溢出因为缺少 Tensor Core"，改为"cuDNN fp16 卷积在输入通道 ≥128 时算错；该卡实际带 Tensor Core"
- **R3**：删除"Whisper tiny 在 GPU 上慢 1.34 倍"，改为"6 个条件下 GPU 全部更快；端到端 1.2–1.9 倍，编码器 8.7 倍"

### 数据（新增，全部实测）

- `exp05_outputs/`、`exp05_outputs_cpu/`、`exp05_outputs_webp/`
- `exp06_outputs/`
- `exp07_outputs/`
- `exp08_outputs/`（含 `results_cpu.json` 与 `comparison.json`）
- `exp09_outputs/` … `exp16_outputs/`（编号见各目录 results.json）
- `review/review01_matmul.json`、`review01b_thread_effect.json`、`review02_image.json`、`review03_whisper.json`

### 已知未完成

- ComfyUI 未安装（仅做接口可行性判断）
- 抠图 GPU 加速未验证（onnxruntime 为 CPU 版）
- 7B 级 LoRA 未验证（显存不足，估算已给出）
- AMD / Intel / Apple Silicon 全部未验证

## [0.1.0] — 2026-12-09

### 新增
- `benchmark.py`：CPU/GPU 矩阵乘法基准（预热、同步、重复、显存统计）
- `exp02_image_enhance.py`：Real-ESRGAN 图片增强 CPU/GPU 对照
- `exp03_video_encode.py`：FFmpeg x264 vs NVENC 对照
- `exp04_speech_to_text.py`：Whisper 语音识别与字幕导出
- `实验报告.md/html`、`P0_实验报告.md/html`
- 开源脚手架：`README`、`LICENSE`、`CONTRIBUTING`、`SECURITY`、`ROADMAP`、`TROUBLESHOOTING`、`REPRODUCE`、`requirements/`、`tests/`
