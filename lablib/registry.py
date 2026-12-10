# -*- coding: utf-8 -*-
"""实验注册表：工作台、测试、文档都从这里读，避免各处各写一份。

每个实验必须声明：
- id / 标题 / 分类 / 状态（verified 表示本机真实跑过并产出结果文件）
- 入口脚本与允许通过界面传入的参数（白名单，防止任意命令执行）
- 原理讲解（面向零基础）、依赖、许可证、局限

状态值含义：
verified     已在本机真实运行，产物与数据可查
blocked      环境或资源不满足，已记录阻塞原因
unverified   代码已就绪但尚未在本机跑出结果
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent.parent

# 参数声明格式：name / label / type / default / choices / min / max
EXPERIMENTS: list[dict[str, Any]] = [
    {
        "id": "matmul",
        "title": "CPU 与 GPU 矩阵乘法",
        "category": "理解算力",
        "script": "benchmark.py",
        "status": "verified",
        "result_file": "results.json",
        "seconds_hint": "约 40 秒",
        "principle": (
            "矩阵乘法每算出一个数要做 N 次乘加，计算量随 N 的三次方增长。"
            "CPU 有几个到十几个通用核心，GPU 有上千个简化核心。"
            "小矩阵时 GPU 要先花几十微秒发号施令，这笔固定开销比计算本身还大；"
            "矩阵越大，摊到每个元素上的开销越小，GPU 才显出优势。"
        ),
        "deps": "torch（CUDA 版）",
        "license": "PyTorch BSD-3-Clause",
        "params": [
            {"name": "sizes", "label": "矩阵尺寸列表", "type": "str", "default": "128 512 1024 2048 4096"},
            {"name": "repeats", "label": "重复次数", "type": "int", "default": 5, "min": 1, "max": 50},
            {"name": "warmup", "label": "预热次数", "type": "int", "default": 3, "min": 0, "max": 20},
        ],
        "limits": "计时含 Python 调度开销；小尺寸结果跨进程波动较大，请看复核报告 R1。",
    },
    {
        "id": "image_enhance",
        "title": "AI 图片超分修复（单图）",
        "category": "实际生产",
        "script": "exp02_image_enhance.py",
        "status": "verified",
        "result_file": "exp02_results.json",
        "input_dir": "exp02_inputs",
        "seconds_hint": "CPU 约 30 秒 / GPU 约 5 秒（含对照条件）",
        "principle": (
            "Real-ESRGAN 是一个卷积神经网络：它把低清图切成小块，逐块预测"
            "\"放大 4 倍后应该长什么样\"，再把块拼回去。网络里有 23 个残差密集块，"
            "每一块都把前面所有层的特征拼起来用，所以既能看到细节又能保留整体结构。"
            "显卡擅长同时算几百万个乘加，所以同样一张图能快几十倍。"
        ),
        "deps": "torch、Pillow、numpy、matplotlib；权重 RealESRGAN_x4plus.pth（64 MiB）",
        "license": "Real-ESRGAN 代码 BSD-3-Clause；权重未单独声明许可，商用前需自查",
        "params": [
            {"name": "cpu_repeats", "label": "CPU 重复次数", "type": "int", "default": 2, "min": 1, "max": 10},
            {"name": "gpu_repeats", "label": "GPU 重复次数", "type": "int", "default": 5, "min": 1, "max": 20},
            {"name": "tile", "label": "分块尺寸(0=整图)", "type": "int", "default": 0, "min": 0, "max": 1024},
        ],
        "limits": "FP16 在本机 cuDNN 上有缺陷，见复核报告 R2；默认只用 FP32。",
    },
    {
        "id": "video_encode",
        "title": "视频编码：CPU vs NVENC",
        "category": "实际生产",
        "script": "exp03_video_encode.py",
        "status": "verified",
        "result_file": "exp03_results.json",
        "seconds_hint": "约 30 秒",
        "principle": (
            "视频编码就是把每一帧压成更小的数据。CPU 用 libx264 这类软件编码器，"
            "能在同样的码率下多花时间换来更好的画质；NVENC 是显卡里的专用电路，"
            "用固定流程快速出片，速度快但同码率下画质略低。"
            "所以这两者不是谁替代谁，而是\"赶时间\"和\"要画质\"的选择。"
        ),
        "deps": "ffmpeg（需含 libx264 与 h264_nvenc）",
        "license": "FFmpeg 按其构建方式遵循 LGPL/GPL；本项目不随仓库分发二进制",
        "params": [],
        "limits": "功耗与温度是 nvidia-smi 瞬时采样，短任务可能漏掉峰值。",
    },
    {
        "id": "asr",
        "title": "语音转文字（Whisper）",
        "category": "实际生产",
        "script": "exp04_speech_to_text.py",
        "status": "verified",
        "result_file": "exp04_results.json",
        "input_dir": "exp04_inputs",
        "seconds_hint": "约 1 分钟",
        "principle": (
            "Whisper 先把声音变成一张\"频谱图\"，再用编码器读这张图，"
            "最后由解码器一个词一个词地写出文字。注意它是串行的："
            "每写一个词都要等上一步算完，所以显卡的并行优势在这里会被摊薄。"
            "模型越小，串行步骤占比越高，GPU 的收益就越不明显。"
        ),
        "deps": "openai-whisper、torch；模型 tiny/base（72/139 MiB）",
        "license": "whisper MIT；模型权重 MIT（OpenAI 发布）",
        "params": [
            {"name": "model", "label": "模型规模", "type": "choice", "default": "tiny", "choices": ["tiny", "base"]},
        ],
        "limits": "识别质量与音频内容强相关；合成语音上 CER 仅作参考。",
    },
    {
        "id": "image_batch",
        "title": "图片批量处理",
        "category": "实际生产",
        "script": "modules/image_batch/batch_pipeline.py",
        "status": "verified",
        "result_file": "exp05_outputs/results.json",
        "input_dir": "exp05_inputs",
        "seconds_hint": "6 张图约 6 秒（GPU）",
        "principle": (
            "批量处理的关键不是单个算法，而是流水线：读盘 → 解码 → 预处理 →"
            "送进显卡 → 计算 → 取回 → 编码写盘。真正吃时间的是中间的计算和最后的编码，"
            "所以优化顺序应该是先看计算能不能批处理，再看写盘能不能并行。"
        ),
        "deps": "torch、Pillow、opencv-python-headless、numpy；Real-ESRGAN 权重",
        "license": "本项目 MIT；Real-ESRGAN 代码 BSD-3-Clause；OpenCV Apache-2.0",
        "params": [
            {"name": "input", "label": "输入目录", "type": "str", "default": "exp05_inputs"},
            {"name": "ops", "label": "操作链", "type": "choice", "default": "enhance",
             "choices": ["enhance", "denoise,resize", "enhance,resize", "denoise,resize,convert"]},
            {"name": "device", "label": "设备", "type": "choice", "default": "cuda", "choices": ["cuda", "cpu"]},
            {"name": "tile", "label": "分块尺寸", "type": "int", "default": 256, "min": 0, "max": 1024},
            {"name": "width", "label": "目标宽度(缩放用)", "type": "int", "default": 640, "min": 64, "max": 4096},
            {"name": "format", "label": "输出格式", "type": "choice", "default": "", "choices": ["", "png", "jpeg", "webp"]},
            {"name": "out", "label": "输出目录", "type": "str", "default": "exp05_outputs"},
        ],
        "limits": "首张图包含模型首次调用开销；输出默认不覆盖原图。",
    },
    {
        "id": "bg_remove",
        "title": "AI 背景去除",
        "category": "实际生产",
        "script": "modules/bg_remove/remove_bg.py",
        "status": "verified",
        "result_file": "exp06_outputs/results.json",
        "input_dir": "exp06_inputs",
        "seconds_hint": "2 张图约 4 秒",
        "principle": (
            "U-2-Net 会给每个像素打一个 0~1 的分数：这个像素有多像\"主体\"。"
            "拿到这张分数图后，再用 Alpha 抠图把分数变成透明度，"
            "边缘就会带上半透明过渡，而不是锯齿状硬边。"
            "整个过程是卷积神经网络推理，不依赖人工画选区。"
        ),
        "deps": "rembg、onnxruntime、pymatting、Pillow；u2net.onnx（176 MiB）",
        "license": "rembg MIT；U-2-Net Apache-2.0；pymatting MIT",
        "params": [
            {"name": "mode", "label": "模式", "type": "choice", "default": "ai", "choices": ["ai", "grabcut", "both"]},
            {"name": "input", "label": "输入目录", "type": "str", "default": "exp06_inputs"},
        ],
        "limits": "onnxruntime 为 CPU 版，GPU 路径未验证；GrabCut 只适合高对比简单主体。",
    },
    {
        "id": "video_sr",
        "title": "视频超分辨率（分块）",
        "category": "实际生产",
        "script": "modules/video_sr/video_sr.py",
        "status": "verified",
        "result_file": "exp07_outputs/results.json",
        "input_dir": "exp03_inputs",
        "seconds_hint": "视帧数而定",
        "principle": (
            "视频超分就是把每一帧当图片放大，再用 ffmpeg 重新编码。"
            "难点在显存：一帧 1080p 放大 4 倍要占很多显存，所以必须分块；"
            "另外相邻帧独立处理会出现闪烁，专业做法会加入时序一致性约束。"
        ),
        "deps": "ffmpeg、torch、Real-ESRGAN 权重",
        "license": "同上",
        "params": [
            {"name": "input", "label": "输入视频", "type": "str", "default": "exp03_inputs"},
            {"name": "max_frames", "label": "最多帧数", "type": "int", "default": 10, "min": 1, "max": 300},
            {"name": "scale", "label": "放大倍数", "type": "choice", "default": "2", "choices": ["2", "4"]},
            {"name": "device", "label": "设备", "type": "choice", "default": "cuda", "choices": ["cuda", "cpu"]},
        ],
        "limits": "不含时序一致性处理；音轨原样复制。",
    },
    {
        "id": "ollama",
        "title": "本地大模型推理（Ollama）",
        "category": "实际生产",
        "script": "modules/ollama/ollama_probe.py",
        "status": "verified",
        "result_file": "exp08_outputs/results.json",
        "seconds_hint": "视模型而定",
        "principle": (
            "大模型生成文字是一个词一个词算的。首 Token 延迟取决于要把多长的"
            "提示词读一遍（prefill），之后的生成速度取决于每算一个词要搬运多少权重。"
            "模型越大，权重搬运越慢，所以小显卡要用量化过的小模型。"
        ),
        "deps": "Ollama（未安装）+ 一个 1~2B 量化模型",
        "license": "Ollama MIT；各个模型许可不同，需逐个核对",
        "params": [
            {"name": "model", "label": "模型", "type": "str", "default": "qwen2.5:0.5b"},
            {"name": "runs", "label": "重复次数", "type": "int", "default": 3, "min": 1, "max": 10},
        ],
        "limits": "默认 cuda_v13 后端在本机启动即崩溃，需设 OLLAMA_LLM_LIBRARY=cuda_v12；0.5B 模型上 CPU 与 GPU 生成速度几乎相同。",
    },
    {
        "id": "sd",
        "title": "Stable Diffusion 文生图",
        "category": "实际生产",
        "script": "modules/sd/sd_probe.py",
        "status": "verified",
        "result_file": "exp15_outputs/results.json",
        "seconds_hint": "首次含下载约 2 分钟，之后 8 步约 8 秒",
        "principle": (
            "扩散模型学的是「去噪」：训练时把清晰图一步步加噪，让网络学会预测噪声；"
            "生成时从纯随机噪声出发，一步步减掉预测的噪声，图就浮现出来。"
            "文字通过文本编码器变成向量，以交叉注意力的方式注入网络，所以提示词能控制画面。"
            "本机用蒸馏版 tiny-sd（UNet 只有 4 个 block）在 6 GB 显存上实测可跑。"
        ),
        "deps": "diffusers、transformers、accelerate、safetensors；segmind/tiny-sd 权重（约 1 GB）",
        "license": "diffusers Apache-2.0；tiny-sd 模型卡需按其许可使用（商用前自查）",
        "params": [
            {"name": "repo", "label": "模型仓库", "type": "str", "default": "segmind/tiny-sd"},
            {"name": "steps", "label": "采样步数", "type": "int", "default": 8, "min": 2, "max": 30},
            {"name": "size", "label": "边长", "type": "int", "default": 384, "min": 256, "max": 512},
        ],
        "limits": "ComfyUI 未安装，仅做接口可行性判断；生成质量为主观判断，不做客观评分。",
    },
    {
        "id": "tensor_vram",
        "title": "张量规模与显存",
        "category": "模型训练",
        "script": "modules/training/tensor_vram.py",
        "status": "verified",
        "result_file": "exp09_outputs/results.json",
        "seconds_hint": "约 20 秒",
        "principle": (
            "一个 float32 张量的显存 = 元素个数 × 4 字节。"
            "训练时还要额外存梯度（同样大小）和优化器状态（Adam 要 2 份），"
            "所以\"模型 1 GB\"在训练时可能要 4 GB 以上。"
        ),
        "deps": "torch",
        "license": "PyTorch BSD-3-Clause",
        "params": [],
        "limits": "只测分配量，不含显存碎片。",
    },
    {
        "id": "transfer",
        "title": "CPU/GPU 数据传输成本",
        "category": "模型训练",
        "script": "modules/training/transfer_cost.py",
        "status": "verified",
        "result_file": "exp10_outputs/results.json",
        "seconds_hint": "约 20 秒",
        "principle": (
            "内存和显存是两块独立的存储，数据要过 PCIe 总线。"
            "总线带宽有限，所以搬数据的耗时可能比计算还长——这就是"
            "\"先把数据搬到显卡，再一次性算很多次\"的原因。"
        ),
        "deps": "torch",
        "license": "PyTorch BSD-3-Clause",
        "params": [],
        "limits": "笔记本 PCIe 通道数会影响结果。",
    },
    {
        "id": "autograd",
        "title": "自动求导与梯度下降",
        "category": "模型训练",
        "script": "modules/training/autograd_lab.py",
        "status": "verified",
        "result_file": "exp11_outputs/results.json",
        "seconds_hint": "约 10 秒",
        "principle": (
            "PyTorch 会记录每个运算，反向传播时按链式法则从后往前算梯度。"
            "有了梯度就知道\"参数往哪个方向改能让误差变小\"，"
            "沿着梯度反方向走一小步，就是一次梯度下降。"
        ),
        "deps": "torch、matplotlib",
        "license": "PyTorch BSD-3-Clause",
        "params": [],
        "limits": "演示用一维二次函数，不代表真实网络。",
    },
    {
        "id": "mnist",
        "title": "MNIST 手写数字训练",
        "category": "模型训练",
        "script": "modules/training/mnist_train.py",
        "status": "verified",
        "result_file": "exp12_outputs/results.json",
        "seconds_hint": "CPU 约 2 分钟",
        "principle": (
            "训练就是反复做四件事：前向算出预测、算损失、反向算梯度、按梯度改参数。"
            "每轮看完所有样本叫一个 epoch。准确率上升、损失下降，说明模型在学。"
            "如果训练集准确率一直涨、验证集不涨，就是过拟合。"
        ),
        "deps": "torch、torchvision、matplotlib；MNIST 数据集（约 11 MiB）",
        "license": "MNIST 为公开数据集（CC BY-SA 3.0 衍生自 NIST）",
        "params": [
            {"name": "epochs", "label": "训练轮数", "type": "int", "default": 2, "min": 1, "max": 20},
            {"name": "device", "label": "设备", "type": "choice", "default": "cuda", "choices": ["cuda", "cpu"]},
        ],
        "limits": "小网络，准确率不代表工程水平；数据集下载需联网。",
    },
    {
        "id": "hash",
        "title": "SHA-256 与工作量证明",
        "category": "算力经济",
        "script": "modules/hash/pow_lab.py",
        "status": "verified",
        "result_file": "exp13_outputs/results.json",
        "seconds_hint": "约 20 秒",
        "principle": (
            "哈希函数把任意长度的数据压成固定长度的指纹，且无法从指纹反推原文。"
            "工作量证明就是不断改一个随机数，直到指纹满足\"前几位是 0\"这类条件。"
            "只能一个个试，所以算力直接决定出结果的快慢。"
            "本实验只在本地做纯计算，不连矿池、不碰钱包。"
        ),
        "deps": "Python 标准库 hashlib（无需 GPU）",
        "license": "本项目 MIT",
        "params": [
            {"name": "seconds", "label": "运行秒数", "type": "int", "default": 10, "min": 2, "max": 60},
            {"name": "difficulty", "label": "难度（前导零位数）", "type": "int", "default": 4, "min": 1, "max": 6},
        ],
        "limits": "SHA-256 无 GPU 实现，本实验只测 CPU；功耗为瞬时采样。",
    },
    {
        "id": "cost",
        "title": "算力成本计算器",
        "category": "算力经济",
        "script": "modules/cost/cost_model.py",
        "status": "verified",
        "result_file": "exp14_outputs/cost_report.json",
        "seconds_hint": "约 5 秒",
        "principle": (
            "成本 = 电费 + 硬件折旧 + 人工 + 其他。电费 = 功率 × 时间 × 电价。"
            "折旧 = 硬件价格 ÷ 预计使用小时数。把这些填进真实耗时，"
            "就能算出\"处理一张图到底花多少钱\"，再和你的定价比，看是否划算。"
        ),
        "deps": "Python 标准库",
        "license": "本项目 MIT",
        "params": [
            {"name": "price_per_kwh", "label": "电价(元/度)", "type": "str", "default": "0.6"},
            {"name": "gpu_price", "label": "显卡价格(元)", "type": "str", "default": "2000"},
            {"name": "service_price", "label": "对外报价(元/张)", "type": "str", "default": "1.0"},
        ],
        "limits": "收入是模拟，不是承诺；电价与折旧均为用户输入。",
    },
    {
        "id": "lora",
        "title": "LoRA 微调可行性验证",
        "category": "模型训练",
        "script": "modules/training/lora_check.py",
        "status": "verified",
        "result_file": "exp16_outputs/results.json",
        "seconds_hint": "约 20 秒",
        "principle": (
            "全量微调要更新模型里每一个参数，还要为每个参数额外存一份梯度和两份优化器状态，"
            "显存大约是真参数的 4 倍。LoRA 换个思路：原模型完全冻结不动，"
            "在旁边插两个很小的矩阵 A 和 B，只训练这两个。"
            "因为 B 初始化为 0，插进去的瞬间输出与原模型完全一致，训练从零偏移开始。"
            "于是可训练参数能降到几个百分点，显存和每步耗时都跟着降。"
        ),
        "deps": "torch（本项目自建最小实现，不需要 transformers / peft）",
        "license": "本项目 MIT",
        "params": [
            {"name": "rank", "label": "LoRA 秩 r", "type": "int", "default": 8, "min": 1, "max": 64},
            {"name": "steps", "label": "训练步数", "type": "int", "default": 30, "min": 5, "max": 200},
            {"name": "batch", "label": "批大小", "type": "int", "default": 8, "min": 1, "max": 64},
            {"name": "seq", "label": "序列长度", "type": "int", "default": 64, "min": 8, "max": 512},
        ],
        "limits": (
            "只在玩具规模模型（d128/4 层）上验证了机制；真实 7B 模型 fp16 权重约 14 GB，"
            "本机 6 GB 显存放不下，因此 7B 级 LoRA 未验证，需 QLoRA 4bit 或更大显存。"
        ),
    },
]


def all_experiments() -> list[dict[str, Any]]:
    return EXPERIMENTS


def get(exp_id: str) -> dict[str, Any] | None:
    return next((e for e in EXPERIMENTS if e["id"] == exp_id), None)


def script_path(exp_id: str) -> Path | None:
    e = get(exp_id)
    return (BASE / e["script"]) if e else None


def categories() -> list[str]:
    seen: list[str] = []
    for e in EXPERIMENTS:
        if e["category"] not in seen:
            seen.append(e["category"])
    return seen
