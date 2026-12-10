#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
汇总 P0 三个实验（图片、视频、语音）的真实结果，生成中文科普报告：
- P0_实验报告.html
- P0_实验报告.md

所有数值来自 exp02_results.json / exp03_results.json / exp04_results.json，
不写入任何未测量的数字。逐行代码解释引用的是磁盘上实际脚本的行号。
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent


def load(name: str) -> dict[str, Any]:
    p = BASE_DIR / name
    if not p.exists():
        raise SystemExit(f"缺少 {name}，请先运行对应实验。")
    return json.loads(p.read_text(encoding="utf-8"))


def by_name(records: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next((r for r in records if r.get("name") == name), {})


def val(x: Any, digits: int = 3) -> str:
    if x is None or x == "N/A":
        return "N/A"
    if isinstance(x, (int, float)):
        return f"{x:.{digits}f}"
    return str(x)


def code_line(file: str, line_no: int) -> str:
    lines = (BASE_DIR / file).read_text(encoding="utf-8").splitlines()
    return lines[line_no - 1].strip() if 0 < line_no <= len(lines) else ""


IMAGE_LINES = {
    111: "定义 RRDBNet 的前向传播：输入低清图，输出 4 倍大图。",
    112: "第一个卷积把 3 通道 RGB 变成 64 通道浅层特征。",
    113: "23 个 RRDB 块加尾部卷积是网络主干，负责恢复细节。",
    114: "全局残差：主干输出加回浅层特征，避免信息丢失、让优化更稳定。",
    115: "第一次上采样：最近邻放大 2 倍，再卷积和 LeakyReLU 生成新特征。",
    116: "第二次上采样：再放大 2 倍，累计 4 倍。",
    117: "最后卷积把 64 通道还原成 3 通道 RGB 输出。",
    118: "返回超分结果。",
    193: "读取输入张量形状：批大小、通道、高、宽。",
    194: "从模型读取放大倍数，本机模型 sf=4。",
    195: "如果未指定分块，或图像本身小于分块，就走整图推理分支。",
    196: "整图直接送进模型，最简单也最快。",
    198: "预分配一张 4 倍大的空图，用于拼接各块结果。",
    199: "按行遍历分块。",
    200: "按列遍历分块。",
    201: "计算该块在输入图上的上边界和下边界，向上多取 tile_pad 像素作为上下文。",
    202: "同理计算左右边界。",
    203: "裁出带上下文的输入小块。",
    204: "模型只推理这一小块，显存占用显著降低。",
    205: "算出该块输出中“有效区域”的纵向范围，去掉 padding 对应的部分。",
    206: "算出有效区域的横向范围。",
    207: "把有效区域贴到大图对应位置；因为每块都带上下文，拼接处不会出现接缝。",
    208: "返回完整放大图。",
}

VIDEO_LINES = {
    103: "定义函数：根据编码器、输入、输出、目标高度和线程数构造 ffmpeg 命令。",
    104: "命令列表以 ffmpeg 可执行文件路径开头。",
    105: "-y 覆盖临时输出，-hide_banner 隐藏横幅，-loglevel error 只打印错误。",
    106: "-i 指定输入视频。",
    108: "如果指定了更小的目标高度（如 360p），进入缩放分支。",
    109: "插入 scale 滤镜；-2 表示按 16:9 比例算宽度并保证偶数。",
    110: "去掉音频、限制时长、统一像素格式 yuv420p，保证两个条件可比。",
    111: "如果编码器是 CPU 的 libx264，进入软编码分支。",
    112: "medium 预设、固定 2 Mbps 码率、-threads 6，与 PyTorch CPU 线程数一致。",
    113: "如果编码器是 NVIDIA NVENC，进入硬编码分支。",
    114: "注释说明 NVENC 没有线程参数（由硬件固定功能单元完成）。",
    115: "p4 预设、固定 2 Mbps 码率；不使用 -threads。",
    117: "其他编码器不支持，直接报错，避免静默用错配置。",
    118: "把输出文件路径追加为最后一个参数。",
    119: "返回完整命令列表，交给 subprocess 执行。",
    124: "初始化 PSNR/SSIM 结果为 N/A，避免失败时编造数字。",
    125: "360p 条件需要先把参考源缩放到 360p，才能和 360p 输出逐帧比较。",
    126: "依次计算 PSNR 和 SSIM 两个指标。",
    127: "PSNR 从 ffmpeg 输出的 average: 字段解析。",
    128: "SSIM 从 All: 字段解析。",
    133: "用 filter_complex 把输出视频和参考视频接进同一个滤镜。",
    135: "用正则从 ffmpeg 日志中抓取指标数值。",
    138: "把字符串转成浮点数，保留 4 位。",
    140: "解析失败就记录 N/A 及异常类型，不伪造结果。",
}

SPEECH_LINES = {
    122: "定义单条件测量函数：给定设备、模型、音频和重复次数，返回真实耗时与识别结果。",
    125: "先建立结果字典，默认状态为 ok。",
    130: "固定识别语言为 zh，避免自动检测引入随机性。",
    131: "temperature=0 表示贪心解码，结果可复现。",
    134: "把字符串设备名转成 torch.device。",
    136: "预热循环：正式计时前先跑一次，不计入统计。",
    137: "调用 Whisper 转写；GPU 用 fp16，CPU 用 fp32。",
    138: "如果是 CUDA 设备，进入同步与显存统计准备。",
    139: "同步，确保预热任务已经完成。",
    140: "重置显存峰值统计，之后的峰值只统计本次正式测试。",
    141: "清空缓存分配器，避免上一次测试残留。",
    143: "建立遥测样本列表和停止信号。",
    146: "定义采样函数：每 0.25 秒读一次温度/利用率/功耗。",
    151: "启动采样线程，让它和推理并行运行。",
    155: "正式计时循环，重复 repeats 次。",
    156: "CUDA 计时前先同步。",
    158: "用高精度计时器记录开始时间。",
    159: "核心操作：Whisper 转写整段 16kHz 音频。",
    160: "CUDA 计时后再次同步，确保真的算完。",
    162: "记录结束时间。",
    163: "把单次耗时加入列表。",
    168: "记录预热和重复次数，保证可复现。",
    170: "保存每次的原始耗时，而不是只给平均值。",
    171: "计算平均耗时。",
    172: "计算标准差，反映波动。",
    173: "保存识别文本。",
    174: "与已知参考文本计算字错误率 CER。",
    175: "记录分段数量（SRT 字幕的条数）。",
    176: "保存 TXT 文件。",
    178: "保存 SRT 字幕文件。",
    183: "读取 GPU 显存峰值。",
    188: "汇总遥测采样中的最大值。",
    192: "明确记录计时范围：只含推理，不含模型加载和音频解码。",
}


def line_table(file: str, mapping: dict[int, str]) -> str:
    rows = []
    for n, explain in mapping.items():
        code = html.escape(code_line(file, n)) or "&nbsp;"
        rows.append(f"<tr><td class='num'>{n}</td><td><code>{code}</code></td><td>{html.escape(explain)}</td></tr>")
    return "".join(rows)


def md_line_table(file: str, mapping: dict[int, str]) -> list[str]:
    out = ["| 行号 | 代码 | 通俗解释 |", "|---:|---|---|"]
    for n, explain in mapping.items():
        code = code_line(file, n).replace("|", "\\|")
        out.append(f"| {n} | `{code}` | {explain} |")
    return out


def build_markdown() -> str:
    i2 = load("exp02_results.json")
    i3 = load("exp03_results.json")
    i4 = load("exp04_results.json")
    img = {r["name"]: r for r in i2["conditions"]}
    vid = {r["name"]: r for r in i3["conditions"]}
    spo = {r["name"]: r for r in i4["conditions"]}

    img_speed = img["cpu_fp32"]["mean_sec"] / img["gpu_fp32"]["mean_sec"]
    vid_speed = vid["cpu_x264_720p"]["mean_sec"] / vid["gpu_nvenc_720p"]["mean_sec"]
    speech_ratio = spo["gpu"]["mean_sec"] / spo["cpu"]["mean_sec"]

    o: list[str] = []
    o.append("# GPU Lab P0 实验报告（图片 / 视频 / 语音）\n")
    o.append("> 本报告所有数值均来自本机真实运行，数据文件：`exp02_results.json`、`exp03_results.json`、`exp04_results.json`。\n")
    o.append("> 原有实验 01（矩阵乘法）的 `benchmark.py`、`results.json`、`results.csv` 与报告已复核，未改动。\n")

    o.append("## 0. 环境核验\n")
    o.append(f"- Python {i2['environment']['python_version']}，PyTorch {i2['environment']['torch_version']}，CUDA {i2['environment']['torch_cuda_version']}")
    o.append(f"- GPU：{i2['environment']['gpu']['name']}，{i2['environment']['gpu']['vram_gib']} GiB，计算能力 {i2['environment']['gpu']['compute_capability']}")
    o.append(f"- CPU 线程数：{i2['environment']['cpu_threads']}；TF32 关闭")
    o.append(f"- 隔离环境：`gpu_lab/.venv`（`--system-site-packages`，复用已装 PyTorch）")
    o.append(f"- FFmpeg：{i3['encoder_detection']['ffmpeg_version']}；libx264={i3['encoder_detection']['libx264']}，h264_nvenc={i3['encoder_detection']['h264_nvenc']}\n")

    o.append("## 1. 实验 02：AI 图片增强\n")
    o.append(f"模型：{i2['model']['name']}，来源 {i2['model']['source_url']}，大小 {i2['model']['file_size_bytes']} 字节，SHA256 `{i2['model']['sha256']}`。")
    o.append(f"素材：{i2['input']['method']}；高分辨率 {i2['input']['ground_truth_size']}，低清输入 {i2['input']['degraded_size']}。\n")
    o.append("| 条件 | 状态 | 平均耗时(s) | 标准差 | PSNR(dB) | SSIM | 显存峰值(MiB) |")
    o.append("|---|---|---:|---:|---:|---:|---:|")
    for r in i2["conditions"]:
        o.append(f"| {r['name']} | {r['status']} | {val(r.get('mean_sec'))} | {val(r.get('std_sec'),4)} | {val(r.get('psnr_db'))} | {val(r.get('ssim'),5)} | {val(r.get('vram_peak_mib'),1)} |")
    o.append("")
    o.append(f"![图片增强前后对比](exp02_outputs/{i2['comparison_image']})\n")
    o.append(
        f"推导：CPU {img['cpu_fp32']['mean_sec']}s vs GPU FP32 {img['gpu_fp32']['mean_sec']}s，"
        f"加速比 {img_speed:.1f} 倍。两者 PSNR/SSIM 完全相同，说明结果一致。"
        f"GPU FP16 耗时 {val(img['gpu_fp16'].get('mean_sec'))}s，但输出含 NaN/Inf，画质指标记为 N/A；"
        f"本机 GTX 1660 Ti 无 Tensor Core，FP16 并未带来速度收益，反而数值溢出。"
        f"GPU FP32 显存峰值 {img['gpu_fp32']['vram_peak_mib']} MiB，远低于 6 GiB 显存。\n"
    )
    o.append("### 逐行代码讲解（图片推理核心）\n")
    o.extend(md_line_table("exp02_image_enhance.py", IMAGE_LINES))
    o.append("")

    o.append("## 2. 实验 03：视频编码（CPU x264 vs NVIDIA NVENC）\n")
    o.append(f"公平性：{i3['settings']['fairness_note']}；源视频 {i3['environment']['source_video']['resolution']} / {i3['environment']['source_video']['fps']}fps / {i3['environment']['source_video']['duration_sec']}s，程序生成。\n")
    o.append("| 条件 | 分辨率 | 平均耗时(s) | 输出(MiB) | PSNR(dB) | SSIM | GPU 功耗采样 |")
    o.append("|---|---|---:|---:|---:|---:|---|")
    for r in i3["conditions"]:
        q = r.get("quality_vs_source", {})
        t = r.get("telemetry_peak", {})
        o.append(f"| {r['name']} | {r.get('resolution')} | {val(r.get('mean_sec'))} | {val(r.get('output_mib'),2)} | {val(q.get('psnr_db'))} | {val(q.get('ssim'),4)} | {t.get('power_W','N/A')} |")
    o.append("")
    o.append(
        f"推导：720p 下 x264 {vid['cpu_x264_720p']['mean_sec']}s，NVENC {vid['gpu_nvenc_720p']['mean_sec']}s，"
        f"加速 {vid_speed:.2f} 倍；但 NVENC 输出体积更大（{vid['gpu_nvenc_720p']['output_mib']} vs {vid['cpu_x264_720p']['output_mib']} MiB），"
        f"PSNR 略低（{vid['gpu_nvenc_720p']['quality_vs_source']['psnr_db']} vs {vid['cpu_x264_720p']['quality_vs_source']['psnr_db']} dB）。"
        "固定码率下，硬件编码用速度换了一点压缩效率，这是真实权衡，不是 bug。\n"
    )
    o.append("### 逐行代码讲解（命令构造与画质测量）\n")
    o.extend(md_line_table("exp03_video_encode.py", VIDEO_LINES))
    o.append("")

    o.append("## 3. 实验 04：Whisper 中文语音转文字\n")
    o.append(f"模型：tiny（{i4['model']['file_size_bytes']} 字节），来源 {i4['model']['source_url']}；加载耗时 {i4['model']['load_sec']}s（{i4['model'].get('load_sec_note','含首次下载')}）。")
    o.append(f"音频：{i4['environment']['audio']['duration_sec']}s，16kHz，{i4['environment']['audio']['source']}。\n")
    o.append("| 条件 | 平均耗时(s) | CER | 显存峰值(MiB) | 识别文本 |")
    o.append("|---|---:|---:|---:|---|")
    for r in i4["conditions"]:
        o.append(f"| {r['name']} | {val(r.get('mean_sec'))} | {val(r.get('cer'),4)} | {val(r.get('vram_peak_mib'),1)} | {r.get('transcript','')} |")
    o.append("")
    o.append(
        f"推导：tiny 模型太小，CPU {spo['cpu']['mean_sec']}s、GPU {spo['gpu']['mean_sec']}s，"
        f"GPU 反而慢 {speech_ratio:.2f} 倍。原因是模型计算量不足以摊薄 GPU 内核启动与同步开销。"
        f"两侧 CER 都是 {spo['cpu']['cer']}，识别文本一致；差异主要来自繁简转换与数字格式，"
        "说明“速度不同”不等于“识别结果不同”。\n"
    )
    o.append("### 逐行代码讲解（计时与字幕导出）\n")
    o.extend(md_line_table("exp04_speech_to_text.py", SPEECH_LINES))
    o.append("")

    o.append("## 4. 失败项、局限性与兼容性问题\n")
    o.append("1. GPU FP16 图片增强输出 NaN/Inf，已标记 N/A；未伪造画质指标。")
    o.append("2. GFPGAN 人脸修复未启用：LICENSE 含 DFDNet CC BY-NC-SA 4.0 与 NVIDIA 非商业条款，且 Python 3.13/NumPy2 兼容性未验证。")
    o.append("3. Whisper tiny 的 GPU 耗时高于 CPU；tiny 不是能体现 GPU 优势的负载，base/small 需在更大机器验证。")
    o.append("4. 视频遥测（温度/利用率/功耗）来自 nvidia-smi 0.25s 采样，短任务可能漏掉峰值；非专业功耗计。")
    o.append("5. 本机仅验证 NVIDIA CUDA 路径；AMD / Intel / Apple Silicon 未验证，不作支持声明。")
    o.append("6. edge-tts 为开发期素材生成工具（LGPL-3.0-only AND MIT），不随项目分发，仅测试音频随报告留存。\n")

    o.append("## 5. 许可证核查摘要\n")
    o.append("- Real-ESRGAN 代码：BSD-3-Clause；权重官方 model_zoo 未单独声明，按仓库许可理解，商用前请自行确认。")
    o.append("- GFPGAN：主体 Apache-2.0，但第三方组件含 CC BY-NC-SA 4.0 与 NVIDIA 非商业条款，默认关闭。")
    o.append("- openai-whisper：MIT；edge-tts：LGPL-3.0-only AND MIT（仅开发期使用）；FFmpeg/Gyan 构建：LGPL/GPL，按发行版条款使用。\n")

    return "\n".join(o) + "\n"


def build_html() -> str:
    i2 = load("exp02_results.json")
    i3 = load("exp03_results.json")
    i4 = load("exp04_results.json")
    img = {r["name"]: r for r in i2["conditions"]}
    vid = {r["name"]: r for r in i3["conditions"]}
    spo = {r["name"]: r for r in i4["conditions"]}
    img_speed = img["cpu_fp32"]["mean_sec"] / img["gpu_fp32"]["mean_sec"]
    vid_speed = vid["cpu_x264_720p"]["mean_sec"] / vid["gpu_nvenc_720p"]["mean_sec"]
    speech_ratio = spo["gpu"]["mean_sec"] / spo["cpu"]["mean_sec"]

    png = BASE_DIR / i2["comparison_image"]
    img_src = ""
    if png.exists():
        img_src = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")

    def rows_img() -> str:
        return "".join(
            f"<tr><td>{r['name']}</td><td>{r['status']}</td><td>{val(r.get('mean_sec'))}</td>"
            f"<td>{val(r.get('std_sec'),4)}</td><td>{val(r.get('psnr_db'))}</td>"
            f"<td>{val(r.get('ssim'),5)}</td><td>{val(r.get('vram_peak_mib'),1)}</td></tr>"
            for r in i2["conditions"]
        )

    def rows_vid() -> str:
        out = ""
        for r in i3["conditions"]:
            q, t = r.get("quality_vs_source", {}), r.get("telemetry_peak", {})
            out += (
                f"<tr><td>{r['name']}</td><td>{r.get('resolution')}</td><td>{val(r.get('mean_sec'))}</td>"
                f"<td>{val(r.get('output_mib'),2)}</td><td>{val(q.get('psnr_db'))}</td>"
                f"<td>{val(q.get('ssim'),4)}</td><td>{t.get('power_W','N/A')}</td></tr>"
            )
        return out

    def rows_spo() -> str:
        return "".join(
            f"<tr><td>{r['name']}</td><td>{val(r.get('mean_sec'))}</td><td>{val(r.get('cer'),4)}</td>"
            f"<td>{val(r.get('vram_peak_mib'),1)}</td><td>{html.escape(r.get('transcript',''))}</td></tr>"
            for r in i4["conditions"]
        )

    full_codes = ""
    for f in ["exp02_image_enhance.py", "exp03_video_encode.py", "exp04_speech_to_text.py"]:
        txt = html.escape("\n".join(f"{n:4d}  {l}" for n, l in enumerate((BASE_DIR / f).read_text(encoding="utf-8").splitlines(), 1)))
        full_codes += f"<details><summary>{f}（完整源码，带行号）</summary><pre>{txt}</pre></details>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPU Lab P0 实验报告</title>
<style>
  :root {{ --bg:#f7f8fa; --card:#fff; --text:#1f2329; --muted:#646a73; --line:#e5e6eb; --accent:#2563eb; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text); font-family:"Microsoft YaHei","PingFang SC",Arial,sans-serif; line-height:1.75; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:32px 20px 64px; }}
  header {{ background:linear-gradient(135deg,#1e3a8a,#2563eb); color:#fff; border-radius:16px; padding:32px; margin-bottom:24px; }}
  header h1 {{ margin:0 0 8px; font-size:28px; }}
  section {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:24px; margin-bottom:20px; }}
  h2 {{ margin-top:0; font-size:21px; border-left:4px solid var(--accent); padding-left:10px; }}
  table {{ border-collapse:collapse; width:100%; font-size:14px; margin:12px 0; }}
  th,td {{ border:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:top; }}
  th {{ background:#f2f5fa; }}
  td.num {{ width:60px; color:var(--muted); text-align:right; }}
  code {{ background:#f3f4f6; padding:1px 5px; border-radius:4px; font-family:Consolas,monospace; font-size:13px; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:16px; border-radius:10px; overflow-x:auto; font-size:13px; line-height:1.5; }}
  img {{ width:100%; border:1px solid var(--line); border-radius:10px; }}
  .note {{ color:var(--muted); font-size:14px; }}
  details {{ margin-top:12px; }}
  summary {{ cursor:pointer; color:var(--accent); }}
</style>
</head>
<body>
<div class="wrap">
  <header><h1>GPU Lab P0 实验报告</h1><p>图片增强 / 视频编码 / 语音识别 · 全部数据来自本机真实运行</p></header>

  <section>
    <h2>0. 环境核验</h2>
    <p>Python {html.escape(i2['environment']['python_version'])}；PyTorch {html.escape(i2['environment']['torch_version'])}；CUDA {html.escape(str(i2['environment']['torch_cuda_version']))}；CPU 线程 {i2['environment']['cpu_threads']}；TF32 关闭。</p>
    <p>GPU：{html.escape(i2['environment']['gpu']['name'])}，{i2['environment']['gpu']['vram_gib']} GiB，计算能力 {i2['environment']['gpu']['compute_capability']}。</p>
    <p>FFmpeg：{html.escape(i3['encoder_detection']['ffmpeg_version'])}；libx264={i3['encoder_detection']['libx264']}，h264_nvenc={i3['encoder_detection']['h264_nvenc']}。</p>
    <p class="note">原有实验 01 的 benchmark.py / results.json / results.csv 与报告已复核，未改动。</p>
  </section>

  <section>
    <h2>1. 实验 02：AI 图片增强（Real-ESRGAN x4）</h2>
    <p>模型来源：{html.escape(i2['model']['source_url'])}；大小 {i2['model']['file_size_bytes']} 字节；SHA256 <code>{i2['model']['sha256']}</code>。</p>
    <table><thead><tr><th>条件</th><th>状态</th><th>平均(s)</th><th>标准差</th><th>PSNR(dB)</th><th>SSIM</th><th>显存峰值(MiB)</th></tr></thead><tbody>{rows_img()}</tbody></table>
    <img src="{img_src}" alt="图片增强前后对比">
    <p>CPU {img['cpu_fp32']['mean_sec']}s vs GPU FP32 {img['gpu_fp32']['mean_sec']}s，加速 <strong>{img_speed:.1f} 倍</strong>，且画质指标完全一致。GPU FP16 出现 NaN/Inf，记为 N/A；本机无 Tensor Core，FP16 既没加速也不稳定。</p>
    <h3>逐行代码讲解（图片推理核心）</h3>
    <table><thead><tr><th>行号</th><th>代码</th><th>通俗解释</th></tr></thead><tbody>{line_table('exp02_image_enhance.py', IMAGE_LINES)}</tbody></table>
  </section>

  <section>
    <h2>2. 实验 03：视频编码 CPU vs NVENC</h2>
    <p class="note">{html.escape(i3['settings']['fairness_note'])}；源视频程序生成，{i3['environment']['source_video']['duration_sec']} 秒。</p>
    <table><thead><tr><th>条件</th><th>分辨率</th><th>平均(s)</th><th>输出(MiB)</th><th>PSNR(dB)</th><th>SSIM</th><th>功耗采样</th></tr></thead><tbody>{rows_vid()}</tbody></table>
    <p>720p 加速 <strong>{vid_speed:.2f} 倍</strong>；NVENC 输出更大、PSNR 略低，这是固定码率下硬件编码与软件编码的真实质量差异。</p>
    <h3>逐行代码讲解（命令构造与画质测量）</h3>
    <table><thead><tr><th>行号</th><th>代码</th><th>通俗解释</th></tr></thead><tbody>{line_table('exp03_video_encode.py', VIDEO_LINES)}</tbody></table>
  </section>

  <section>
    <h2>3. 实验 04：Whisper 中文语音识别</h2>
    <p>tiny 模型 {i4['model']['file_size_bytes']} 字节；加载 {i4['model']['load_sec']}s（{html.escape(i4['model'].get('load_sec_note','含首次下载'))}）。音频 {i4['environment']['audio']['duration_sec']}s，程序生成。</p>
    <table><thead><tr><th>条件</th><th>平均(s)</th><th>CER</th><th>显存峰值(MiB)</th><th>识别文本</th></tr></thead><tbody>{rows_spo()}</tbody></table>
    <p>GPU 反而慢 <strong>{speech_ratio:.2f} 倍</strong>：tiny 负载太小，内核启动开销占主导；两侧识别文本一致，说明速度差异不等于结果差异。视频抽音频→TXT/SRT 字幕流程已跑通。</p>
    <h3>逐行代码讲解（计时与字幕导出）</h3>
    <table><thead><tr><th>行号</th><th>代码</th><th>通俗解释</th></tr></thead><tbody>{line_table('exp04_speech_to_text.py', SPEECH_LINES)}</tbody></table>
  </section>

  <section>
    <h2>4. 失败项、局限性与许可证</h2>
    <ol>
      <li>GPU FP16 图片增强输出 NaN/Inf，画质指标记为 N/A，未伪造。</li>
      <li>GFPGAN 人脸修复未启用：许可含 DFDNet CC BY-NC-SA 4.0 与 NVIDIA 非商业条款，且 Python 3.13/NumPy2 兼容性未验证。</li>
      <li>Whisper tiny 的 GPU 耗时高于 CPU；更大模型未在本轮验证。</li>
      <li>视频遥测为 nvidia-smi 0.25s 采样，短任务可能漏峰值；非专业功耗计。</li>
      <li>仅验证 NVIDIA CUDA 路径；AMD / Intel / Apple Silicon 未验证，不作支持声明。</li>
      <li>Real-ESRGAN 代码 BSD-3-Clause；权重未单独声明许可，商用前自行确认。openai-whisper MIT；edge-tts LGPL-3.0-only AND MIT（仅开发期生成素材，不随项目分发）。</li>
    </ol>
    {full_codes}
  </section>
</div>
</body>
</html>
"""


def main() -> None:
    md = BASE_DIR / "P0_实验报告.md"
    ht = BASE_DIR / "P0_实验报告.html"
    md.write_text(build_markdown(), encoding="utf-8")
    ht.write_text(build_html(), encoding="utf-8")
    print(f"已生成：{md}")
    print(f"已生成：{ht}")


if __name__ == "__main__":
    main()
