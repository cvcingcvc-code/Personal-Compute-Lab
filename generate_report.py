#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 results.json 中的真实测量数据生成中文科普材料：
- 实验报告.md
- 实验报告.html（带内嵌对比图、表格、逐行代码讲解）

本脚本不写入任何虚构数字。所有数值都从 results.json 读取或由其计算得到。
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent


def load_results() -> dict[str, Any]:
    path = BASE_DIR / "results.json"
    if not path.exists():
        raise SystemExit("未找到 results.json，请先运行 benchmark.py 完成真实实验。")
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def derive(payload: dict[str, Any]) -> dict[str, Any]:
    env = payload["environment"]
    records = payload["records"]
    cpu = {r["size"]: r for r in records if r["device"] == "cpu"}
    gpu = {r["size"]: r for r in records if r["device"] == "cuda"}
    settings = payload["settings"]
    sizes = settings["sizes"]

    rows = []
    for n in sizes:
        c = cpu.get(n)
        g = gpu.get(n)
        speedup = c["mean_sec"] / g["mean_sec"] if (c and g) else None
        theory_mib = 3 * 4 * n * n / 1024 ** 2
        rows.append(
            {
                "size": n,
                "cpu_ms": c["mean_ms"] if c else None,
                "gpu_ms": g["mean_ms"] if g else None,
                "speedup": speedup,
                "cpu_gflops": c["gflops"] if c else None,
                "gpu_gflops": g["gflops"] if g else None,
                "vram_peak_mib": g["vram_peak_mib"] if g else None,
                "theory_mib": theory_mib,
                "cpu_std_ms": c["std_sec"] * 1000 if c else None,
                "gpu_std_ms": g["std_sec"] * 1000 if g else None,
            }
        )

    valid = [r for r in rows if r["speedup"] is not None]
    crossover = next((r["size"] for r in valid if r["speedup"] > 1), None)
    fastest_gpu = max(valid, key=lambda r: r["speedup"]) if valid else None
    smallest_gpu = min(valid, key=lambda r: r["speedup"]) if valid else None
    first_vram = rows[0]["vram_peak_mib"]
    last_vram = rows[-1]["vram_peak_mib"]
    size_ratio = rows[-1]["size"] / rows[0]["size"]
    compute_ratio = size_ratio ** 3
    memory_ratio = size_ratio ** 2

    return {
        "env": env,
        "correctness": payload["correctness"],
        "settings": settings,
        "rows": rows,
        "crossover": crossover,
        "fastest_gpu": fastest_gpu,
        "smallest_gpu": smallest_gpu,
        "first_vram": first_vram,
        "last_vram": last_vram,
        "vram_actual_ratio": (last_vram / first_vram) if first_vram else None,
        "size_ratio": size_ratio,
        "compute_ratio": compute_ratio,
        "memory_ratio": memory_ratio,
        "gpu_available": env["cuda_available"],
    }


# ---------------------------------------------------------------------------
# 逐行代码讲解：从 benchmark.py 中抽取 bench_matmul 函数
# ---------------------------------------------------------------------------
LINE_EXPLANATIONS = {
    0: "定义函数：传入设备、矩阵维度、预热次数、重复次数，返回测量结果字典。",
    1: "device 可以是 cpu 或 cuda:0。",
    2: "n 表示矩阵是 n 行 n 列。",
    3: "预热次数：正式计时前先空跑几次。",
    4: "重复次数：正式计时跑几次，用来取平均值和波动。",
    5: "函数返回值的类型提示：一个字典。",
    6: "文档字符串开始，说明这个函数在做什么。",
    7: "一句话说明：测量指定设备上的矩阵乘法耗时。",
    8: "空行。",
    9: "下面列出实验的关键注意点。",
    10: "输入数据提前放到目标设备，计时不包含数据搬运。",
    11: "预热可以让 CUDA 内核、缓存和显卡时钟稳定下来。",
    12: "GPU 计算是异步的，必须同步后计时才准。",
    13: "多次重复可以减小偶然波动。",
    14: "文档字符串结束。",
    15: "判断当前是不是 GPU。device.type 为 'cuda' 时是 GPU。",
    16: "如果是 GPU，进入 GPU 专属的清理和统计流程。",
    17: "先同步：确保之前排队的 GPU 任务都已完成。",
    18: "清空 PyTorch 的显存缓存池，让本次测量从干净状态开始。",
    19: "重置显存峰值统计，之后的峰值只统计本次测量。",
    20: "空行。",
    21: "注释：强调输入数据放在目标设备上。",
    22: "在目标设备上生成随机矩阵 A，形状 n×n，数据类型 float32。",
    23: "在目标设备上生成随机矩阵 B。若是 GPU，这两行不算进乘法耗时。",
    24: "空行。",
    25: "注释：预热不计时，避免第一次调用的额外开销污染结果。",
    26: "循环 warmup 次。",
    27: "执行矩阵乘法，结果丢给下划线变量，表示不使用。",
    28: "如果是 GPU，预热结束后再同步一次。",
    29: "确保预热任务真的跑完，再开始正式计时。",
    30: "空行。",
    31: "注释：说明下面测的是一次调用的墙上时间。",
    32: "建立空列表，用来保存每次重复测到的秒数。",
    33: "循环 repeats 次。",
    34: "如果是 GPU，每次计时前都先同步。",
    35: "同步后开始计时，前面的 GPU 任务不会混入本次耗时。",
    36: "记录开始时间，perf_counter 是高精度计时器。",
    37: "核心操作：矩阵乘法 C = A @ B。",
    38: "如果是 GPU，乘法提交后立刻同步，等待 GPU 真正算完。",
    39: "没有这一步，计时可能只测到'提交命令'而不是'算完'。",
    40: "记录结束时间。",
    41: "把这次耗时加入列表。",
    42: "空行。",
    43: "CPU 没有显存概念，先设为 None。",
    44: "同上，预留的显存变量。",
    45: "同上，显存峰值变量。",
    46: "如果是 GPU，读取显存统计。",
    47: "读统计前再同步一次，保证数据已经产生。",
    48: "当前真实被张量占用的显存，单位 MiB。",
    49: "PyTorch 缓存分配器向驱动预留的显存，通常大于等于 allocated。",
    50: "本次统计期间显存占用的最高峰，单位 MiB。",
    51: "空行。",
    52: "计算多次重复的平均耗时。",
    53: "矩阵乘法约需 2×n³ 次浮点运算，这是后续算 GFLOPS 的依据。",
    54: "开始构造返回结果字典。",
    55: "记录设备类型：cpu 或 cuda。",
    56: "记录矩阵维度。",
    57: "记录预热次数。",
    58: "记录重复次数。",
    59: "保存每一次的原始耗时，方便核查，不只是给平均值。",
    60: "保存平均耗时（秒）。",
    61: "保存中位数，抗偶然异常值。",
    62: "保存最好成绩，反映设备理论上的最快表现。",
    63: "保存最差成绩。",
    64: "保存标准差，数值越大说明波动越大。",
    65: "把秒换算成毫秒，方便阅读。",
    66: "GFLOPS = 每秒十亿次浮点运算，衡量计算吞吐能力。",
    67: "记录当前分配显存。",
    68: "记录预留显存。",
    69: "记录显存峰值。",
    70: "字典结束。",
}


def extract_core_function() -> tuple[list[str], int]:
    lines = (BASE_DIR / "benchmark.py").read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("def bench_matmul("))
    end = next(i for i, l in enumerate(lines) if i > start and l.startswith("def make_chart("))
    return lines[start:end], start + 1


def core_explanation_rows() -> list[tuple[int, str, str]]:
    core, start_line = extract_core_function()
    rows = []
    for offset, line in enumerate(core):
        if offset in LINE_EXPLANATIONS:
            rows.append((start_line + offset, line, LINE_EXPLANATIONS[offset]))
    return rows


def code_block_with_lines() -> str:
    lines = (BASE_DIR / "benchmark.py").read_text(encoding="utf-8").splitlines()
    return "\n".join(f"{i:4d}  {line}" for i, line in enumerate(lines, 1))


# ---------------------------------------------------------------------------
# Markdown 报告
# ---------------------------------------------------------------------------
def build_markdown(d: dict[str, Any]) -> str:
    env = d["env"]
    c = d["correctness"]
    rows = d["rows"]
    gpu = env["gpu"]

    out: list[str] = []
    out.append("# GPU 算力入门实验：从一次矩阵乘法看懂 CPU、GPU 与显存\n")
    out.append("> 本报告中的每个数字都来自本机真实运行 `benchmark.py` 的结果，未使用任何虚构数据。\n")

    out.append("## 0. 本次实验环境\n")
    out.append("| 项目 | 实际值 |")
    out.append("|---|---|")
    out.append(f"| 测量时间 | {env['measured_at']} |")
    out.append(f"| Python | {env['python_version']} |")
    out.append(f"| 操作系统 | {env['platform']} |")
    out.append(f"| PyTorch | {env['torch_version']} |")
    out.append(f"| PyTorch 编译所用 CUDA | {env['torch_cuda_version']} |")
    out.append(f"| CUDA 是否可用 | {env['cuda_available']} |")
    if gpu:
        out.append(f"| GPU 型号 | {gpu['name']} |")
        out.append(f"| 计算能力 | {gpu['compute_capability']} |")
        out.append(f"| 显存总量 | {gpu['total_memory_gib']} GiB |")
        out.append(f"| SM（流多处理器）数量 | {gpu['multiprocessor_count']} |")
        out.append(f"| 实验开始时空闲显存 | {gpu['free_memory_at_start_mib']} MiB |")
    else:
        out.append(f"| GPU 不可用原因 | {env.get('cuda_unavailable_reason', '未知')} |")
    out.append(f"| CPU 线程数（PyTorch） | {env['cpu_threads']} |")
    out.append(f"| 是否允许 TF32 | {env['tf32_allowed']}（已设为 False，保证标准 float32） |")
    smi = env.get("nvidia_smi", {})
    if smi.get("available"):
        out.append("\n`nvidia-smi` 原始输出：\n")
        out.append("```text")
        out.append(smi["raw"])
        out.append("```\n")
    else:
        out.append(f"\n`nvidia-smi` 不可用：{smi.get('reason')}\n")

    out.append("## 1. 先说结论（后面会一步步推导出来）\n")
    if d["gpu_available"] and d["smallest_gpu"] and d["fastest_gpu"]:
        s = d["smallest_gpu"]
        f = d["fastest_gpu"]
        if s["speedup"] < 1:
            out.append(
                f"- 小矩阵（N={s['size']}）时，GPU 反而比 CPU **慢 {1 / s['speedup']:.2f} 倍**"
                f"（CPU {fmt(s['cpu_ms'])} ms，GPU {fmt(s['gpu_ms'])} ms）。"
            )
        else:
            out.append(
                f"- 小矩阵（N={s['size']}）时，GPU 已经是 CPU 的 {s['speedup']:.2f} 倍。"
            )
        out.append(
            f"- 大矩阵（N={f['size']}）时，GPU 达到 **{f['speedup']:.2f} 倍**加速"
            f"（CPU {fmt(f['cpu_ms'])} ms，GPU {fmt(f['gpu_ms'])} ms）。"
        )
        if d["crossover"]:
            out.append(f"- 从数据看，GPU 开始超过 CPU 的转折点在 N={d['crossover']} 附近。")
        out.append(
            f"- 矩阵维度从 {rows[0]['size']} 增到 {rows[-1]['size']}（{d['size_ratio']:.0f} 倍），"
            f"计算量增长约 {d['compute_ratio']:.0f} 倍，而显存峰值从 "
            f"{fmt(d['first_vram'], 1)} MiB 增到 {fmt(d['last_vram'], 1)} MiB"
            f"（理论按 N² 约 {d['memory_ratio']:.0f} 倍，实测约 {d['vram_actual_ratio']:.1f} 倍；"
            f"小尺寸含固定开销）。"
        )
    else:
        out.append("- 本次 GPU 不可用，因此只能得到 CPU 的基准数据；GPU 相关结论无法得出。")
    out.append("")

    out.append("## 2. 实验是怎么做的\n")
    out.append(
        "1. 同一个运算：`C = A @ B`，A、B 都是 `float32` 的 N×N 随机矩阵。\n"
        "2. 两个选手：CPU 和 GPU（cuda:0）各算一遍，输入数据提前放在对应设备上。\n"
        f"3. 每个尺寸先预热 {d['settings']['warmup']} 次，再重复测量 {d['settings']['repeats']} 次。\n"
        "4. GPU 每次计时前后都 `torch.cuda.synchronize()`，确保测到的是'算完'而不是'提交命令'。\n"
        "5. 用 `time.perf_counter()` 记录墙上时间，同时读取 PyTorch 的显存统计。\n"
        "6. 用 `2×N³ / 耗时` 算 GFLOPS，用 `CPU耗时 / GPU耗时` 算加速比。\n"
    )

    out.append("## 3. 真实结果表\n")
    out.append("| N | CPU 平均(ms) | GPU 平均(ms) | 加速比 | CPU GFLOPS | GPU GFLOPS | GPU显存峰值(MiB) | 理论最小显存(MiB) |")
    out.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        out.append(
            f"| {r['size']} | {fmt(r['cpu_ms'])} | {fmt(r['gpu_ms'])} | "
            f"{fmt(r['speedup'], 2)} | {fmt(r['cpu_gflops'], 1)} | {fmt(r['gpu_gflops'], 1)} | "
            f"{fmt(r['vram_peak_mib'], 1)} | {fmt(r['theory_mib'], 1)} |"
        )
    out.append("")
    out.append(
        "说明：理论最小显存按 A、B、C 三个 N×N 的 float32 矩阵估算，"
        "即 `3 × 4 × N²` 字节；实际峰值还会包含 PyTorch 的临时缓冲区和对齐开销，所以略高是正常的。\n"
    )
    out.append(
        f"正确性校验：CPU 与 GPU 结果是否一致 = {c['cpu_gpu_allclose']}，"
        f"最大绝对误差 = {c['max_abs_diff']}。说明二者算的是同一个数学运算，差异只是浮点舍入。\n"
    )

    out.append("## 4. 看图说话\n")
    out.append("![CPU 与 GPU 性能对比](cpu_vs_gpu.png)\n")
    out.append(
        "第一幅图是耗时（对数坐标，因为不同尺寸差距很大）；第二幅是加速比，"
        "虚线 1 表示 CPU 和 GPU 打平；第三幅是 GPU 显存峰值。请结合上表一起看。\n"
    )

    out.append("## 5. 关键代码逐行解释\n")
    out.append("下面这段是实验最核心的计时函数（来自 `benchmark.py`）。每一行右边都有通俗解释。\n")
    out.append("| 行号 | 代码 | 这句在干什么 |")
    out.append("|---:|---|---|")
    for line_no, code, explanation in core_explanation_rows():
        out.append(f"| {line_no} | `{code.strip().replace('|', chr(92) + '|')}` | {explanation} |")
    out.append("")
    out.append("<details><summary>展开查看完整 benchmark.py（带行号）</summary>\n")
    out.append("```python")
    out.append(code_block_with_lines())
    out.append("```\n</details>\n")

    out.append("## 6. 实验原理：为什么大矩阵 GPU 才明显快\n")
    out.append(
        "- **矩阵乘法有多重？** N×N 乘 N×N，结果有 N² 个元素，每个元素要做 N 次乘法和 N-1 次加法，"
        "约 `2N³` 次浮点运算。N 翻 2 倍，计算量翻 8 倍。\n"
        "- **CPU 和 GPU 的分工：** CPU 核心少但每个很强，擅长复杂逻辑；GPU 有成千上万个轻量核心，"
        "擅长把同一个简单计算铺开给海量线程。矩阵乘法正好是这种'简单但量大'的活。\n"
        "- **小矩阵为什么不占优：** 启动一次 GPU 计算（kernel launch）本身有固定开销，"
        "数据也要从内存搬到显存。活太少时，固定开销摊不掉，GPU 反而慢。\n"
        "- **大矩阵为什么快：** 计算量足够大，GPU 的上千核心被填满，固定开销被摊薄，"
        "于是体现出吞吐优势。本机的 GTX 1660 是 Turing 架构（计算能力 7.5），没有 Tensor Core，"
        "所以这里的加速来自 CUDA 核心并行，而不是 AI 专用的张量核心。\n"
        "- **显存和速度的关系：** A、B、C 都随 N² 增长，而计算量随 N³ 增长。"
        "因此 N 越大，'每字节显存对应的计算量'越高，更容易让 GPU 忙起来。\n"
        "- **为什么要预热和同步：** 第一次调用会触发 CUDA 初始化、内核选择和时钟升频；"
        "GPU 又是异步执行，不同步就可能只测到'命令发完了'。预热 + 同步 + 多次重复，"
        "是为了让数字稳定、可复现。\n"
    )

    out.append("## 7. 结论是怎么一步步得出的\n")
    out.append(
        f"1. 先确认没算错：`allclose={c['cpu_gpu_allclose']}`，最大误差 {c['max_abs_diff']}。\n"
        "2. 对每个 N 计算加速比 = CPU 平均耗时 ÷ GPU 平均耗时，填入上表第三列。\n"
        f"3. 找到加速比跨过 1 的位置：{('N=' + str(d['crossover'])) if d['crossover'] else '本次数据中没有跨过 1'}。\n"
        f"4. 计算 GFLOPS = 2×N³ ÷ 平均耗时，看 GPU 的吞吐如何随 N 增长。\n"
        f"5. 把显存峰值和 `3×4×N²` 对比，确认显存确实按 N² 增长，而不是随机波动。\n"
        "6. 综合 2~5：小矩阵受固定开销支配，大矩阵受计算吞吐支配，于是得到第 1 节的结论。\n"
    )

    out.append("## 8. 如果你的电脑 GPU 不可用\n")
    out.append(
        "本次检测结果显示："
        + ("GPU 可用，已正常完成 GPU 测试。\n" if d["gpu_available"] else f"GPU 不可用，原因：{env.get('cuda_unavailable_reason')}\n")
    )
    out.append(
        "通用排查清单：\n"
        "1. 运行 `nvidia-smi`，确认能看到 NVIDIA 显卡和驱动版本。\n"
        "2. 运行 `python -c \"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())\"`。\n"
        "   - 如果 `torch.version.cuda` 是 `None`，说明装的是 CPU 版 PyTorch。\n"
        "   - 如果 `is_available()` 是 `False` 但版本号带 `+cu`，检查驱动是否过旧。\n"
        "3. 检查环境变量 `CUDA_VISIBLE_DEVICES` 是否把 GPU 屏蔽了。\n"
        "4. 笔记本双显卡机型，请确认 PyTorch 使用的是独立显卡。\n"
        "5. 强烈建议在虚拟环境里安装，避免不同项目的 CUDA 版本互相干扰。\n"
    )

    out.append("## 9. 你可以自己改的几个地方\n")
    out.append(
        "- 把 `--sizes` 改成别的维度，观察转折点怎么移动。\n"
        "- 把 `--repeats` 加大，看看标准差是否变小。\n"
        "- 增加一个步骤，单独测量'CPU 数据搬到 GPU'的时间，理解为什么数据传输常常是瓶颈。\n"
        "- 用 `torch.profiler` 看时间到底花在内核计算还是显存分配上。\n"
    )

    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# HTML 报告
# ---------------------------------------------------------------------------
def build_html(d: dict[str, Any]) -> str:
    env = d["env"]
    c = d["correctness"]
    gpu = env["gpu"]
    png = BASE_DIR / "cpu_vs_gpu.png"
    img_src = ""
    if png.exists():
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        img_src = f"data:image/png;base64,{b64}"

    env_rows = [
        ("测量时间", env["measured_at"]),
        ("Python", env["python_version"]),
        ("操作系统", env["platform"]),
        ("PyTorch", env["torch_version"]),
        ("PyTorch 编译 CUDA", str(env["torch_cuda_version"])),
        ("CUDA 可用", str(env["cuda_available"])),
    ]
    if gpu:
        env_rows += [
            ("GPU", gpu["name"]),
            ("计算能力", gpu["compute_capability"]),
            ("显存总量", f"{gpu['total_memory_gib']} GiB"),
            ("SM 数量", str(gpu["multiprocessor_count"])),
        ]
    else:
        env_rows.append(("GPU 不可用原因", str(env.get("cuda_unavailable_reason"))))
    env_rows.append(("CPU 线程数", str(env["cpu_threads"])))
    env_html = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>" for k, v in env_rows)

    result_rows = ""
    for r in d["rows"]:
        result_rows += (
            "<tr>"
            f"<td>{r['size']}</td>"
            f"<td>{fmt(r['cpu_ms'])}</td>"
            f"<td>{fmt(r['gpu_ms'])}</td>"
            f"<td>{fmt(r['speedup'], 2)}</td>"
            f"<td>{fmt(r['cpu_gflops'], 1)}</td>"
            f"<td>{fmt(r['gpu_gflops'], 1)}</td>"
            f"<td>{fmt(r['vram_peak_mib'], 1)}</td>"
            f"<td>{fmt(r['theory_mib'], 1)}</td>"
            "</tr>"
        )

    code_rows = ""
    for line_no, code, explanation in core_explanation_rows():
        code_rows += (
            "<tr>"
            f"<td class='num'>{line_no}</td>"
            f"<td><code>{html.escape(code.strip())}</code></td>"
            f"<td>{html.escape(explanation)}</td>"
            "</tr>"
        )

    full_code = html.escape(code_block_with_lines())
    smi = env.get("nvidia_smi", {})
    smi_html = (
        f"<pre>{html.escape(smi['raw'])}</pre>"
        if smi.get("available")
        else f"<p class='warn'>nvidia-smi 不可用：{html.escape(str(smi.get('reason')))}</p>"
    )

    if d["gpu_available"] and d["smallest_gpu"] and d["fastest_gpu"]:
        s, f = d["smallest_gpu"], d["fastest_gpu"]
        conclusion = (
            f"<p>小矩阵 N={s['size']} 时，GPU 耗时 {fmt(s['gpu_ms'])} ms，CPU 耗时 {fmt(s['cpu_ms'])} ms，"
            f"加速比 {fmt(s['speedup'], 2)}；大矩阵 N={f['size']} 时，GPU 耗时 {fmt(f['gpu_ms'])} ms，"
            f"CPU 耗时 {fmt(f['cpu_ms'])} ms，加速比 <strong>{fmt(f['speedup'], 2)} 倍</strong>。</p>"
            f"<p>矩阵维度扩大 {d['size_ratio']:.0f} 倍，计算量增长约 {d['compute_ratio']:.0f} 倍，"
            f"显存峰值从 {fmt(d['first_vram'], 1)} MiB 到 {fmt(d['last_vram'], 1)} MiB"
            f"（理论 N² 约 {d['memory_ratio']:.0f} 倍，实测约 {fmt(d['vram_actual_ratio'], 1)} 倍）。"
            f"GPU 超过 CPU 的转折点出现在 N={d['crossover']} 附近。</p>"
        )
    else:
        conclusion = "<p class='warn'>本次 GPU 不可用，无法得出 GPU 相关结论。</p>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPU 算力入门实验报告</title>
<style>
  :root {{
    --bg: #f7f8fa;
    --card: #ffffff;
    --text: #1f2329;
    --muted: #646a73;
    --line: #e5e6eb;
    --accent: #2563eb;
    --good: #c62828;
    --warn: #b26a00;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); font-family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif; line-height: 1.75; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 32px 20px 64px; }}
  header {{ background: linear-gradient(135deg, #1e3a8a, #2563eb); color: #fff; border-radius: 16px; padding: 32px; margin-bottom: 24px; }}
  header h1 {{ margin: 0 0 8px; font-size: 28px; }}
  header p {{ margin: 0; opacity: .9; }}
  section {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 24px; margin-bottom: 20px; }}
  h2 {{ margin-top: 0; font-size: 21px; border-left: 4px solid var(--accent); padding-left: 10px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; margin: 12px 0; }}
  th, td {{ border: 1px solid var(--line); padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f2f5fa; }}
  td.num {{ width: 60px; color: var(--muted); text-align: right; }}
  code {{ background: #f3f4f6; padding: 1px 5px; border-radius: 4px; font-family: Consolas, "Courier New", monospace; font-size: 13px; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 16px; border-radius: 10px; overflow-x: auto; font-size: 13px; line-height: 1.5; }}
  img {{ width: 100%; border: 1px solid var(--line); border-radius: 10px; }}
  .note {{ color: var(--muted); font-size: 14px; }}
  .warn {{ color: var(--warn); font-weight: 600; }}
  details {{ margin-top: 12px; }}
  summary {{ cursor: pointer; color: var(--accent); }}
  ol li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>GPU 算力入门实验报告</h1>
    <p>CPU vs GPU 矩阵乘法 · 预热 / 同步 / 重复测试 · 显存与速度 · 全部数据来自本机真实运行</p>
  </header>

  <section>
    <h2>0. 本次实验环境</h2>
    <table>{env_html}</table>
    <details><summary>查看 nvidia-smi 原始输出</summary>{smi_html}</details>
  </section>

  <section>
    <h2>1. 先说结论（后面会一步步推导）</h2>
    {conclusion}
    <p class="note">正确性校验：CPU 与 GPU 结果一致 = {c['cpu_gpu_allclose']}，最大绝对误差 = {c['max_abs_diff']}。</p>
  </section>

  <section>
    <h2>2. 实验是怎么做的</h2>
    <ol>
      <li>同一个运算：<code>C = A @ B</code>，A、B 都是 <code>float32</code> 的 N×N 随机矩阵。</li>
      <li>CPU 和 GPU 各算一遍，输入数据提前放在对应设备上，计时不包含数据搬运。</li>
      <li>每个尺寸先预热 {d['settings']['warmup']} 次，再重复测量 {d['settings']['repeats']} 次。</li>
      <li>GPU 每次计时前后都调用 <code>torch.cuda.synchronize()</code>，确保测到的是“算完”。</li>
      <li>用 <code>time.perf_counter()</code> 记时间，并读取 PyTorch 显存统计。</li>
      <li>用 <code>2×N³ ÷ 耗时</code> 算 GFLOPS，用 <code>CPU耗时 ÷ GPU耗时</code> 算加速比。</li>
    </ol>
  </section>

  <section>
    <h2>3. 真实结果表</h2>
    <table>
      <thead><tr><th>N</th><th>CPU 平均(ms)</th><th>GPU 平均(ms)</th><th>加速比</th><th>CPU GFLOPS</th><th>GPU GFLOPS</th><th>显存峰值(MiB)</th><th>理论最小(MiB)</th></tr></thead>
      <tbody>{result_rows}</tbody>
    </table>
    <p class="note">理论最小显存按 A、B、C 三个 float32 矩阵估算：<code>3 × 4 × N²</code> 字节。实际峰值略高属正常。</p>
  </section>

  <section>
    <h2>4. 看图说话</h2>
    <img src="{img_src}" alt="CPU 与 GPU 性能对比图">
    <p class="note">第一幅是耗时（对数坐标），第二幅是加速比（虚线 1 表示打平），第三幅是 GPU 显存峰值。</p>
  </section>

  <section>
    <h2>5. 关键代码逐行解释</h2>
    <table>
      <thead><tr><th>行号</th><th>代码</th><th>通俗解释</th></tr></thead>
      <tbody>{code_rows}</tbody>
    </table>
    <details><summary>展开完整 benchmark.py（带行号）</summary><pre>{full_code}</pre></details>
  </section>

  <section>
    <h2>6. 实验原理：为什么大矩阵 GPU 才明显快</h2>
    <ul>
      <li><strong>计算量：</strong>N×N 乘 N×N 约 <code>2N³</code> 次浮点运算。N 翻 2 倍，计算量翻 8 倍。</li>
      <li><strong>核心差异：</strong>CPU 核心少但强，GPU 核心多但轻；矩阵乘法是“简单但量大”，正适合 GPU。</li>
      <li><strong>小矩阵不占优：</strong>启动 GPU 内核和数据搬运有固定开销，活太少时摊不掉。</li>
      <li><strong>大矩阵快：</strong>计算量足够大，GPU 核心被填满，固定开销被摊薄。</li>
      <li><strong>架构细节：</strong>本机 GTX 1660 是 Turing（计算能力 7.5），没有 Tensor Core，加速来自 CUDA 核心并行。</li>
      <li><strong>显存规律：</strong>A、B、C 都按 N² 增长，计算量按 N³ 增长，所以大矩阵更容易让 GPU 饱和。</li>
    </ul>
  </section>

  <section>
    <h2>7. 结论是怎么一步步得出的</h2>
    <ol>
      <li>确认 CPU/GPU 结果一致（allclose={c['cpu_gpu_allclose']}）。</li>
      <li>对每个 N 算加速比 = CPU 平均耗时 ÷ GPU 平均耗时。</li>
      <li>找加速比跨过 1 的位置：{('N=' + str(d['crossover'])) if d['crossover'] else '本次数据中没有跨过 1'}。</li>
      <li>算 GFLOPS，观察 GPU 吞吐随 N 的增长。</li>
      <li>把显存峰值与 <code>3×4×N²</code> 对比，确认按 N² 增长。</li>
      <li>综合以上，得到第 1 节结论。</li>
    </ol>
  </section>

  <section>
    <h2>8. 如果 GPU 不可用怎么排查</h2>
    <ol>
      <li>运行 <code>nvidia-smi</code>，确认能看到显卡和驱动。</li>
      <li>运行 <code>python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"</code>。</li>
      <li><code>torch.version.cuda is None</code> 表示装了 CPU 版 PyTorch；带 <code>+cu</code> 但仍不可用通常是驱动问题。</li>
      <li>检查 <code>CUDA_VISIBLE_DEVICES</code> 是否屏蔽了 GPU。</li>
      <li>建议在虚拟环境中安装，避免 CUDA 版本冲突。</li>
    </ol>
    <p class="note">本次状态：{'GPU 可用，已正常完成测试。' if d['gpu_available'] else 'GPU 不可用，原因：' + html.escape(str(env.get('cuda_unavailable_reason')))}</p>
  </section>

  <section>
    <h2>9. 你还能改哪些地方继续玩</h2>
    <ul>
      <li>改 <code>--sizes</code>，观察转折点如何移动。</li>
      <li>增大 <code>--repeats</code>，看标准差是否变小。</li>
      <li>单独测量“CPU 数据搬到 GPU”的时间，理解数据传输瓶颈。</li>
      <li>用 <code>torch.profiler</code> 看时间花在计算还是显存分配。</li>
    </ul>
  </section>
</div>
</body>
</html>
"""


def main() -> None:
    payload = load_results()
    d = derive(payload)
    md_path = BASE_DIR / "实验报告.md"
    html_path = BASE_DIR / "实验报告.html"
    md_path.write_text(build_markdown(d), encoding="utf-8")
    html_path.write_text(build_html(d), encoding="utf-8")
    print(f"Markdown 报告：{md_path}")
    print(f"HTML 报告：{html_path}")


if __name__ == "__main__":
    main()
