#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU 入门实验 1：CPU 与 GPU 矩阵乘法基准测试

这个脚本只做真实测量，不生成任何假数据：
1. 检测 Python / PyTorch / CUDA / NVIDIA GPU 环境；
2. 用 CPU 和 GPU 分别计算同一个矩阵乘法；
3. 从 N=128 逐步增大到 N=4096，记录耗时；
4. 每个尺寸都做预热 + 同步 + 多次重复，取统计量；
5. 记录 GPU 显存占用；
6. 输出 results.json / results.csv / cpu_vs_gpu.png。

运行方式：
    python benchmark.py
可选参数：
    python benchmark.py --sizes 128 512 1024 --repeats 5 --warmup 3
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SIZES = [128, 256, 512, 1024, 1536, 2048, 3072, 4096]


# ---------------------------------------------------------------------------
# 1. 环境检测
# ---------------------------------------------------------------------------
def run_nvidia_smi() -> dict[str, Any]:
    """调用 nvidia-smi 读取驱动和显存信息；调用失败时如实记录原因。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "reason": "PATH 中未找到 nvidia-smi"}

    last_error = ""
    queries = [
        [
            "--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        [],  # 退化方案：直接执行 nvidia-smi 打印人类可读表格
    ]
    for args in queries:
        try:
            out = subprocess.check_output(
                [exe, *args],
                text=True,
                timeout=15,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
            )
            return {"available": True, "raw": out.strip()}
        except Exception as exc:  # noqa: BLE001 - 这里需要记录任何失败
            last_error = str(exc)
    return {"available": False, "reason": last_error}


def explain_cuda_unavailable() -> str:
    """当 torch.cuda.is_available() 为 False 时，给出可核查的原因。"""
    if torch.version.cuda is None:
        return (
            "当前 PyTorch 是 CPU 版本（编译时未包含 CUDA）。"
            "需要安装带 +cu 后缀的 CUDA 版本，例如："
            "pip install torch --index-url https://download.pytorch.org/whl/cu130"
        )
    if torch.cuda.device_count() == 0:
        return (
            "PyTorch 自带 CUDA 支持，但没有检测到可用的 NVIDIA GPU。"
            "常见原因：机器没有 NVIDIA 显卡、驱动过旧、驱动未安装，"
            "或环境变量 CUDA_VISIBLE_DEVICES 屏蔽了 GPU。"
        )
    return "检测到了 CUDA 设备和 GPU，但初始化失败，请查看上面的异常信息。"


def collect_env() -> dict[str, Any]:
    """收集实验环境的真实信息。"""
    env: dict[str, Any] = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "未知",
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cpu_threads": torch.get_num_threads(),
        "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
    }

    if env["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        env["gpu"] = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": props.total_memory,
            "total_memory_gib": round(props.total_memory / 1024 ** 3, 2),
            "multiprocessor_count": props.multi_processor_count,
            "current_device_index": torch.cuda.current_device(),
            "free_memory_at_start_mib": round(free_bytes / 1024 ** 2, 1),
            "total_memory_from_runtime_mib": round(total_bytes / 1024 ** 2, 1),
        }
    else:
        env["gpu"] = None
        env["cuda_unavailable_reason"] = explain_cuda_unavailable()

    env["nvidia_smi"] = run_nvidia_smi()
    return env


# ---------------------------------------------------------------------------
# 2. 正确性校验：CPU 和 GPU 算的是不是同一个结果
# ---------------------------------------------------------------------------
def check_correctness() -> dict[str, Any]:
    """用一个小矩阵验证 CPU 与 GPU 的乘法结果一致。"""
    n = 128
    torch.manual_seed(0)
    a = torch.randn(n, n, dtype=torch.float32)
    b = torch.randn(n, n, dtype=torch.float32)
    c_cpu = a @ b

    result: dict[str, Any] = {
        "size": n,
        "cpu_gpu_allclose": None,
        "max_abs_diff": None,
        "note": "GPU 不可用，未做对比",
    }
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        a_g = a.to(device)
        b_g = b.to(device)
        c_gpu = (a_g @ b_g).cpu()
        diff = (c_cpu - c_gpu).abs()
        result["cpu_gpu_allclose"] = bool(
            torch.allclose(c_cpu, c_gpu, rtol=1e-4, atol=1e-4)
        )
        result["max_abs_diff"] = float(diff.max().item())
        result["note"] = "使用 float32，允许 1e-4 的浮点误差"
    return result


# ---------------------------------------------------------------------------
# 3. 单次基准测试
# ---------------------------------------------------------------------------
def bench_matmul(
    device: torch.device,
    n: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """
    在指定设备上测量 N×N 矩阵乘法的耗时。

    关键点：
    - 输入数据先在目标设备上生成，计时区间内不包含数据搬运；
    - 正式计时前做 warmup 次预热，让 CUDA 内核、缓存和时钟进入稳定状态；
    - GPU 是异步执行的，每次计时前后必须 torch.cuda.synchronize()；
    - 多次重复后取平均值 / 中位数 / 最小值 / 标准差，避免偶然波动。
    """
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # 输入数据放在目标设备上，计时只覆盖矩阵乘法本身
    a = torch.randn(n, n, device=device, dtype=torch.float32)
    b = torch.randn(n, n, device=device, dtype=torch.float32)

    # 预热：不计时。第一次调用常包含一次性开销，不能算进稳定性能。
    for _ in range(warmup):
        _ = a @ b
    if is_cuda:
        torch.cuda.synchronize(device)

    # 正式计时：每次调用都同步，测的是"一次乘法从发令到完成"的墙上时间
    times: list[float] = []
    for _ in range(repeats):
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = a @ b
        if is_cuda:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    alloc_mib = None
    reserved_mib = None
    peak_mib = None
    if is_cuda:
        torch.cuda.synchronize(device)
        alloc_mib = round(torch.cuda.memory_allocated(device) / 1024 ** 2, 2)
        reserved_mib = round(torch.cuda.memory_reserved(device) / 1024 ** 2, 2)
        peak_mib = round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 2)

    mean_sec = statistics.mean(times)
    flops = 2 * n ** 3  # N×N 乘 N×N 约需 2N^3 次浮点运算
    return {
        "device": device.type,
        "size": n,
        "warmup": warmup,
        "repeats": repeats,
        "times_sec": [round(t, 6) for t in times],
        "mean_sec": round(mean_sec, 6),
        "median_sec": round(statistics.median(times), 6),
        "min_sec": round(min(times), 6),
        "max_sec": round(max(times), 6),
        "std_sec": round(statistics.pstdev(times), 6),
        "mean_ms": round(mean_sec * 1000, 3),
        "gflops": round(flops / mean_sec / 1e9, 2),
        "vram_allocated_mib": alloc_mib,
        "vram_reserved_mib": reserved_mib,
        "vram_peak_mib": peak_mib,
    }


# ---------------------------------------------------------------------------
# 4. 绘图
# ---------------------------------------------------------------------------
def make_chart(records: list[dict[str, Any]]) -> Path | None:
    """根据真实测量结果绘制 CPU/GPU 对比图。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("警告：未安装 matplotlib，跳过绘图。")
        return None

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cpu = [r for r in records if r["device"] == "cpu"]
    gpu = [r for r in records if r["device"] == "cuda"]
    sizes = [r["size"] for r in cpu]

    fig, axes = plt.subplots(3, 1, figsize=(10, 13), sharex=True)

    ax1 = axes[0]
    ax1.plot(sizes, [r["mean_ms"] for r in cpu], "o-", label="CPU")
    if gpu:
        ax1.plot(sizes, [r["mean_ms"] for r in gpu], "s-", label="GPU")
    ax1.set_yscale("log")
    ax1.set_ylabel("平均耗时 (ms，对数坐标)")
    ax1.set_title("CPU 与 GPU 矩阵乘法性能对比（真实测量）")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2 = axes[1]
    if gpu:
        speedups = [
            round(c["mean_sec"] / g["mean_sec"], 2)
            for c, g in zip(cpu, gpu)
        ]
        ax2.plot(sizes, speedups, "D-", color="tab:red", label="CPU 耗时 / GPU 耗时")
        ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        for x, y in zip(sizes, speedups):
            ax2.annotate(f"{y:g}x", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "GPU 不可用，无加速比数据", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_ylabel("加速比")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = axes[2]
    if gpu:
        ax3.plot(sizes, [r["vram_peak_mib"] for r in gpu], "o-", color="tab:green", label="显存峰值")
    else:
        ax3.text(0.5, 0.5, "GPU 不可用，无显存数据", ha="center", va="center", transform=ax3.transAxes)
    ax3.set_xlabel("矩阵维度 N（计算 N×N @ N×N）")
    ax3.set_ylabel("GPU 显存峰值 (MiB)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    fig.tight_layout()
    out = BASE_DIR / "cpu_vs_gpu.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 5. 保存结果
# ---------------------------------------------------------------------------
def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "device", "size", "warmup", "repeats",
        "mean_ms", "median_sec", "min_sec", "max_sec", "std_sec",
        "gflops", "vram_allocated_mib", "vram_reserved_mib", "vram_peak_mib",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="CPU vs GPU 矩阵乘法入门实验")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    # 关闭 TF32，保证 CPU 和 GPU 都按标准 float32 计算，比较更公平
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")

    env = collect_env()
    print("=== 环境检测 ===")
    print(json.dumps(env, ensure_ascii=False, indent=2))

    correctness = check_correctness()
    print("\n=== 正确性校验 ===")
    print(json.dumps(correctness, ensure_ascii=False, indent=2))

    records: list[dict[str, Any]] = []
    for n in args.sizes:
        print(f"\n--- 矩阵大小 N={n} ---")
        cpu_rec = bench_matmul(torch.device("cpu"), n, args.warmup, args.repeats)
        records.append(cpu_rec)
        print(f"CPU: {cpu_rec['mean_ms']:.3f} ms, {cpu_rec['gflops']:.2f} GFLOPS")

        if env["cuda_available"]:
            gpu_rec = bench_matmul(torch.device("cuda:0"), n, args.warmup, args.repeats)
            records.append(gpu_rec)
            print(
                f"GPU: {gpu_rec['mean_ms']:.3f} ms, {gpu_rec['gflops']:.2f} GFLOPS, "
                f"显存峰值 {gpu_rec['vram_peak_mib']} MiB"
            )
        else:
            print("GPU: 跳过（CUDA 不可用）")

    payload = {
        "environment": env,
        "correctness": correctness,
        "settings": {
            "sizes": args.sizes,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "dtype": "float32",
            "operation": "C = A @ B  (N×N @ N×N)",
        },
        "records": records,
    }

    save_json(BASE_DIR / "results.json", payload)
    save_csv(BASE_DIR / "results.csv", records)
    chart = make_chart(records)
    print(f"\n结果已保存：{BASE_DIR / 'results.json'}")
    print(f"表格已保存：{BASE_DIR / 'results.csv'}")
    if chart:
        print(f"图片已保存：{chart}")


if __name__ == "__main__":
    main()
