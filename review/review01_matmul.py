#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复核实验 R1：矩阵乘法计时精度审计

目的不是重跑一遍，而是回答四个问题：
1. 用 perf_counter 测 GPU 时，同步开销占多大比例？
2. 原来的"每次同步 + 5 次重复取均值"是否会系统性高估小矩阵的 GPU 耗时？
3. 换用 CUDA Event / 批量摊薄后，结论（小矩阵 GPU 更慢）是否依然成立？
4. CPU 成绩对线程数有多敏感？

输出 review/review01_matmul.json，不修改任何历史结果文件。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from lablib import hwinfo, timing  # noqa: E402

SIZES = [128, 256, 1024, 4096]
K = {128: 50, 256: 50, 1024: 10, 4096: 3}  # 批量摊薄的装载次数
REPEATS = 20
WARMUP = 5


def cpu_threads_note() -> dict:
    """记录 CPU 并行度——不同线程数下 CPU 成绩不可直接比较。"""
    return {
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "omp_num_threads": __import__("os").environ.get("OMP_NUM_THREADS", "N/A"),
    }


def cross_process_check() -> dict:
    """跨进程重复性：同样的 N 在不同进程里测，差异有多大。

    如果同一台机器、同一份代码、不同进程之间就差出两倍，
    那么历史报告里"GPU 慢 4.11 倍"这种小数值结论的精度就必须打折。
    """
    import subprocess

    code = (
        "import time,statistics,torch;"
        "torch.set_num_threads(6);"
        "a=torch.randn(128,128);b=torch.randn(128,128);"
        "[a@b for _ in range(5)];"
        "ts=[]\n"
        "for _ in range(20):\n"
        "    t0=time.perf_counter(); a@b; ts.append(time.perf_counter()-t0)\n"
        "print(round(statistics.median(ts)*1000,4))"
    )
    vals = []
    for _ in range(5):
        try:
            r = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
            )
            vals.append(float(r.stdout.strip().splitlines()[-1]))
        except Exception as exc:  # noqa: BLE001
            vals.append(None)
            print("cross-process failure:", exc)
    ok = [v for v in vals if v]
    return {
        "n": 128,
        "per_process_median_ms": vals,
        "spread_pct": round((max(ok) - min(ok)) / min(ok) * 100, 2) if ok else None,
        "note": "同机同码不同进程，20 次重复的中位数",
    }


def run() -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")

    payload: dict = {
        "experiment": "R1 矩阵乘法计时精度审计",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "cpu_parallelism": cpu_threads_note(),
        "timer": timing.timer_resolution(),
        "gpu_sync_overhead": timing.sync_overhead(),
        "gpu_launch_overhead": timing.launch_overhead(),
        "sizes": [],
        "telemetry_before": hwinfo.telemetry(),
        "known_limits": [
            "nvidia-smi 为瞬时采样，不能代表峰值功耗或最高温度",
            "CUDA Event 只测内核区间，不含发令与主机侧调度",
            "CPU 计时被系统调度影响，Windows 上抖动通常大于 GPU",
        ],
    }

    for n in SIZES:
        a_cpu = torch.randn(n, n, dtype=torch.float32)
        b_cpu = torch.randn(n, n, dtype=torch.float32)
        rec: dict = {"size": n, "flops": 2 * n ** 3}

        # ---- CPU：默认线程
        rec["cpu"] = {
            "method_a_wall": timing.summarize(
                timing.bench_wall(lambda: a_cpu @ b_cpu, REPEATS, WARMUP)
            ),
            "method_c_batched": timing.summarize(
                timing.bench_batched(lambda: a_cpu @ b_cpu, 3, WARMUP, k=K[n])
            ),
        }
        # ---- CPU：单线程，用来量化线程数带来的影响
        if n in (128, 1024):
            old = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                one = timing.bench_wall(lambda: a_cpu @ b_cpu, 10, 2)
            finally:
                torch.set_num_threads(old)
            rec["cpu"]["single_thread_wall"] = timing.summarize(one)
            # 比值 <1 表示多线程更快；同时给出直观倍速，避免标签歧义
            rec["cpu"]["multi_over_single_time_ratio"] = round(
                rec["cpu"]["method_a_wall"]["mean_ms"] / rec["cpu"]["single_thread_wall"]["mean_ms"], 2
            )
            rec["cpu"]["multithread_speedup_x"] = round(
                rec["cpu"]["single_thread_wall"]["mean_ms"] / rec["cpu"]["method_a_wall"]["mean_ms"], 2
            )

        # ---- GPU
        if torch.cuda.is_available():
            a_g = a_cpu.to("cuda")
            b_g = b_cpu.to("cuda")
            f = lambda: torch.matmul(a_g, b_g)  # noqa: E731
            torch.cuda.reset_peak_memory_stats()
            rec["gpu"] = {
                "method_a_wall": timing.summarize(timing.bench_wall(f, REPEATS, WARMUP, "cuda")),
                "method_b_events": timing.summarize(timing.bench_events(f, REPEATS, WARMUP)),
                "method_c_batched": timing.summarize(
                    timing.bench_batched(f, 3, WARMUP, k=K[n])
                ),
                "vram_peak_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2),
            }
            # 三次独立试验，看运行间抖动
            trials = [
                timing.summarize(timing.bench_wall(f, 10, 3, "cuda"))["mean_ms"] for _ in range(3)
            ]
            rec["gpu"]["trial_means_ms"] = trials
            rec["gpu"]["trial_spread_pct"] = round((max(trials) - min(trials)) / min(trials) * 100, 2)

            a_ms = rec["gpu"]["method_a_wall"]["median_ms"]
            b_ms = rec["gpu"]["method_b_events"]["median_ms"]
            c_ms = rec["gpu"]["method_c_batched"]["median_ms"]
            rec["gpu"]["sync_share_pct_of_method_a"] = round((a_ms - c_ms) / a_ms * 100, 1) if a_ms else None
            rec["gpu"]["event_vs_batched_gap_pct"] = round((b_ms - c_ms) / c_ms * 100, 1) if c_ms else None

            cpu_ms = rec["cpu"]["method_a_wall"]["median_ms"]
            rec["speedup"] = {
                "naive_mean_ratio": round(
                    rec["cpu"]["method_a_wall"]["mean_ms"] / rec["gpu"]["method_a_wall"]["mean_ms"], 2
                ),
                "median_ratio": round(cpu_ms / a_ms, 2),
                "batched_ratio": round(
                    rec["cpu"]["method_c_batched"]["median_ms"] / c_ms, 2
                ),
                "events_ratio": round(cpu_ms / b_ms, 2),
            }
            del a_g, b_g
            torch.cuda.empty_cache()
        payload["sizes"].append(rec)

    # 与历史结果对照，确认是否可复现
    hist = json.loads((BASE / "results.json").read_text(encoding="utf-8"))
    payload["baseline_reference"] = {
        str(r["size"]): r["mean_ms"] for r in hist["records"] if r["device"] == "cpu"
    }
    payload["baseline_reference_gpu"] = {
        str(r["size"]): r["mean_ms"] for r in hist["records"] if r["device"] == "cuda"
    }
    payload["telemetry_after"] = hwinfo.telemetry()
    payload["cross_process_repeatability"] = cross_process_check()
    return payload


if __name__ == "__main__":
    out = BASE / "review" / "review01_matmul.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = run()
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}")
    print("timer:", data["timer"])
    print("sync overhd(ms):", data["gpu_sync_overhead"].get("median_ms"))
    print("launch overhd(ms):", data["gpu_launch_overhead"].get("median_ms"))
    for s in data["sizes"]:
        if "gpu" in s:
            print(
                f"N={s['size']:5d} cpuA={s['cpu']['method_a_wall']['median_ms']:.3f} "
                f"gpuA={s['gpu']['method_a_wall']['median_ms']:.3f} "
                f"gpuEv={s['gpu']['method_b_events']['median_ms']:.3f} "
                f"gpuBatch={s['gpu']['method_c_batched']['median_ms']:.3f} "
                f"speedupA={s['speedup']['naive_mean_ratio']} speedupBatch={s['speedup']['batched_ratio']}"
            )
