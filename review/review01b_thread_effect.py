#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复核实验 R1b：CUDA 上下文是否污染同进程内的 CPU 计时？

背景矛盾：
- 独立小进程里 N=128 的 CPU 中位数稳定在 0.022 ms（跨进程偏差 1.8%）；
- 在同一个已初始化 CUDA 的进程里，同样的代码测出 0.043~0.077 ms；
- 历史 benchmark.py 里测到 0.018 ms。

如果 CPU 计时会被"同进程是否存在 CUDA 上下文"影响，
那么 gpu_lab 第一份报告中"CPU 0.018 ms vs GPU 0.074 ms"就不是纯算法差异，
必须作为已知偏差记录下来。

输出 review/review01b_thread_effect.json
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from lablib.hwinfo import telemetry  # noqa: E402


def med(n: int, repeats: int = 20, warmup: int = 5) -> float:
    a = torch.randn(n, n, dtype=torch.float32)
    b = torch.randn(n, n, dtype=torch.float32)
    for _ in range(warmup):
        a @ b
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        a @ b
        ts.append(time.perf_counter() - t0)
    return round(statistics.median(ts) * 1e3, 4)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")

    out: dict = {
        "experiment": "R1b CUDA 上下文对同进程 CPU 计时的影响",
        "torch_num_threads": torch.get_num_threads(),
        "cpu": {},
        "telemetry": telemetry(),
    }

    # 阶段 1：CUDA 尚未初始化
    out["cpu"]["before_cuda_init"] = {"128": med(128), "1024": med(1024)}
    out["cuda_initialized_before"] = torch.cuda.is_available() and torch.cuda.is_initialized()

    # 阶段 2：显式初始化 CUDA 上下文（不做任何 GPU 计算）
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.synchronize()
        out["cuda_initialized_after"] = torch.cuda.is_initialized()
        out["cpu"]["after_cuda_init"] = {"128": med(128), "1024": med(1024)}

        # 阶段 3：真正跑一次 GPU 计算，占用显存
        x = torch.randn(2048, 2048, device="cuda")
        for _ in range(3):
            y = x @ x
        torch.cuda.synchronize()
        out["vram_after_gpu_work_mib"] = round(torch.cuda.memory_allocated() / 1024 ** 2, 1)
        out["cpu"]["after_gpu_compute"] = {"128": med(128), "1024": med(1024)}
        del x, y
        torch.cuda.empty_cache()

    # 阶段 4：单线程对照（排除 OpenMP 线程池争抢的解释）
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        out["cpu"]["single_thread_after_cuda"] = {"128": med(128), "1024": med(1024)}
    finally:
        torch.set_num_threads(old)

    b = out["cpu"]["before_cuda_init"]["128"]
    for stage in ("after_cuda_init", "after_gpu_compute"):
        if stage in out["cpu"]:
            out["cpu"][f"{stage}_vs_baseline_x"] = {
                "128": round(out["cpu"][stage]["128"] / b, 2),
                "1024": round(out["cpu"][stage]["1024"] / out["cpu"]["before_cuda_init"]["1024"], 2),
            }

    p = BASE / "review" / "review01b_thread_effect.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["cpu"], ensure_ascii=False, indent=2))
    print("telemetry:", out["telemetry"])


if __name__ == "__main__":
    main()
