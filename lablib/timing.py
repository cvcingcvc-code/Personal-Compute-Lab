# -*- coding: utf-8 -*-
"""计时与统计工具。

为什么不能只用 time.perf_counter() 的均值：
1. Windows 下 perf_counter 有 ~100ns 级调度粒度，小于该值的操作测不准；
2. GPU 是异步的，不同步就计时会得到"发令时间"而不是"完成时间"；
3. 少数几次重复的均值会被首次抖动或系统噪声拉偏，必须看分位数。
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable

import torch


def timer_resolution(rounds: int = 1000) -> dict[str, float]:
    """探测 perf_counter 的最小可分辨间隔（相邻两次读数的差值）。"""
    deltas = []
    prev = time.perf_counter()
    for _ in range(rounds):
        cur = time.perf_counter()
        if cur > prev:
            deltas.append(cur - prev)
        prev = cur
    return {
        "min_delta_ns": round(min(deltas) * 1e9, 1),
        "median_delta_ns": round(statistics.median(deltas) * 1e9, 1),
        "clock": time.get_clock_info("perf_counter").implementation,
    }


def summarize(samples: list[float]) -> dict[str, Any]:
    """把一组秒级样本变成可比较的统计量，单位同时给出秒与毫秒。"""
    if not samples:
        return {"n": 0}
    s = sorted(samples)
    n = len(s)
    p = lambda q: s[min(n - 1, max(0, int(round(q * (n - 1)))))]  # noqa: E731
    return {
        "n": n,
        "mean_ms": round(statistics.fmean(s) * 1e3, 4),
        "median_ms": round(statistics.median(s) * 1e3, 4),
        "min_ms": round(s[0] * 1e3, 4),
        "max_ms": round(s[-1] * 1e3, 4),
        "p05_ms": round(p(0.05) * 1e3, 4),
        "p95_ms": round(p(0.95) * 1e3, 4),
        "std_ms": round(statistics.pstdev(s) * 1e3, 4),
        "cv_pct": round(statistics.pstdev(s) / statistics.fmean(s) * 100, 2) if statistics.fmean(s) else None,
    }


# ---------------------------------------------------------------- GPU 计时
def sync(device: torch.device | str | None = None) -> None:
    """只在确实属于 CUDA 的设备上同步；传 'cpu' 时什么都不做。"""
    if not torch.cuda.is_available():
        return
    if isinstance(device, str) and device != "cuda" and not device.startswith("cuda"):
        return
    if isinstance(device, torch.device) and device.type != "cuda":
        return
    torch.cuda.synchronize(device)


def bench_wall(fn: Callable[[], Any], repeats: int, warmup: int,
               device: torch.device | str | None = None) -> list[float]:
    """方法 A：墙上时间 + 每次迭代前后同步（与 benchmark.py 完全一致）。"""
    for _ in range(warmup):
        fn()
    sync(device)
    out = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        out.append(time.perf_counter() - t0)
    return out


def bench_events(fn: Callable[[], Any], repeats: int, warmup: int) -> list[float]:
    """方法 B：CUDA Event 记录，由 GPU 自己的时钟测量内核区间。"""
    use_cuda = torch.cuda.is_available()
    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(repeats):
        if use_cuda:
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            out.append(start.elapsed_time(end) / 1e3)
        else:
            t0 = time.perf_counter()
            fn()
            out.append(time.perf_counter() - t0)
    return out


def bench_batched(fn: Callable[[], Any], repeats: int, warmup: int, k: int = 20) -> list[float]:
    """方法 C：一次计时窗口内连续做 k 次，除以 k，摊薄同步与发令开销。

    这样得到的是"稳态单次成本"，它一定小于方法 A 的结果，
    差额就是每个迭代被计入的同步/发令开销。
    """
    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        sync()
        out.append((time.perf_counter() - t0) / k)
    return out


def sync_overhead(repeats: int = 50) -> dict[str, float]:
    """空同步本身要花多久——它是加在每次 GPU 计时上的固定成本。"""
    if not torch.cuda.is_available():
        return {"available": False}
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - t0)
    return {"available": True, **summarize(samples)}


def launch_overhead(repeats: int = 50) -> dict[str, float]:
    """最小内核（1 元素加法）的端到端时间，可近似视为发令开销下界。"""
    if not torch.cuda.is_available():
        return {"available": False}
    x = torch.zeros(1, device="cuda")
    y = torch.zeros(1, device="cuda")
    s = bench_wall(lambda: x.add_(y), repeats=repeats, warmup=10, device="cuda")
    return {"available": True, **summarize(s)}
