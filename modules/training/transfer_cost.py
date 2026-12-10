#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 10：CPU 与 GPU 之间的数据传输成本

实际应用场景
    为什么"把数据搬到显卡"有时比算还慢？批量推理该多大 batch？
    什么时候该把数据常驻显存？

技术原理
    内存（RAM）和显存（VRAM）是两块独立存储，中间隔着 PCIe 总线。
    数据要过去必须走总线，带宽由 PCIe 版本和通道数决定。
    `tensor.to("cuda")` 默认是同步拷贝：主机要等数据搬完才继续。
    想重叠就得用 pinned memory + non_blocking，让拷贝和计算并行。

局限
    - 笔记本的 PCIe 通道/功耗策略会显著影响带宽；
    - 首次分配显存包含上下文初始化开销，故先做预热；
    - 单向带宽不等于实际吞吐，双向并发会更低。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo, timing  # noqa: E402

OUT = BASE / "exp10_outputs"
SIZES_MIB = [1, 8, 32, 128, 512]


def bench_transfer(device: torch.device) -> list[dict]:
    rows = []
    for mib in SIZES_MIB:
        n = mib * 1024 * 1024 // 4  # float32 元素数
        host = torch.empty(n, dtype=torch.float32, pin_memory=False)
        host_pinned = torch.empty(n, dtype=torch.float32, pin_memory=True)

        # 预热：第一次传输含上下文与内存池初始化
        for _ in range(2):
            _ = host.to(device, non_blocking=False)
        torch.cuda.synchronize()

        h2d = timing.bench_wall(lambda: host.to(device, non_blocking=False), 5, 1, device)
        d2h = timing.bench_wall(lambda: host.to(device, non_blocking=False).cpu(), 5, 1, device)
        h2d_pinned = timing.bench_wall(lambda: host_pinned.to(device, non_blocking=True), 5, 1, device)

        s = timing.summarize(h2d)
        s_pin = timing.summarize(h2d_pinned)
        rows.append({
            "size_mib": mib,
            "h2d_ms": s["median_ms"],
            "h2d_gbps": round(mib / 1024 / (s["median_ms"] / 1000), 2),
            "h2d_pinned_ms": s_pin["median_ms"],
            "h2d_pinned_gbps": round(mib / 1024 / (s_pin["median_ms"] / 1000), 2),
            "d2h_roundtrip_ms": timing.summarize(d2h)["median_ms"],
        })
        del host, host_pinned
        torch.cuda.empty_cache()
    return rows


def compute_vs_transfer(device: torch.device) -> dict:
    """传 256 MiB 数据的耗时，相当于做多少次矩阵乘法？"""
    n = 256 * 1024 * 1024 // 4
    host = torch.empty(n, dtype=torch.float32)
    move_ms = timing.summarize(timing.bench_wall(lambda: host.to(device), 5, 2, device))["median_ms"]

    side = 2048  # 2048x2048 float32 = 16 MiB
    a = torch.randn(side, side, device=device)
    b = torch.randn(side, side, device=device)
    mm_ms = timing.summarize(timing.bench_wall(lambda: a @ b, 5, 2, device))["median_ms"]
    del host, a, b
    torch.cuda.empty_cache()
    return {
        "transfer_256mib_ms": move_ms,
        "matmul_2048_ms": mm_ms,
        "equivalent_matmul_count": round(move_ms / mm_ms, 1),
        "interpretation": "一次 256 MiB 传输的时间，等于做这么多次 2048 矩阵乘法的耗时",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "10 CPU/GPU 数据传输成本",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "dtype": "float32",
        "known_limits": [
            "pinned 内存需要锁定物理页，占用系统内存，生产环境要限制数量",
            "non_blocking 只有在 pinned 内存下才真正异步",
            "PCIe 通道数未从系统读取，未做硬件规格对照",
        ],
    }
    if not torch.cuda.is_available():
        payload["blocked"] = "CUDA 不可用，无法测量主机到设备传输"
        (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("CUDA 不可用，已记录阻塞")
        return

    device = torch.device("cuda")
    payload["transfers"] = bench_transfer(device)
    payload["compute_vs_transfer"] = compute_vs_transfer(device)
    payload["telemetry_after"] = hwinfo.telemetry()

    best = max(payload["transfers"], key=lambda r: r["h2d_gbps"])
    payload["summary"] = {
        "peak_h2d_gbps": best["h2d_gbps"], "peak_at_mib": best["size_mib"],
        "peak_h2d_pinned_gbps": max(r["h2d_pinned_gbps"] for r in payload["transfers"]),
    }
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in payload["transfers"]:
        print(f"{r['size_mib']:4d} MiB  普通 {r['h2d_ms']:7.2f} ms ({r['h2d_gbps']:5.2f} GB/s)"
              f"  pinned {r['h2d_pinned_ms']:7.2f} ms ({r['h2d_pinned_gbps']:5.2f} GB/s)")
    print(json.dumps(payload["compute_vs_transfer"], ensure_ascii=False))


if __name__ == "__main__":
    main()
