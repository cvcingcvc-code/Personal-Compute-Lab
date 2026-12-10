#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 09：张量规模与显存占用的关系

实际应用场景
    判断"我的 6 GB 卡能不能放下这个模型"、估算训练需要多大显存。

技术原理
    显存里放的是数字。一个 float32 数字占 4 字节，float16 占 2 字节；
    所以张量占的字节数 = 元素个数 × 每元素字节数。
    训练时除了参数本身，还要额外存：
    - 梯度：和参数同样大小（反向传播要存每个参数的导数）
    - 优化器状态：Adam 要存一阶矩和二阶矩，各一份 → 再 2 倍
    所以在 fp32 下"训练显存 ≈ 参数 × 4"。这就是为什么 6 GB 卡跑不动大模型训练，
    却能在推理时放下同样的模型。

局限
    只统计 PyTorch 分配器看到的量，不含显存碎片和驱动预留；
    不同 batch size、不同算子的临时缓存会额外占用峰值显存。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

OUT = BASE / "exp09_outputs"
DTYPES = {"float32": torch.float32, "float16": torch.float16,
          "bfloat16": torch.bfloat16, "int8": torch.int8}


def tensor_table(device: torch.device) -> list[dict]:
    rows = []
    for n in (1_000_000, 10_000_000, 50_000_000, 100_000_000):
        for name, dt in DTYPES.items():
            expected = n * torch.tensor([], dtype=dt).element_size() / 1024 ** 2
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                t = torch.zeros(n, dtype=dt, device=device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    used = (torch.cuda.memory_allocated() - before) / 1024 ** 2
                    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
                else:
                    used = peak = float("nan")
                rows.append({
                    "elements": n, "dtype": name,
                    "expected_mib": round(expected, 1),
                    "measured_mib": round(used, 1) if used == used else "N/A",
                    "peak_mib": round(peak, 1) if peak == peak else "N/A",
                    "matched": (abs(used - expected) < 1.0) if used == used else "N/A",
                })
                del t
            except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                rows.append({"elements": n, "dtype": name, "expected_mib": round(expected, 1),
                             "measured_mib": "OOM", "error": type(exc).__name__})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows


def training_overhead(device: torch.device) -> dict:
    """同一个模型：仅推理 vs 反向传播 vs 加 Adam 优化器，显存差多少。"""
    def build():
        return nn.Sequential(
            nn.Linear(4096, 4096), nn.ReLU(),
            nn.Linear(4096, 4096), nn.ReLU(),
            nn.Linear(4096, 10),
        ).to(device)

    n_params = sum(p.numel() for p in build().parameters())
    res: dict = {"n_params": n_params,
                 "param_mib_fp32": round(n_params * 4 / 1024 ** 2, 1)}

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = build()
        x = torch.randn(8, 4096, device=device)
        with torch.no_grad():
            m(x)
        torch.cuda.synchronize()
        res["inference_mib"] = round(torch.cuda.memory_allocated() / 1024 ** 2, 1)
        res["inference_peak_mib"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        del m, x
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()
        m = build()
        opt = torch.optim.Adam(m.parameters())
        x = torch.randn(8, 4096, device=device)
        y = torch.randn(8, 10, device=device)
        loss = nn.functional.mse_loss(m(x), y)
        loss.backward()
        torch.cuda.synchronize()
        res["after_backward_mib"] = round(torch.cuda.memory_allocated() / 1024 ** 2, 1)
        opt.step()
        torch.cuda.synchronize()
        res["after_adam_step_mib"] = round(torch.cuda.memory_allocated() / 1024 ** 2, 1)
        res["training_peak_mib"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        res["multiplier_vs_params"] = round(
            torch.cuda.memory_allocated() / (n_params * 4), 2)
    else:
        m = build()
        res["note"] = "无 CUDA，训练显存未测（CPU 内存统计口径不同）"
        res["torch_allocated_mib_cpu"] = "N/A"
    return res


def make_chart(rows: list[dict], path: Path) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ok = [r for r in rows if isinstance(r["measured_mib"], (int, float))]
    if not ok:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for dt in DTYPES:
        pts = [r for r in ok if r["dtype"] == dt]
        if not pts:
            continue
        ax.plot([p["elements"] / 1e6 for p in pts], [p["measured_mib"] for p in pts],
                "o-", label=dt)
    ax.set_xlabel("张量元素个数（百万）")
    ax.set_ylabel("实测显存占用 (MiB)")
    ax.set_title("张量元素数 × 数据类型 → 显存占用（本机实测）")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "09 张量规模与显存",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "device": str(device),
        "tensors": tensor_table(device),
        "training": training_overhead(device),
        "known_limits": [
            "empty_cache 后仍可能有碎片，实测值可能略大于理论值",
            "CPU 条件下无显存概念，measured 记为 N/A",
        ],
        "telemetry_after": hwinfo.telemetry(),
    }
    chart = make_chart(payload["tensors"], OUT / "tensor_vram.png")
    payload["chart"] = chart.name if chart else None
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["training"], ensure_ascii=False, indent=1))
    for r in payload["tensors"]:
        print(r["elements"], r["dtype"], r["expected_mib"], r["measured_mib"])


if __name__ == "__main__":
    main()
