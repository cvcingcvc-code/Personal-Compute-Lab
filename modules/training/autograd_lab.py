#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 11：自动求导与梯度下降

实际应用场景
    理解"模型是怎么学会的"。所有训练框架（PyTorch/TensorFlow/JAX）的
    核心都是这一件事：算梯度 → 沿梯度反方向走一小步。

技术原理
    1) 自动求导（autograd）：前向计算时，PyTorch 把每个运算记进一张图；
       反向时按链式法则从输出往输入逐层乘导数，得到每个参数的梯度。
    2) 梯度下降：参数新值 = 旧值 - 学习率 × 梯度。
       学习率太大会震荡甚至发散，太小则收敛极慢。
    3) 深层链式相乘会造成梯度消失或爆炸——这也是为什么需要残差连接和归一化。

本实验用三个可验证的小例子把上述概念量化：
    - 解析导数 vs autograd 导数，逐点对照；
    - 同一目标函数在 5 个学习率下的收敛曲线；
    - 20 层链式相乘后梯度放大倍数。

局限
    一维二次函数只是教学模型，真实网络是非凸、高维的。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

OUT = BASE / "exp11_outputs"


def analytic_vs_autograd() -> list[dict]:
    """f(x) = x^2 + 3x，解析导数 2x+3，与 autograd 逐点对照。"""
    rows = []
    for xv in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
        x = torch.tensor(xv, requires_grad=True)
        f = x ** 2 + 3 * x
        f.backward()
        rows.append({
            "x": xv, "f(x)": round(float(f), 4),
            "analytic_df": round(2 * xv + 3, 4),
            "autograd_df": round(float(x.grad), 4),
            "match": abs((2 * xv + 3) - float(x.grad)) < 1e-6,
        })
    return rows


def lr_sweep(steps: int = 40) -> list[dict]:
    """在 f(x)=(x-3)^2 上做梯度下降，比较不同学习率。"""
    out = []
    for lr in (0.001, 0.01, 0.1, 0.5, 1.05):
        x = torch.tensor(-4.0, requires_grad=True)
        history = []
        for _ in range(steps):
            loss = (x - 3) ** 2
            if x.grad is not None:
                x.grad.zero_()
            loss.backward()
            with torch.no_grad():
                x -= lr * x.grad
            history.append(round(float(loss), 6))
        out.append({
            "lr": lr, "final_x": round(float(x), 4),
            "final_loss": history[-1],
            "converged": history[-1] < 1e-3,
            "diverged": history[-1] > 1e6,
            "loss_curve": history[:12] + (["…"] if steps > 12 else []),
        })
    return out


def chain_depth_effect() -> list[dict]:
    """y = x*2 重复 N 次，看梯度随深度放大多少倍。"""
    rows = []
    for depth in (1, 5, 10, 20, 30):
        x = torch.tensor(1.0, requires_grad=True)
        y = x
        for _ in range(depth):
            y = y * 2
        y.backward()
        rows.append({"depth": depth, "dydx": float(x.grad),
                     "log10_abs": round(float(torch.log10(x.grad.abs())), 2)})
    return rows


def make_chart(sweep: list[dict], path: Path) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for s in sweep:
        curve = [c for c in s["loss_curve"] if isinstance(c, (int, float))]
        ax.plot(range(len(curve)), curve, "o-", label=f"lr={s['lr']}")
    ax.set_yscale("log")
    ax.set_xlabel("迭代步数")
    ax.set_ylabel("损失 (对数坐标)")
    ax.set_title("不同学习率下的损失下降曲线（真实运行）")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "11 自动求导与梯度下降",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "derivative_check": analytic_vs_autograd(),
        "lr_sweep": lr_sweep(),
        "chain_depth": chain_depth_effect(),
        "known_limits": ["一维二次函数为教学模型，不具代表性"],
    }
    chart = make_chart(payload["lr_sweep"], OUT / "lr_curves.png")
    payload["chart"] = chart.name
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in payload["derivative_check"]:
        print(r)
    for r in payload["lr_sweep"]:
        print(f"lr={r['lr']:<6} final_x={r['final_x']:<8} loss={r['final_loss']:<12} conv={r['converged']} div={r['diverged']}")
    print(payload["chain_depth"])


if __name__ == "__main__":
    main()
