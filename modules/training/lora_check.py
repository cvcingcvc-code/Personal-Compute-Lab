#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 16：小型语言模型 LoRA 微调可行性验证

要回答的问题
    "6 GB 显存能不能微调语言模型？"——能，但要看清三件事：
    1) 全量微调的显存 ≈ 参数 × 4（参数 + 梯度 + Adam 两份状态）；
    2) LoRA 只训练旁路的小矩阵，可训练参数能降到 1% 以下；
    3) 省下来的是"优化器状态和梯度"的显存，不是权重本身的显存——
       权重仍然要完整加载，所以 LoRA 不能把 7B 塞进 6 GB 做训练。

技术原理
    LoRA 不动原来的权重 W，而是在旁边加一条低秩旁路 B·A：
        y = W·x + (alpha/r)·B·(A·x)
    A 的形状是 (r, d_in)、B 是 (d_out, r)，r 通常取 4~16，
    所以新增参数只有 r×(d_in+d_out)，远小于 d_in×d_out。
    训练时只更新 A 和 B，W 冻结。

重要区分（本脚本里会明确标注）
    measured  本机真实跑出来的参数量、显存峰值、每步耗时
    estimate  按参数量公式推算的大模型数字，不是实测

局限
    - 用自建的小 Transformer 验证机制，不是真实开源权重；
    - 真实 7B 模型需要 transformers + peft + 数 GB 权重下载，本机未验证；
    - 合成 token 上训练，loss 数值没有语义意义，只看相对变化与资源占用。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

OUT = BASE / "exp16_outputs"


# ------------------------------------------------------------------ 模型
class Block(nn.Module):
    def __init__(self, d: int, n_head: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 1000, d: int = 128, n_layer: int = 4, n_head: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


class LoRALinear(nn.Module):
    """把 nn.Linear 包一层低秩旁路，原权重冻结。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        # 必须与原权重同设备同精度，否则会报 mat2 is on cpu
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=dt) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))

    def forward(self, x):
        return self.base(x) + self.scaling * F.linear(F.linear(x, self.A), self.B)


def apply_lora(model: nn.Module, r: int, alpha: float) -> int:
    """只替换注意力和 MLP 里的线性层；emb/head 不动（与常见做法一致）。"""
    # 先冻结所有参数，再只放开 LoRA 旁路——这才是 LoRA 的真实形态
    for p_ in model.parameters():
        p_.requires_grad = False
    replaced = 0
    for name, child in list(model.named_modules()):
        # 跳过 MultiheadAttention 内部的 out_proj：它由 torch 直接读 .weight，
        # 包成 LoRALinear 会导致 MHA 找不到 weight 属性
        if isinstance(child, nn.Linear) and child.in_features >= 64 and "out_proj" not in name:
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], LoRALinear(child, r, alpha))
            replaced += 1
    return replaced


def count(n: int) -> dict:
    return {"total": int(n), "total_m": round(n / 1e6, 3)}


# ------------------------------------------------------------------ 训练
def run(mode: str, device: torch.device, steps: int, batch: int, seq: int, lr: float,
        r: int = 8) -> dict:
    torch.manual_seed(0)
    model = TinyLM().to(device)
    replaced = 0
    if mode == "lora":
        replaced = apply_lora(model, r=r, alpha=16)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=lr)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    losses = []
    t0 = time.perf_counter()
    for step in range(steps):
        x = torch.randint(0, 1000, (batch, seq), device=device)
        y = torch.roll(x, -1, dims=1)
        out = model(x)
        loss = F.cross_entropy(out.reshape(-1, out.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.detach()), 4))
    if device.type == "cuda":
        torch.cuda.synchronize()
    total = time.perf_counter() - t0

    rec = {
        "mode": mode,
        "device": str(device),
        "lora_r": r if mode == "lora" else None,
        "linear_layers_replaced": replaced,
        **count(n_total),
        "trainable_params": n_train,
        "trainable_pct": round(n_train / n_total * 100, 3),
        "steps": steps,
        "step_sec_mean": round(total / steps, 4),
        "total_sec": round(total, 2),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_drop_pct": round((losses[0] - losses[-1]) / losses[0] * 100, 2) if losses else None,
        "loss_curve": losses[:10],
        "vram_peak_mib": (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                          if device.type == "cuda" else None),
    }
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def big_model_estimate(r: int) -> list[dict]:
    """按公式推算大模型：这些是估算，不写进实测栏。"""
    rows = []
    for name, params_b, d in (("1.5B", 1.5, 1536), ("7B", 7.0, 4096), ("13B", 13.0, 5120)):
        n = params_b * 1e9
        lora_per_layer = r * d * 4  # 每层约 4 个线性层被替换
        n_layer = 28 if params_b < 3 else (32 if params_b < 10 else 40)
        lora_params = lora_per_layer * n_layer
        rows.append({
            "model": name,
            "kind": "estimate",
            # 全量微调：fp16 权重 + fp16 梯度 + fp32 Adam 两份状态 ≈ 权重 × 4
            "full_ft_vram_gb": round(n * 2 / 1e9 * 4, 1),
            # LoRA：fp16 权重 + 旁路参数(含梯度与优化器) + 约 1 GB 运行时开销
            "lora_vram_gb": round(n * 2 / 1e9 + lora_params * 2 * 4 / 1e9 + 1.0, 1),
            "lora_trainable_pct": round(lora_params / n * 100, 3),
            "fits_6gb_lora": (n * 2 / 1e9 + 1.0) < 5.5,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = {
        "experiment": "16 LoRA 微调可行性验证",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "settings": {"steps": args.steps, "batch": args.batch, "seq": args.seq,
                     "lr": args.lr, "lora_rank": args.rank,
                     "model": "自建 TinyLM：vocab1000/d128/4层/4头",
                     "data": "随机 token（合成），只看资源与 loss 趋势"},
        "runs": [],
        "estimates": big_model_estimate(args.rank),
        "known_limits": [
            "自建小模型，不是真实开源权重",
            "真实 7B 的 transformers + peft 路径本机未验证，需下载数 GB 权重",
            "合成数据上的 loss 无语义意义，仅用于确认训练确实在更新参数",
            "显存峰值只含 PyTorch 分配量，不含 CUDA 上下文与碎片",
        ],
    }

    for mode in ("full", "lora"):
        rec = run(mode, device, args.steps, args.batch, args.seq, args.lr, args.rank)
        payload["runs"].append(rec)
        print(f"{mode}: trainable={rec['trainable_pct']}% peak={rec['vram_peak_mib']} MiB "
              f"step={rec['step_sec_mean']}s loss {rec['loss_first']}->{rec['loss_last']}")

    full = next((r for r in payload["runs"] if r["mode"] == "full"), None)
    lora = next((r for r in payload["runs"] if r["mode"] == "lora"), None)
    if full and lora:
        payload["comparison"] = {
            "trainable_param_ratio": round(full["trainable_params"] / lora["trainable_params"], 1),
            "vram_saving_mib": round((full["vram_peak_mib"] or 0) - (lora["vram_peak_mib"] or 0), 1),
            "speedup_x": round(full["step_sec_mean"] / lora["step_sec_mean"], 2),
            "both_loss_decreased": full["loss_last"] < full["loss_first"] and lora["loss_last"] < lora["loss_first"],
        }
    payload["telemetry_after"] = hwinfo.telemetry()
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("comparison:", json.dumps(payload.get("comparison", {}), ensure_ascii=False))
    print("estimates:", json.dumps(payload["estimates"], ensure_ascii=False))


if __name__ == "__main__":
    main()
