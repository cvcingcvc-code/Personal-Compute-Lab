#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 12：MNIST 手写数字训练（CPU/GPU 对照 + 可视化）

实际应用场景
    这是几乎所有深度学习教材的第一个真实任务：给一张 28x28 的灰度图，
    判断它是 0~9 中的哪个数字。麻雀虽小，训练流程和 GPT 完全一样。

技术原理
    一次训练迭代固定四步：
    1) 前向：图片过卷积/全连接层，得到 10 个类别的分数（logits）；
    2) 损失：用交叉熵比较"预测分布"和"正确答案"的差距；
    3) 反向：autograd 算出每个参数的梯度；
    4) 更新：优化器按梯度改一小步。
    每看完一遍全部样本叫一个 epoch。训练集准确率上升、验证集也上升 = 真的在学；
    训练集涨而验证集不涨 = 过拟合。

局限
    - 网络很小（约 0.2M 参数），准确率不代表工程水平；
    - 首次运行需联网下载 MNIST（约 11 MiB），下载失败会明确报错，不伪造结果；
    - CPU/GPU 对比只跑同样 epoch 数，不做超参搜索。
"""

from __future__ import annotations

import argparse
import json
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

OUT = BASE / "exp12_outputs"
DATA = BASE / "data"


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)
        self.drop = nn.Dropout(0.25)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14 -> 7
        x = x.flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


def get_loaders(batch: int) -> tuple:
    from torchvision import datasets, transforms

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    DATA.mkdir(parents=True, exist_ok=True)
    try:
        train = datasets.MNIST(DATA, train=True, download=True, transform=tf)
        test = datasets.MNIST(DATA, train=False, download=True, transform=tf)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"MNIST 下载失败（需联网）：{type(exc).__name__}: {exc}") from exc
    return (torch.utils.data.DataLoader(train, batch_size=batch, shuffle=True),
            torch.utils.data.DataLoader(test, batch_size=512, shuffle=False))


def run(device: torch.device, epochs: int, batch: int, lr: float) -> dict:
    train_loader, test_loader = get_loaders(batch)
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())

    history = []
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, correct, seen = 0.0, 0, 0
        t0 = time.perf_counter()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            seen += y.size(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0

        model.eval()
        vc, vs, vloss = 0, 0, 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                vloss += F.cross_entropy(out, y, reduction="sum").item()
                vc += (out.argmax(1) == y).sum().item()
                vs += y.size(0)
        history.append({
            "epoch": ep,
            "train_loss": round(ep_loss / seen, 4),
            "train_acc": round(correct / seen, 4),
            "val_loss": round(vloss / vs, 4),
            "val_acc": round(vc / vs, 4),
            "epoch_sec": round(train_sec, 2),
            "steps_per_sec": round(len(train_loader) / train_sec, 1),
        })
        print(f"  epoch {ep}: train_acc={history[-1]['train_acc']:.3f} "
              f"val_acc={history[-1]['val_acc']:.3f} loss={history[-1]['train_loss']:.3f} "
              f"{train_sec:.1f}s")

    total = time.perf_counter() - t_start
    rec = {
        "device": str(device),
        "n_params": n_params,
        "epochs": epochs,
        "batch_size": batch,
        "lr": lr,
        "history": history,
        "total_sec": round(total, 2),
        "final_val_acc": history[-1]["val_acc"] if history else None,
        "samples_per_sec": round(epochs * 60000 / total, 1),
        "vram_peak_mib": (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                          if device.type == "cuda" else None),
    }
    return rec, model


def make_chart(records: list[dict], path: Path) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in records:
        eps = [h["epoch"] for h in r["history"]]
        axes[0].plot(eps, [h["train_loss"] for h in r["history"]], "o-",
                     label=f"{r['device']} 训练损失")
        axes[0].plot(eps, [h["val_loss"] for h in r["history"]], "s--",
                     label=f"{r['device']} 验证损失")
        axes[1].plot(eps, [h["train_acc"] for h in r["history"]], "o-",
                     label=f"{r['device']} 训练准确率")
        axes[1].plot(eps, [h["val_acc"] for h in r["history"]], "s--",
                     label=f"{r['device']} 验证准确率")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("损失下降 = 模型在学")
    axes[0].grid(alpha=.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("准确率")
    axes[1].set_title("准确率上升 = 预测变对")
    axes[1].grid(alpha=.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "both"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    devices = (["cuda", "cpu"] if args.device == "both"
               else [args.device if torch.cuda.is_available() else "cpu"])
    payload = {
        "experiment": "12 MNIST 训练",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "settings": {"epochs": args.epochs, "batch_size": args.batch, "lr": args.lr,
                     "optimizer": "Adam", "dataset": "MNIST 60000/10000"},
        "runs": [],
        "known_limits": [
            "两个设备跑相同 epoch 数，不做早停",
            "首次运行包含 MNIST 下载时间，未计入 epoch 计时",
            "小网络，验证集准确率不代表工程上限",
        ],
    }
    for d in devices:
        dev = torch.device(d)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print(f"--- 设备 {d} ---")
        try:
            rec, model = run(dev, args.epochs, args.batch, args.lr)
            payload["runs"].append(rec)
            if d == "cuda":
                # 保存一小批权重用于"权重变化"可视化
                w = model.fc2.weight.detach().cpu().numpy().round(4).tolist()
                (OUT / "fc2_weight_after.json").write_text(
                    json.dumps({"shape": list(w and [len(w), len(w[0])]), "values": w},
                               ensure_ascii=False), encoding="utf-8")
            del model
        except RuntimeError as exc:
            payload["runs"].append({"device": d, "blocked": str(exc)})
            print("阻塞：", exc)

    if payload["runs"]:
        chart = make_chart([r for r in payload["runs"] if "history" in r], OUT / "mnist_curves.png")
        payload["chart"] = chart.name if chart else None
    payload["telemetry_after"] = hwinfo.telemetry()
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    main()
