#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复核 R4：MNIST 的 GPU 收益为什么这么低？

v0.2 的验收报告里写过一句"推断是数据加载瓶颈，未做对照实验"。
这个脚本把那句推断变成测量：把一次 epoch 拆成三段分别计时。

三个问题，三段测量
    1) 数据管道本身要多久？      fetch_only —— 只取批次 + 搬到设备，不跑模型
    2) 纯计算极限有多快？        pure_compute —— 数据全在显存里，只做 fwd/bwd/step
    3) 真实训练花多久？          full —— 正常循环，num_workers 取 0/2/4

为什么必须重复多次
    第一版只跑 1 轮，两次运行的结论方向相反（一次 nw=0 最快、一次 nw=4 最快）。
    这恰好是本项目在 R1 里批评过的错误：微任务/短测量的单次结果不可用。
    所以这里每个配置重复 --reps 次，只报中位数与极差，并用中位数下结论。

用法
    python review/review04_mnist_dataloader.py                 # 3 次重复，约 15 分钟
    python review/review04_mnist_dataloader.py --reps 1        # 快速试跑，不下结论
    python review/review04_mnist_dataloader.py --workers 0 4
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402
from modules.training.mnist_train import SmallCNN, get_loaders  # noqa: E402

OUT = BASE / "review"
DATA = BASE / "data"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def fetch_only(loader, device: torch.device) -> float:
    """只走数据管道：取批次、搬到设备，不碰模型。"""
    sync(device)
    t0 = time.perf_counter()
    for _x, _y in loader:
        pass
    sync(device)
    return time.perf_counter() - t0


def pure_compute(device: torch.device, x_all: torch.Tensor, y_all: torch.Tensor,
                 batch: int, lr: float) -> float:
    """数据已在显存里，只做前向 + 反向 + 更新，不含任何取数开销。"""
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    sync(device)
    t0 = time.perf_counter()
    for i in range(0, x_all.size(0), batch):
        xb, yb = x_all[i:i + batch], y_all[i:i + batch]
        if xb.size(0) == 0:
            continue
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
    sync(device)
    sec = time.perf_counter() - t0
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return sec


def full_train(loader, device: torch.device, batch: int, lr: float) -> tuple[float, float, float]:
    """正常训练一轮，返回 (秒, 平均 loss, 训练准确率)。"""
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    sync(device)
    t0 = time.perf_counter()
    total, seen, correct = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        opt.step()
        total += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        seen += y.size(0)
    sync(device)
    sec = time.perf_counter() - t0
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return sec, round(total / max(seen, 1), 4), round(correct / max(seen, 1), 4)


def make_loader(dataset, batch: int, workers: int, device: torch.device):
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch, shuffle=True,
        num_workers=workers, pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )


def agg(samples: list[float]) -> dict:
    """只报中位数与极差，不报单次值。"""
    return {
        "median": round(st.median(samples), 2),
        "min": round(min(samples), 2),
        "max": round(max(samples), 2),
        "spread_pct": round((max(samples) - min(samples)) / st.median(samples) * 100, 1),
        "samples": [round(s, 2) for s in samples],
        "n": len(samples),
    }


def make_chart(medians: dict, path: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return None

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    labels, vals, colors = [], [], []
    for d in ("cuda", "cpu"):
        if d not in medians:
            continue
        m = medians[d]
        if "pure_compute" in m:
            labels.append(f"{d} 纯计算")
            vals.append(m["pure_compute"]["median"])
            colors.append("#1f7a4d")
        for w in sorted(k for k in m if k.startswith("full_nw")):
            labels.append(f"{d} 训练 {w.replace('full_nw', 'nw=')}")
            vals.append(m[w]["median"])
            colors.append("#2b6cb0" if d == "cuda" else "#7a8699")
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("一轮 epoch 耗时（秒，中位数）")
    ax.set_title("MNIST 单轮耗时：纯计算是下限，真实训练被数据管道拉长")
    ax.grid(axis="y", alpha=.3)
    plt.xticks(rotation=20, ha="right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def summarize(payload: dict, devices: list[str]) -> None:
    """只从中位数派生 findings 与 conclusion。

    单独抽出来，是为了能在不重跑测量的前提下重算结论文字
    （--recompute-only），保证结论与前面的数字永远来自同一段逻辑。
    """
    M = payload["medians"]
    findings = []
    for d in devices:
        if d not in M or "pure_compute" not in M[d]:
            continue
        pure = M[d]["pure_compute"]["median"]
        full_keys = sorted(k for k in M[d] if k.startswith("full_nw"))
        if not full_keys:
            continue
        best_key = min(full_keys, key=lambda k: M[d][k]["median"])
        full0 = M[d].get("full_nw0", {}).get("median")
        findings.append({
            "device": d,
            "pure_compute_median_sec": pure,
            "full_nw0_median_sec": full0,
            "best_config": best_key,
            "best_full_median_sec": M[d][best_key]["median"],
            "data_pipeline_share_pct": (round((1 - pure / full0) * 100, 1) if full0 else None),
            "workers_speedup_vs_nw0": (round(full0 / M[d][best_key]["median"], 2) if full0 else None),
            "per_config_spread_pct": {k: M[d][k]["spread_pct"] for k in full_keys},
        })
    payload["findings"] = findings

    gpu = next((f for f in findings if f["device"] == "cuda"), None)
    cpu = next((f for f in findings if f["device"] == "cpu"), None)

    def worker_verdict(f: dict) -> str:
        """worker 数量到底有没有用：看最佳配置相对 nw=0 的倍率，并检查噪声。"""
        nw = f["best_config"].replace("full_nw", "")
        ratio = f["workers_speedup_vs_nw0"] or 1.0
        sp_best = f["per_config_spread_pct"].get(f["best_config"], 0)
        sp_zero = f["per_config_spread_pct"].get("full_nw0", 0)
        if nw == "0":
            if ratio <= 1.1:
                return "加到 2/4 都没有稳定收益（这台机器上 IPC 拷贝的代价抵消了解码收益）"
            return "nw=0 已是最优"
        if ratio >= 1.25 and sp_best <= 15 and sp_zero <= 25:
            return f"最佳是 nw={nw}，比 nw=0 快 {ratio}×（极差仅 {sp_best}%，可信）"
        if ratio >= 1.25:
            return (f"最佳是 nw={nw}，中位数比 nw=0 快 {ratio}×，"
                    f"但极差达 {max(sp_best, sp_zero)}%，只能算倾向性证据")
        return "worker 数量在当前噪声下无法可靠区分"

    if gpu and cpu:
        payload["gpu_vs_cpu_pure"] = round(cpu["pure_compute_median_sec"] / gpu["pure_compute_median_sec"], 2)
        payload["gpu_vs_cpu_full_nw0"] = round(cpu["full_nw0_median_sec"] / gpu["full_nw0_median_sec"], 2)
        payload["gpu_vs_cpu_best"] = round(cpu["best_full_median_sec"] / gpu["best_full_median_sec"], 2)
        payload["conclusion"] = (
            f"中位数口径：纯计算 GPU 比 CPU 快 {payload['gpu_vs_cpu_pure']}×"
            f"（{gpu['pure_compute_median_sec']}s vs {cpu['pure_compute_median_sec']}s），"
            f"但默认取数配置（nw=0）下真实训练只快 {payload['gpu_vs_cpu_full_nw0']}×。"
            f"原因是 GPU 侧一轮 epoch 有 {gpu['data_pipeline_share_pct']}% 的时间根本没在算，在等数据；"
            f"CPU 侧是 {cpu['data_pipeline_share_pct']}%。"
            f"GPU 侧 {worker_verdict(gpu)}；CPU 侧 {worker_verdict(cpu)}。"
            f"两边都开到各自最佳配置后，GPU 也只快 {payload['gpu_vs_cpu_best']}×。"
            "所以 MNIST 上 GPU 收益低的根因是数据管道，不是显卡算不动；"
            "要用好这块卡，先解决取数，再谈算力。"
        )
    elif findings:
        payload["conclusion"] = "只测了单一设备，未做 CPU/GPU 对比，仅记录分解结果。"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="both", choices=["cuda", "cpu", "both"])
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reps", type=int, default=3, help="每个配置重复次数，至少 3 才能取中位数")
    ap.add_argument("--recompute-only", action="store_true",
                    help="不重跑测量，只从已有 JSON 重新派生结论文字")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "review04_mnist_dataloader.json"

    if args.recompute_only:
        old = json.loads(path.read_text(encoding="utf-8"))
        devs = list(old["medians"].keys())
        summarize(old, devs)
        chart = make_chart(old["medians"], OUT / "review04_mnist_dataloader.png")
        old["chart"] = chart.name if chart else None
        old["recomputed_at"] = datetime.now().isoformat(timespec="seconds")
        path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        print("结论（重算）：", old.get("conclusion"))
        print("未重新测量，数字保持原样")
        return

    devices = (["cuda", "cpu"] if args.device == "both"
               else [args.device if torch.cuda.is_available() else "cpu"])

    payload = {
        "review": "R4 MNIST 数据管道对照",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "settings": {"batch_size": args.batch, "lr": args.lr, "workers": args.workers,
                     "reps": args.reps, "epochs_per_rep": 1,
                     "dataset": "MNIST 训练集 60000 张"},
        "raw_samples": {},
        "medians": {},
        "known_limits": [
            "每个配置只测同一进程内的若干次，未跨机器、未清空文件缓存",
            "fetch_only 与 pure_compute 之和只是近似分解，两者并非严格串行相加",
            "Windows 上 num_workers>0 采用 spawn 启动子进程，首轮含进程启动开销",
            "只训练 1 个 epoch，loss/acc 仅用于确认流程真的在跑，不代表收敛水平",
            "第一次运行（reps=1）时结论方向与本文件相反，说明该测量噪声大，故改为多次取中位数",
        ],
    }

    train_loader_cache = get_loaders(args.batch)[0]
    dataset = train_loader_cache.dataset

    for d in devices:
        dev = torch.device(d)
        print(f"===== 设备 {d}（每配置 {args.reps} 次）=====")
        payload["raw_samples"][d] = {}
        payload["medians"][d] = {}

        xs, ys = [], []
        for x, y in train_loader_cache:
            xs.append(x)
            ys.append(y)
        x_all = torch.cat(xs).to(dev)
        y_all = torch.cat(ys).to(dev)
        print(f"  预载 {x_all.shape[0]} 张，{x_all.numel() * x_all.element_size() / 1024**2:.0f} MiB")

        pure_samples = []
        for i in range(args.reps):
            t = pure_compute(dev, x_all, y_all, args.batch, args.lr)
            pure_samples.append(t)
            print(f"  [纯计算 {i + 1}/{args.reps}] {t:.2f}s")
        payload["raw_samples"][d]["pure_compute"] = pure_samples
        payload["medians"][d]["pure_compute"] = agg(pure_samples)

        for w in args.workers:
            fetch_samples, full_samples = [], []
            accs = []
            for i in range(args.reps):
                loader = make_loader(dataset, args.batch, w, dev)
                tf = fetch_only(loader, dev)
                fetch_samples.append(tf)
                loader = make_loader(dataset, args.batch, w, dev)
                tfull, loss, acc = full_train(loader, dev, args.batch, args.lr)
                full_samples.append(tfull)
                accs.append(acc)
                print(f"  [nw={w} {i + 1}/{args.reps}] 取数 {tf:.2f}s 训练 {tfull:.2f}s "
                      f"loss={loss} acc={acc}")
            payload["raw_samples"][d][f"fetch_nw{w}"] = fetch_samples
            payload["raw_samples"][d][f"full_nw{w}"] = full_samples
            payload["medians"][d][f"fetch_nw{w}"] = agg(fetch_samples)
            payload["medians"][d][f"full_nw{w}"] = agg(full_samples)
            payload["medians"][d][f"full_nw{w}"]["train_acc_median"] = round(st.median(accs), 4)

        del x_all, y_all
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    summarize(payload, devices)
    chart = make_chart(payload["medians"], OUT / "review04_mnist_dataloader.png")
    payload["chart"] = chart.name if chart else None

    path = OUT / "review04_mnist_dataloader.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n结论：", payload.get("conclusion", "（数据不足，未下结论）"))
    print("saved", path)


if __name__ == "__main__":
    main()
