#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 14：算力成本计算器

把前几个实验的真实耗时，乘上电费、硬件折旧、人工，算出"每个任务到底花多少钱"。
所有输入分成三类，输出里必须标注清楚：
    measured  实测（来自本机真实运行，见各 results.json）
    assumed   假设（电价、硬件价格、折旧年限、人工，由用户输入）
    estimate  估算（由上面两类相乘得到）

重要：收入是模拟，不是承诺；不构成任何商业建议。

用法
    python modules/cost/cost_model.py --price-per-kwh 0.6 --gpu-price 2000 --service-price 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

OUT = BASE / "exp14_outputs"


def load(path: str) -> dict | None:
    p = BASE / path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def measured_tasks() -> tuple[list[dict], list[str]]:
    """从各实验结果里抽取真实的单次耗时（秒）。缺失的记为 None，绝不编造。"""
    tasks: list[dict] = []
    missing: list[str] = []

    batch = load("exp05_outputs/results.json")
    if batch:
        tasks.append({
            "name": "单张图片超分(360×270→4×)", "device": "GPU",
            "seconds": round(batch["summary"]["per_image_median_ms"] / 1000, 3),
            "source": "exp05_outputs/results.json",
        })
        tasks.append({
            "name": "单张图片批量流水线(去噪+缩放)", "device": "CPU",
            "seconds": round(load("exp05_outputs_webp/results.json")["summary"]["per_image_median_ms"] / 1000, 3),
            "source": "exp05_outputs_webp/results.json",
        })
    else:
        missing.append("exp05 批量图片")

    bg = load("exp06_outputs/results.json")
    if bg:
        for r in bg["records"]:
            for mode in ("ai", "grabcut"):
                if mode in r and r[mode].get("status") == "ok":
                    tasks.append({
                        "name": f"抠图({mode})-{r['input']}", "device": "CPU",
                        "seconds": r[mode]["seconds"], "source": "exp06_outputs/results.json",
                    })
    else:
        missing.append("exp06 抠图")

    asr = load("review/review03_whisper.json")
    if asr:
        for r in asr["results"]:
            if r["model"] == "base" and r["audio_sec"] == 24:
                tasks.append({"name": "语音转录 base/24s", "device": "GPU",
                              "seconds": round(r["cuda"]["e2e"]["median_ms"] / 1000, 3),
                              "source": "review/review03_whisper.json"})
                tasks.append({"name": "语音转录 base/24s", "device": "CPU",
                              "seconds": round(r["cpu"]["e2e"]["median_ms"] / 1000, 3),
                              "source": "review/review03_whisper.json"})
    else:
        missing.append("Whisper 多长度实验")

    vsr = load("exp07_outputs/results.json")
    if vsr:
        tasks.append({"name": "视频超分 720p 单帧(分块192)", "device": "GPU",
                      "seconds": vsr["infer_mean_sec"], "source": "exp07_outputs/results.json"})
    else:
        missing.append("exp07 视频超分")

    enc = load("exp03_results.json")
    if enc:
        for r in enc["conditions"]:
            if r.get("status") == "ok" and "720p" in r["name"]:
                tasks.append({"name": f"视频编码720p-{r['name']}", "device":
                              "GPU" if "nvenc" in r["name"].lower() else "CPU",
                              "seconds": round(r["mean_sec"], 3), "source": "exp03_results.json"})
    else:
        missing.append("exp03 视频编码")

    return tasks, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-per-kwh", type=float, default=0.6)
    ap.add_argument("--gpu-price", type=float, default=2000)
    ap.add_argument("--gpu-life-hours", type=float, default=6000)
    ap.add_argument("--system-price", type=float, default=7000)
    ap.add_argument("--system-life-hours", type=float, default=12000)
    ap.add_argument("--gpu-power-w", type=float, default=32, help="默认取实测游戏/推理典型值")
    ap.add_argument("--cpu-power-w", type=float, default=45)
    ap.add_argument("--labor-yuan-per-hour", type=float, default=50)
    ap.add_argument("--manual-minutes-per-batch", type=float, default=5)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--service-price", type=float, default=1.0, help="对外报价（元/张），模拟用")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tasks, missing = measured_tasks()

    gpu_depreciation_per_hour = args.gpu_price / args.gpu_life_hours
    sys_depreciation_per_hour = args.system_price / args.system_life_hours
    cost_rows = []
    for t in tasks:
        power = args.gpu_power_w if t["device"] == "GPU" else args.cpu_power_w
        hours = t["seconds"] / 3600
        elec = power / 1000 * hours * args.price_per_kwh
        dep = (gpu_depreciation_per_hour if t["device"] == "GPU" else 0) * hours + \
              sys_depreciation_per_hour * hours
        labor = args.labor_yuan_per_hour * (args.manual_minutes_per_batch / 60) / max(1, args.batch_size)
        total = elec + dep + labor
        cost_rows.append({
            "task": t["name"], "device": t["device"], "seconds": t["seconds"],
            "electricity_yuan": round(elec, 6),
            "depreciation_yuan": round(dep, 6),
            "labor_yuan": round(labor, 6),
            "total_yuan": round(total, 6),
            "cost_per_1000_yuan": round(total * 1000, 3),
            "source": t["source"],
        })

    gpu_rows = [r for r in cost_rows if r["device"] == "GPU" and "图片" in r["task"]]
    cpu_rows = [r for r in cost_rows if r["device"] == "CPU" and "图片" in r["task"]]

    payload = {
        "experiment": "14 算力成本分析",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "inputs": {
            "kind": "assumed",
            "price_per_kwh": args.price_per_kwh,
            "gpu_price_yuan": args.gpu_price, "gpu_life_hours": args.gpu_life_hours,
            "system_price_yuan": args.system_price, "system_life_hours": args.system_life_hours,
            "gpu_power_w": args.gpu_power_w, "cpu_power_w": args.cpu_power_w,
            "labor_yuan_per_hour": args.labor_yuan_per_hour,
            "manual_minutes_per_batch": args.manual_minutes_per_batch,
            "batch_size": args.batch_size,
            "service_price_yuan": args.service_price,
        },
        "measured_tasks": tasks,
        "costs": cost_rows,
        "missing_sources": missing,
        "scenarios": {},
        "notes": [
            "电力与折旧按设备占用小时数线性分摊，未考虑待机与空闲损耗",
            "人工按每批固定分钟数折算到单件，batch 越大单件人工越低",
            "收入为模拟：单价 × 数量，不构成盈利承诺",
            "GPU 功耗默认 32 W 取自本机 nvidia-smi 实测读数，非连续峰值",
        ],
    }

    if gpu_rows:
        r = gpu_rows[0]
        qty = 1000
        revenue = qty * args.service_price
        cost = r["cost_per_1000_yuan"]
        payload["scenarios"]["1000张图片_GPU"] = {
            "quantity": qty,
            "revenue_yuan": round(revenue, 2),
            "cost_yuan": round(cost, 2),
            "gross_margin_yuan": round(revenue - cost, 2),
            "gross_margin_pct": round((revenue - cost) / revenue * 100, 2) if revenue else None,
            "hours_needed": round(qty * r["seconds"] / 3600, 2),
            "kind": "收入与利润为模拟值，成本含实测耗时",
        }
    if gpu_rows and cpu_rows:
        payload["speed_vs_cost"] = {
            "gpu_seconds": gpu_rows[0]["seconds"], "cpu_seconds": cpu_rows[0]["seconds"],
            "gpu_cost": gpu_rows[0]["total_yuan"], "cpu_cost": cpu_rows[0]["total_yuan"],
            "note": "GPU 更快但折旧成本更高；批量越大，折旧被摊薄越多",
        }

    (OUT / "cost_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown 摘要，便于直接贴进报告
    lines = ["# 算力成本分析（真实耗时 + 假设单价）", "",
             f"电价 {args.price_per_kwh} 元/度，显卡 {args.gpu_price:.0f} 元，"
             f"折旧年限按 {args.gpu_life_hours:.0f} 小时计。", "",
             "| 任务 | 设备 | 耗时(s) | 电费(元) | 折旧(元) | 人工(元) | 合计(元) | 每千次(元) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in cost_rows:
        lines.append(f"| {r['task']} | {r['device']} | {r['seconds']} | {r['electricity_yuan']:.5f} | "
                     f"{r['depreciation_yuan']:.5f} | {r['labor_yuan']:.5f} | {r['total_yuan']:.5f} | "
                     f"{r['cost_per_1000_yuan']:.2f} |")
    if "1000张图片_GPU" in payload["scenarios"]:
        s = payload["scenarios"]["1000张图片_GPU"]
        lines += ["", "## 模拟：1000 张图片", "",
                  f"- 报价 {args.service_price} 元/张 → 收入 {s['revenue_yuan']} 元（模拟）",
                  f"- 成本 {s['cost_yuan']} 元（含实测耗时）",
                  f"- 毛利 {s['gross_margin_yuan']} 元，毛利率 {s['gross_margin_pct']}%（模拟）",
                  f"- 需要机器连续运行 {s['hours_needed']} 小时"]
    if missing:
        lines += ["", "## 数据缺口（未编造）", *[f"- 缺少 {m} 的结果文件，相关任务未计入" for m in missing]]
    (OUT / "cost_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(payload["scenarios"], ensure_ascii=False, indent=1))
    print(f"任务数 {len(cost_rows)}  缺口 {missing}")
    print("saved", OUT / "cost_report.json")


if __name__ == "__main__":
    main()
