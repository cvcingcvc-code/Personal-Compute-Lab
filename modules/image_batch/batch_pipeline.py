#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 05：图片批量处理流水线（增强 / 去噪 / 缩放 / 格式转换）

实际应用场景
    电商商品图批量出图、老照片批量修复、素材统一尺寸与格式、
    批量压缩以减小 CDN 成本。

技术原理
    - 超分增强：Real-ESRGAN 的 RRDBNet（23 个 RRDB 残差密集块 + 两次最近邻上采样放大 4 倍）
    - 去噪：OpenCV 非局部均值（比较每个像素周围的小块相似度，取相似块平均）
    - 缩放：Lanczos 重采样（用 sinc 函数做插值核，比双线性更锐利）
    - 格式转换：编码器换成有损（JPEG/WebP）以换体积，质量参数可调

成本与局限
    - 超分是唯一用 GPU 的步骤，其余都是 CPU 上的确定性图像运算；
    - 全程不覆盖原文件，输出文件名自动加后缀；
    - 显存不足时自动把分块尺寸减半重试，并把重试次数写进结果。

用法
    python modules/image_batch/batch_pipeline.py --input exp02_inputs --device cuda
    python modules/image_batch/batch_pipeline.py --input 我的图片目录 --ops denoise,resize --width 1280
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from exp02_image_enhance import RRDBNet, infer_tiled  # noqa: E402
from lablib import hwinfo, timing  # noqa: E402

WEIGHTS = BASE / "weights" / "RealESRGAN_x4plus.pth"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


# ------------------------------------------------------------------ 模型
def load_model(device: torch.device) -> torch.nn.Module:
    model = RRDBNet()
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "params_ema" in sd:
        sd = sd["params_ema"]
    model.load_state_dict(sd, strict=True)
    return model.eval().to(device=device, dtype=torch.float32)


# ------------------------------------------------------------------ 单项操作
def op_enhance(model: torch.nn.Module, img: Image.Image, device: torch.device,
               tile: int, scale_out: int | None, stages: dict[str, float]) -> tuple[Image.Image, dict]:
    """Real-ESRGAN 4 倍超分；scale_out 用于把结果再缩到指定倍数。"""
    t0 = time.perf_counter()
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    stages["preprocess"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = x.to(device=device, dtype=torch.float32)
    timing.sync(device)
    stages["host_to_device"] = time.perf_counter() - t0

    info: dict[str, Any] = {"tile_used": tile, "oom_retries": 0}
    cur_tile = tile
    with torch.no_grad():
        for attempt in range(4):
            try:
                t0 = time.perf_counter()
                out = infer_tiled(model, x, cur_tile, 16)
                timing.sync(device)
                stages["compute"] = time.perf_counter() - t0
                info["tile_used"] = cur_tile
                break
            except torch.cuda.OutOfMemoryError:
                if attempt == 3:
                    raise
                cur_tile = max(64, cur_tile // 2)
                info["oom_retries"] += 1
                info.setdefault("oom_reductions", []).append(cur_tile)
                torch.cuda.empty_cache()

    t0 = time.perf_counter()
    out = out.clamp(0, 1).to("cpu", torch.float32)
    stages["device_to_host"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    res = Image.fromarray((out.squeeze(0).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), "RGB")
    if scale_out:
        w = int(round(img.width * scale_out))
        h = int(round(img.height * scale_out))
        if (w, h) != res.size:
            res = res.resize((w, h), Image.LANCZOS)
    stages["postprocess"] = time.perf_counter() - t0
    info["output_size"] = list(res.size)
    return res, info


def op_denoise(img: Image.Image, stages: dict[str, float], strength: float) -> tuple[Image.Image, dict]:
    """非局部均值去噪。没有 OpenCV 时退回 PIL 中值滤波，并如实标注。"""
    t0 = time.perf_counter()
    arr = np.asarray(img.convert("RGB"))
    try:
        import cv2

        h = max(1, int(round(strength * 10)))
        out = cv2.fastNlMeansDenoisingColored(arr, None, h, h, 7, 21)
        method = "opencv_fastNlMeans(h=%d)" % h
    except ImportError:
        from PIL import ImageFilter

        out = np.asarray(img.convert("RGB").filter(ImageFilter.MedianFilter(3)))
        method = "pillow_median3_fallback"
    stages["compute"] = stages.get("compute", 0.0) + (time.perf_counter() - t0)
    return Image.fromarray(out, "RGB"), {"denoise_method": method}


def op_resize(img: Image.Image, width: int | None, height: int | None,
              stages: dict[str, float]) -> tuple[Image.Image, dict]:
    t0 = time.perf_counter()
    w, h = img.size
    if width and not height:
        height = int(round(h * width / w))
    elif height and not width:
        width = int(round(w * height / h))
    out = img.resize((width or w, height or h), Image.LANCZOS)
    stages["compute"] = stages.get("compute", 0.0) + (time.perf_counter() - t0)
    return out, {"resize_from": [w, h], "resize_to": list(out.size), "filter": "lanczos"}


# ------------------------------------------------------------------ 主流程
def process_one(path: Path, args, model, device) -> dict:
    stages: dict[str, float] = {}
    rec: dict[str, Any] = {"input": path.name, "input_bytes": path.stat().st_size}

    t0 = time.perf_counter()
    img = Image.open(path)
    img.load()
    stages["read_decode"] = time.perf_counter() - t0
    rec["input_size"] = list(img.size)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    cur = img
    extra: dict[str, Any] = {}
    for op in ops:
        if op == "enhance":
            cur, info = op_enhance(model, cur, device, args.tile, args.scale_out, stages)
            extra.update(info)
        elif op == "denoise":
            cur, info = op_denoise(cur, stages, args.denoise_strength)
            extra.update(info)
        elif op == "resize":
            cur, info = op_resize(cur, args.width, args.height, stages)
            extra.update(info)
        elif op == "convert":
            extra["convert_to"] = args.format
        else:
            raise SystemExit(f"未知操作：{op}")

    if args.format:
        fmt, ext = args.format.upper(), "." + args.format.lower()
    else:
        fmt, ext = (img.format or "PNG"), path.suffix

    t0 = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_{'_'.join(ops)}{ext}"
    save_kw: dict[str, Any] = {}
    if fmt in ("JPEG", "JPG"):
        save_kw = {"quality": args.quality, "optimize": True}
        cur = cur.convert("RGB")
    elif fmt == "WEBP":
        save_kw = {"quality": args.quality, "method": 4}
    cur.save(out_path, fmt, **save_kw)
    stages["write"] = time.perf_counter() - t0

    rec.update(extra)
    rec["output"] = out_path.name
    rec["output_bytes"] = out_path.stat().st_size
    rec["output_size"] = list(cur.size)
    rec["ops"] = ops
    rec["stages_ms"] = {k: round(v * 1e3, 2) for k, v in stages.items()}
    rec["total_ms"] = round(sum(stages.values()) * 1e3, 2)
    rec["size_change_pct"] = round((rec["output_bytes"] / rec["input_bytes"] - 1) * 100, 1)
    if device.type == "cuda":
        rec["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2)
    return rec


def contact_sheet(records: list[dict], in_dir: Path, out_dir: Path, out_path: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    n = len(records)
    fig, axes = plt.subplots(n, 2, figsize=(9, 3.4 * n))
    if n == 1:
        axes = np.array([axes])
    for i, r in enumerate(records):
        for j, key in enumerate(("input", "output")):
            ax = axes[i][j]
            p = (in_dir / r[key]) if key == "input" else (out_dir / r[key])
            if p.exists():
                ax.imshow(Image.open(p).convert("RGB"))
            ax.set_title(("原图 " if j == 0 else "处理后 ") + p.name, fontsize=9)
            ax.axis("off")
    fig.suptitle("批量图片处理前后对比", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="批量图片处理")
    ap.add_argument("--input", default="exp02_inputs", help="输入目录，或单个图片路径")
    ap.add_argument("--out", default="exp05_outputs")
    ap.add_argument("--ops", default="enhance", help="逗号分隔：enhance,denoise,resize,convert")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tile", type=int, default=256, help="分块尺寸，0 表示整图")
    ap.add_argument("--scale-out", type=int, default=None, help="最终输出相对原图的倍数")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--format", default=None, help="png/jpeg/webp")
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--denoise-strength", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.input)
    files = ([src] if src.is_file() else
             sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"未找到图片：{args.input}")
    in_dir = src.parent if src.is_file() else src

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type == "cpu":
        print("警告：CUDA 不可用，已降级到 CPU")

    ops = [o.strip() for o in args.ops.split(",")]
    model = load_model(device) if "enhance" in ops else None

    records = []
    print(f"共 {len(files)} 张，设备 {device.type}，操作 {ops}")
    for p in files:
        rec = process_one(p, args, model, device)
        records.append(rec)
        print(f"  {p.name:32s} {rec['total_ms']:9.1f} ms  输出 {rec['output_size']}")

    totals = [r["total_ms"] for r in records]
    payload = {
        "experiment": "05 图片批量处理",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "settings": {
            "ops": ops, "device": str(device), "tile": args.tile,
            "scale_out": args.scale_out, "format": args.format, "quality": args.quality,
            "tile_pad": 16, "dtype": "float32",
            "n_images": len(files), "warmup": "每个进程只加载一次模型，首张包含首次调用开销",
        },
        "summary": {
            "total_ms": round(sum(totals), 1),
            "per_image_mean_ms": round(statistics.fmean(totals), 1),
            "per_image_median_ms": round(statistics.median(totals), 1),
            "images_per_minute": round(60000 / statistics.fmean(totals), 2),
            "input_bytes_total": sum(r["input_bytes"] for r in records),
            "output_bytes_total": sum(r["output_bytes"] for r in records),
        },
        "records": records,
        "telemetry_after": hwinfo.telemetry(),
        "known_limits": [
            "首张图片包含模型首次调用的库初始化开销，均值会略高",
            "阶段耗时按顺序相加，不含 Python 解释器与操作系统调度抖动",
            "显存峰值为单张处理期间的分配峰值，不含模型常驻权重之外的开销",
        ],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["input", "input_bytes", "input_size", "output", "output_bytes", "output_size",
                  "total_ms", "size_change_pct", "vram_peak_mib", "tile_used", "denoise_method"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    sheet = contact_sheet(records, in_dir, out, out / "batch_contact_sheet.png")
    print(f"汇总：{payload['summary']}")
    print(f"输出目录：{out}  对比图：{sheet}")


if __name__ == "__main__":
    main()
