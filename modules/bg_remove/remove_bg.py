#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 06：AI 背景去除（透明 PNG 输出）+ 无模型降级方案

实际应用场景
    电商白底图制作、证件照换底、素材抠图、视频会议虚拟背景的第一帧处理。

技术原理
    - AI 路径：U-2-Net 输出每个像素"属于主体的概率"（显著度图），
      再用 pymatting 做 Alpha 抠图，把概率图变成边缘平滑的透明度通道；
    - 降级路径：OpenCV GrabCut，用颜色统计迭代区分前景背景，
      需要用户给出大致前景框，不能全自动；
    - 两条路径都只做本地推理，不上传图片。

许可证
    rembg: MIT；U-2-Net 代码与权重: Apache-2.0；pymatting: MIT。

已知限制
    - onnxruntime 当前为 CPU 版本（可用 provider 仅 Azure/CPU），
      因此 GPU 加速路径未验证，需另装 onnxruntime-gpu 并匹配 CUDA 版本；
    - U-2-Net 对"人物/商品"效果最好，对抽象图形会给出近似结果；
    - GrabCut 是交互式算法，自动框选结果不保证正确。

用法
    python modules/bg_remove/remove_bg.py --input exp06_inputs --mode ai
    python modules/bg_remove/remove_bg.py --input exp06_inputs --mode grabcut
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
MODEL_EXPECTED_MB = 176


# ------------------------------------------------------------------ 素材
def make_assets(out: Path) -> list[Path]:
    """生成两张合成"商品图"：圆润主体 + 有明显纹理的背景。"""
    out.mkdir(parents=True, exist_ok=True)
    paths = []

    w, h = 480, 360
    rng = np.random.default_rng(11)
    bg = np.zeros((h, w, 3), np.float32)
    bg[..., 0] = 205 + 25 * np.sin(np.linspace(0, 6, w))[None, :]
    bg[..., 1] = 198 + 18 * np.cos(np.linspace(0, 4, h))[:, None]
    bg[..., 2] = 185 + 12 * rng.random((h, w))
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    d.ellipse([w * 0.30, h * 0.22, w * 0.70, h * 0.80], fill=(196, 62, 58))
    d.ellipse([w * 0.36, h * 0.28, w * 0.48, h * 0.42], fill=(232, 128, 120))
    d.rectangle([w * 0.46, h * 0.16, w * 0.50, h * 0.26], fill=(70, 110, 60))
    p1 = out / "synthetic_product.png"
    im.save(p1)
    paths.append(p1)

    im2 = Image.new("RGB", (400, 300), (238, 240, 244))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([60, 70, 340, 230], fill=(32, 62, 108))
    d2.rectangle([90, 100, 310, 200], fill=(250, 250, 252))
    d2.line([(120, 150), (280, 150)], fill=(200, 40, 40), width=6)
    p2 = out / "synthetic_card.png"
    im2.save(p2)
    paths.append(p2)
    return paths


# ------------------------------------------------------------------ 抠图
def ai_cutout(img: Image.Image, session) -> tuple[Image.Image, dict]:
    from rembg import remove

    t0 = time.perf_counter()
    rgba = remove(img.convert("RGBA"), session=session)
    cost = time.perf_counter() - t0
    return rgba, {"mode": "ai_u2net", "seconds": round(cost, 4)}


def grabcut_cutout(img: Image.Image) -> tuple[Image.Image, dict]:
    """OpenCV GrabCut 降级方案：自动取中心 60% 作为前景提示。"""
    import cv2

    t0 = time.perf_counter()
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.2), int(h * 0.15), int(w * 0.6), int(h * 0.7))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(arr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    rgba = np.dstack([arr, alpha])
    cost = time.perf_counter() - t0
    return Image.fromarray(rgba, "RGBA"), {
        "mode": "opencv_grabcut", "seconds": round(cost, 4),
        "hint_rect": list(rect), "note": "自动框选，非全自动语义分割",
    }


def checker_preview(rgba: Image.Image) -> Image.Image:
    """把透明图铺到棋盘格上，肉眼才能看出边缘是否干净。"""
    w, h = rgba.size
    tile = 16
    board = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    board[(yy // tile + xx // tile) % 2 == 0] = 235
    board[(yy // tile + xx // tile) % 2 == 1] = 205
    fg = np.asarray(rgba.convert("RGBA"), np.float32)
    a = fg[..., 3:4] / 255.0
    out = fg[..., :3] * a + board * (1 - a)
    return Image.fromarray(out.astype(np.uint8), "RGB")


def alpha_stats(rgba: Image.Image) -> dict:
    a = np.asarray(rgba)[..., 3]
    total = a.size
    hard_fg = int((a >= 250).sum())
    hard_bg = int((a <= 5).sum())
    soft = total - hard_fg - hard_bg
    return {
        "foreground_pct": round(hard_fg / total * 100, 2),
        "background_pct": round(hard_bg / total * 100, 2),
        "soft_edge_pct": round(soft / total * 100, 2),
        "mean_alpha_of_soft": round(float(a[(a > 5) & (a < 250)].mean()), 2) if soft else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="AI 背景去除")
    ap.add_argument("--input", default="exp06_inputs")
    ap.add_argument("--out", default="exp06_outputs")
    ap.add_argument("--mode", default="ai", choices=["ai", "grabcut", "both"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    in_dir = Path(args.input)
    if not in_dir.exists():
        make_assets(in_dir)
    files = sorted(p for p in in_dir.glob("*.png"))
    if args.limit:
        files = files[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "experiment": "06 AI 背景去除",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "model": {
            "name": "u2net",
            "source_url": MODEL_URL,
            "expected_size_mb": MODEL_EXPECTED_MB,
            "code_license": "U-2-Net Apache-2.0 / rembg MIT / pymatting MIT",
        },
        "backend": {},
        "records": [],
        "known_limits": [
            "GrabCut 使用固定中心矩形作为前景提示，属于交互式算法，结果不保证正确",
            "U-2-Net 对合成图形是分布外输入，分割质量不代表真实人像/商品效果",
            "alpha 覆盖率只能说明尺寸，不能说明分割是否正确，必须看预览图",
        ],
    }

    session = None
    if args.mode in ("ai", "both"):
        import onnxruntime as ort

        payload["backend"] = {
            "onnxruntime": ort.__version__,
            "providers_available": ort.get_available_providers(),
            "gpu_path": "未验证",
            "gpu_blocker": (
                "当前安装的是 CPU 版 onnxruntime，provider 列表中没有 "
                "CUDAExecutionProvider；GPU 推理需安装 onnxruntime-gpu 并匹配 CUDA/cuDNN 版本"
            ),
        }
        try:
            from rembg import new_session

            t0 = time.perf_counter()
            session = new_session("u2net")
            payload["model"]["session_load_sec"] = round(time.perf_counter() - t0, 3)
            cache = Path.home() / ".u2net" / "u2net.onnx"
            if cache.exists():
                payload["model"]["local_size_mb"] = round(cache.stat().st_size / 1024 ** 2, 1)
                payload["model"]["sha256_16"] = hashlib.sha256(cache.read_bytes()).hexdigest()[:16]
                payload["model"]["cache_path"] = "~/.u2net/u2net.onnx"
        except Exception as exc:  # noqa: BLE001
            payload["model"]["blocked"] = f"{type(exc).__name__}: {exc}"
            print("模型加载失败，AI 路径不可用：", exc)
            session = None

    for p in files:
        t0 = time.perf_counter()
        img = Image.open(p)
        img.load()
        read_sec = time.perf_counter() - t0
        row: dict[str, Any] = {"input": p.name, "size": list(img.size), "read_sec": round(read_sec, 4)}

        modes = ["ai"] if args.mode == "ai" else (["grabcut"] if args.mode == "grabcut" else ["ai", "grabcut"])
        for mode in modes:
            if mode == "ai":
                if session is None:
                    row["ai"] = {"status": "blocked", "reason": "u2net 模型不可用"}
                    continue
                rgba, meta = ai_cutout(img, session)
            else:
                rgba, meta = grabcut_cutout(img)
            tag = "cutout_ai_" if mode == "ai" else "cutout_grabcut_"
            out_png = out_dir / f"{p.stem}_{tag}rgba.png"
            rgba.save(out_png)
            checker_preview(rgba).save(out_dir / f"{p.stem}_{tag}preview.png")
            row[mode] = {
                "status": "ok", **meta,
                "seconds": meta["seconds"],
                "output": out_png.name,
                "output_bytes": out_png.stat().st_size,
                "alpha": alpha_stats(rgba),
            }
        payload["records"].append(row)
        print(json.dumps(row, ensure_ascii=False)[:220])

    payload["telemetry_after"] = hwinfo.telemetry()
    (out_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_dir / "results.json")


if __name__ == "__main__":
    main()
