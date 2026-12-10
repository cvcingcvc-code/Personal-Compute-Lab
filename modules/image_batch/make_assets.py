#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成实验 05 的测试素材：全部由程序绘制，不含任何真实照片或隐私内容。

设计意图：
- scene_a/b：模拟"风景照"，有平滑渐变（考验去噪）与锐利边缘（考验超分）；
- text_card：含小字号文字，用来看清放大后的可读性提升；
- noise_flat：纯噪声图，专门给去噪实验用。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[2] / "exp05_inputs"


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def scene(w: int, h: int, seed: int) -> Image.Image:
    """渐变天空 + 山体 + 太阳，边缘锐利，适合评估放大算法。"""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h)[:, None]
    sky = np.stack([
        120 + 90 * (1 - y) + 0 * y,
        150 + 70 * (1 - y) + 0 * y,
        200 + 45 * (1 - y) + 0 * y,
    ], axis=2) * np.ones((1, w, 1))
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)

    d.ellipse([w * 0.72, h * 0.12, w * 0.88, h * 0.34], fill=(255, 236, 170))
    for i, (base, color) in enumerate([
        (0.62, (60, 90, 70)), (0.72, (45, 70, 55)), (0.84, (30, 50, 40)),
    ]):
        pts = [(0, h)]
        for k in range(0, 11):
            x = w * k / 10
            yy = h * (base - 0.10 * np.sin(k * 1.3 + i) - 0.05 * rng.random())
            pts.append((x, yy))
        pts.append((w, h))
        d.polygon(pts, fill=color)
    d.rectangle([w * 0.06, h * 0.70, w * 0.14, h * 0.86], fill=(240, 240, 245))
    d.polygon([(w * 0.04, h * 0.70), (w * 0.10, h * 0.62), (w * 0.16, h * 0.70)], fill=(180, 60, 60))
    for k in range(6):
        d.line([(w * 0.2 + k * w * 0.12, h * 0.9), (w * 0.2 + k * w * 0.12, h * 0.95)],
               fill=(220, 220, 210), width=max(1, w // 200))
    return img


def text_card(w: int, h: int) -> Image.Image:
    img = Image.new("RGB", (w, h), (250, 250, 248))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, h // 5], fill=(28, 60, 110))
    d.text((w * 0.04, h * 0.05), "GPU 实验室 · 清晰度测试卡", font=font(max(12, h // 14)),
           fill=(255, 255, 255))
    body = [
        "小字号文本在放大后是否能辨认，是超分辨率最直观的检验。",
        "The quick brown fox jumps over the lazy dog 0123456789.",
        "锐利边缘、细线、渐变三类细节会被不同算法区别对待。",
    ]
    for i, line in enumerate(body):
        d.text((w * 0.05, h * (0.3 + i * 0.16)), line, font=font(max(8, h // 26)), fill=(30, 30, 34))
    for k in range(12):
        x = w * (0.05 + k * 0.078)
        d.line([(x, h * 0.82), (x, h * 0.94)], fill=(40, 40, 40), width=1)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    items = {
        "scene_a.png": scene(360, 270, 1),
        "scene_b.png": scene(320, 240, 7),
        "text_card.png": text_card(360, 270),
    }
    # 低清 + 噪声版本，模拟真实"糊图"
    rng = np.random.default_rng(3)
    for name, im in items.items():
        im.save(OUT / name)
        meta[name] = {"size": im.size, "source": "程序绘制"}
    low = items["scene_b.png"].resize((160, 120), Image.BICUBIC)
    arr = np.asarray(low, dtype=np.float32) + rng.normal(0, 7, (120, 160, 3))
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").save(OUT / "scene_b_lowres_noisy.png")
    meta["scene_b_lowres_noisy.png"] = {"size": [160, 120], "source": "程序绘制 + 高斯噪声 sigma=7"}

    flat = np.full((200, 260, 3), 128, dtype=np.float32) + rng.normal(0, 12, (200, 260, 3))
    Image.fromarray(np.clip(flat, 0, 255).astype(np.uint8), "RGB").save(OUT / "noise_flat.png")
    meta["noise_flat.png"] = {"size": [260, 200], "source": "常数底 + 高斯噪声 sigma=12"}

    (OUT / "assets.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in sorted(OUT.glob("*.png")):
        print(p.name, Image.open(p).size)


if __name__ == "__main__":
    main()
