#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验 02：AI 图片增强（Real-ESRGAN x4）CPU / GPU 真实对照实验

设计原则：
- 不依赖 basicsr / facexlib / gfpgan（Python 3.13 + NumPy 2 下兼容性差，且 GFPGAN 含非商业许可条款）。
  这里用与官方 Real-ESRGAN_x4plus 完全一致的 RRDBNet 结构自行实现推理，直接加载官方 .pth 权重。
- 测试素材全部由程序生成，包含高分辨率 ground truth，不使用任何私人照片。
- 原图只读，输出写入独立目录，绝不覆盖输入。
- 所有耗时、显存、画质指标均来自真实运行；失败项写入结果，不伪造。

运行：
    .venv/Scripts/python.exe exp02_image_enhance.py

可选：
    .venv/Scripts/python.exe exp02_image_enhance.py --cpu-repeats 2 --gpu-repeats 5 --tile 0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "exp02_inputs"
OUTPUT_DIR = BASE_DIR / "exp02_outputs"
WEIGHTS_PATH = BASE_DIR / "weights" / "RealESRGAN_x4plus.pth"
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

GT_SIZE = 1024
DEGRADED_SIZE = 256
SCALE = 4


# ---------------------------------------------------------------------------
# 1. 与官方 Real-ESRGAN_x4plus 一致的网络结构（RRDBNet, nf=64, nb=23, gc=32）
# ---------------------------------------------------------------------------
class ResidualDenseBlock(nn.Module):
    """RDB：5 层卷积，每层输出拼接到下一层输入，残差系数 0.2。"""

    def __init__(self, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=True)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=True)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=True)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """三个 RDB 串联，再乘 0.2 加回输入（残差中的残差）。"""

    def __init__(self, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        # 使用官方权重中的键名 rdb1/rdb2/rdb3，保证 strict=True 能加载
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """RealESRGAN_x4plus 主体：23 个 RRDB + 两次最近邻上采样。"""

    def __init__(self, in_nc: int = 3, out_nc: int = 3, nf: int = 64, nb: int = 23, gc: int = 32, sf: int = 4) -> None:
        super().__init__()
        self.sf = sf
        # 键名与官方 BasicSR RRDBNet 一致，便于 strict=True 加载官方权重
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1, bias=True)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fea = self.conv_first(x)
        trunk = self.conv_body(self.body(fea))
        fea = fea + trunk
        fea = self.lrelu(self.conv_up1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.conv_up2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(fea)))
        return out


# ---------------------------------------------------------------------------
# 2. 程序生成测试素材（含 ground truth）
# ---------------------------------------------------------------------------
def make_test_assets() -> dict[str, Any]:
    """生成一张高分辨率合成图，再退化成模糊/压缩/带噪的低清图。"""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261209)

    # 高分辨率 ground truth：渐变背景 + 几何图形 + 细密条纹 + 文字
    yy, xx = np.mgrid[0:GT_SIZE, 0:GT_SIZE].astype(np.float32)
    bg = np.zeros((GT_SIZE, GT_SIZE, 3), dtype=np.float32)
    bg[..., 0] = 40 + 180 * xx / GT_SIZE
    bg[..., 1] = 60 + 120 * yy / GT_SIZE
    bg[..., 2] = 160 - 80 * (xx + yy) / (2 * GT_SIZE)
    gt = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(gt)
    draw.rectangle((120, 120, 500, 500), fill=(230, 40, 40), outline=(255, 255, 0), width=6)
    draw.ellipse((520, 150, 900, 530), fill=(30, 200, 90), outline=(255, 255, 255), width=6)
    for i in range(0, GT_SIZE, 24):
        draw.line((i, 700, i + 10, 980), fill=(20, 20, 20), width=3)
    for i in range(0, GT_SIZE, 16):
        draw.line((640 + i // 4, 620 + i, 1000, 620 + i), fill=(255, 220, 0), width=2)
    draw.text((80, 40), "GPU LAB SYNTHETIC TEST", fill=(255, 255, 255))
    draw.text((80, 560), "edges / stripes / text", fill=(255, 255, 255))
    gt_path = INPUT_DIR / "gt_1024.png"
    gt.save(gt_path)

    # 退化：Bicubic 下采样 -> 轻微模糊 -> JPEG 压缩 -> 高斯噪声
    degraded = gt.resize((DEGRADED_SIZE, DEGRADED_SIZE), Image.BICUBIC)
    degraded = degraded.filter(ImageFilter.GaussianBlur(radius=0.7))
    buf = io.BytesIO()
    degraded.save(buf, format="JPEG", quality=55)
    buf.seek(0)
    degraded = Image.open(buf).convert("RGB")
    arr = np.asarray(degraded).astype(np.float32)
    arr = np.clip(arr + rng.normal(0.0, 6.0, arr.shape), 0, 255).astype(np.uint8)
    degraded = Image.fromarray(arr, "RGB")
    degraded_path = INPUT_DIR / "degraded_input.png"
    degraded.save(degraded_path)

    # Bicubic 基线，供“不花钱的算法”对照
    bicubic_path = OUTPUT_DIR / "baseline_bicubic.png"
    degraded.resize((GT_SIZE, GT_SIZE), Image.BICUBIC).save(bicubic_path)

    return {
        "method": "程序生成的合成图，不含任何私人照片",
        "ground_truth": str(gt_path.name),
        "ground_truth_size": [GT_SIZE, GT_SIZE],
        "degraded_input": str(degraded_path.name),
        "degraded_size": [DEGRADED_SIZE, DEGRADED_SIZE],
        "degradation_steps": [
            f"Bicubic 下采样 {GT_SIZE}->{DEGRADED_SIZE}",
            "GaussianBlur(radius=0.7)",
            "JPEG quality=55",
            "Gaussian noise sigma=6 (seed=20261209)",
        ],
        "input_sha256": hashlib.sha256(degraded_path.read_bytes()).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 3. 推理：支持整图与分块（OOM 自动降 tile）
# ---------------------------------------------------------------------------
@torch.inference_mode()
def infer_tiled(
    model: nn.Module,
    x: torch.Tensor,
    tile: int,
    tile_pad: int = 16,
) -> torch.Tensor:
    """分块推理：每块带 tile_pad 上下文，只取中心区域，拼接后无缝。"""
    _, _, h, w = x.shape
    sf = model.sf
    if tile <= 0 or (h <= tile and w <= tile):
        return model(x)

    out = torch.empty((1, 3, h * sf, w * sf), device=x.device, dtype=x.dtype)
    for iy in range(0, h, tile):
        for ix in range(0, w, tile):
            y0, y1 = max(0, iy - tile_pad), min(h, iy + tile + tile_pad)
            x0, x1 = max(0, ix - tile_pad), min(w, ix + tile + tile_pad)
            crop = x[..., y0:y1, x0:x1]
            pred = model(crop)
            py0, py1 = (iy - y0) * sf, (min(h, iy + tile) - y0) * sf
            px0, px1 = (ix - x0) * sf, (min(w, ix + tile) - x0) * sf
            out[..., iy * sf:min(h, iy + tile) * sf, ix * sf:min(w, ix + tile) * sf] = pred[..., py0:py1, px0:px1]
    return out


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def nvidia_telemetry() -> dict[str, str]:
    """记录 GPU 温度/利用率/功耗；不可用时返回 N/A。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"temperature_C": "N/A", "utilization_percent": "N/A", "power_W": "N/A"}
    try:
        raw = subprocess.check_output(
            [exe, "--query-gpu=temperature.gpu,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=10, stderr=subprocess.STDOUT,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in raw.split(",")]
        return {"temperature_C": parts[0], "utilization_percent": parts[1], "power_W": parts[2]}
    except Exception as exc:  # noqa: BLE001
        return {"temperature_C": "N/A", "utilization_percent": "N/A", "power_W": "N/A", "reason": str(exc)}


# ---------------------------------------------------------------------------
# 4. 画质指标：PSNR / SSIM（自行实现，不装 skimage）
# ---------------------------------------------------------------------------
def to_float_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = torch.mean((a - b) ** 2)
    if mse.item() == 0:
        return float("inf")
    return float((10 * torch.log10(1.0 / mse)).item())


def ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    """单通道全局 SSIM，11x11 高斯窗 sigma=1.5。"""
    x = torch.arange(-5, 6, dtype=torch.float32)
    g = torch.exp(-(x ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = torch.outer(g, g)[None, None, :, :].to(a.device)
    a = a.mean(dim=1, keepdim=True)
    b = b.mean(dim=1, keepdim=True)
    mu_a = F.conv2d(a, kernel, padding=5)
    mu_b = F.conv2d(b, kernel, padding=5)
    mu_a2, mu_b2, mu_ab = mu_a ** 2, mu_b ** 2, mu_a * mu_b
    var_a = F.conv2d(a * a, kernel, padding=5) - mu_a2
    var_b = F.conv2d(b * b, kernel, padding=5) - mu_b2
    cov_ab = F.conv2d(a * b, kernel, padding=5) - mu_ab
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_ab + c1) * (2 * cov_ab + c2)) / ((mu_a2 + mu_b2 + c1) * (var_a + var_b + c2))
    return float(s.mean().item())


# ---------------------------------------------------------------------------
# 5. 单个条件（设备/精度）的真实测量
# ---------------------------------------------------------------------------
def run_condition(
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    weight_sd: dict[str, torch.Tensor],
    x: torch.Tensor,
    gt_t: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "device": device.type,
        "dtype": str(dtype).replace("torch.", ""),
        "status": "ok",
        "error": None,
    }
    try:
        t_load0 = time.perf_counter()
        model = RRDBNet(3, 3, 64, 23, 32, 4)
        model.load_state_dict(weight_sd, strict=True)
        model.eval().to(device=device, dtype=dtype)
        sync(device)
        t_load1 = time.perf_counter()
        result["model_load_sec"] = round(t_load1 - t_load0, 4)

        x_dev = x.to(device=device, dtype=dtype)
        sync(device)

        warmup = args.cpu_warmup if device.type == "cpu" else args.gpu_warmup
        repeats = args.cpu_repeats if device.type == "cpu" else args.gpu_repeats
        tile = args.tile

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.empty_cache()

        oom_retries = 0
        used_tile = tile
        while True:
            try:
                for _ in range(warmup):
                    _ = infer_tiled(model, x_dev, used_tile, args.tile_pad)
                sync(device)
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or device.type != "cuda" or used_tile <= 0:
                    raise
                oom_retries += 1
                used_tile = max(64, used_tile // 2)
                torch.cuda.empty_cache()
                if used_tile == 64 and oom_retries > 6:
                    raise
                print(f"  [{name}] CUDA OOM，自动降低 tile 到 {used_tile}（第 {oom_retries} 次）")

        result["oom_retries"] = oom_retries
        result["tile_used"] = used_tile
        result["warmup"] = warmup
        result["repeats"] = repeats

        times = []
        for _ in range(repeats):
            sync(device)
            t0 = time.perf_counter()
            out = infer_tiled(model, x_dev, used_tile, args.tile_pad)
            sync(device)
            t1 = time.perf_counter()
            times.append(t1 - t0)

        result["times_sec"] = [round(t, 5) for t in times]
        result["mean_sec"] = round(statistics.mean(times), 5)
        result["median_sec"] = round(statistics.median(times), 5)
        result["std_sec"] = round(statistics.pstdev(times), 5)
        result["min_sec"] = round(min(times), 5)

        if device.type == "cuda":
            result["vram_peak_mib"] = round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 2)
            result["vram_reserved_mib"] = round(torch.cuda.memory_reserved(device) / 1024 ** 2, 2)
            result["telemetry_during_test"] = nvidia_telemetry()
        else:
            result["vram_peak_mib"] = "N/A (CPU 无显存)"
            result["vram_reserved_mib"] = "N/A"
            result["telemetry_during_test"] = {"temperature_C": "N/A", "utilization_percent": "N/A", "power_W": "N/A"}

        # 数值有效性检查：fp16 在部分模型上会溢出为 NaN/Inf，不能伪造画质指标
        if not bool(torch.isfinite(out).all().item()):
            result["status"] = "completed_with_invalid_output"
            result["error"] = "输出含 NaN/Inf（fp16 数值溢出），画质指标记为 N/A"
            result["psnr_db"] = "N/A"
            result["ssim"] = "N/A"
            result["output_file"] = None
            print(f"  [{name}] 输出含 NaN/Inf，画质指标记为 N/A")
        else:
            # 画质：GPU fp16 输出先转回 fp32 再比较
            out_f = out.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1)
            gt_c = gt_t[:, :, :out_f.shape[-2], :out_f.shape[-1]]
            result["psnr_db"] = round(psnr(out_f, gt_c), 3)
            result["ssim"] = round(ssim(out_f, gt_c), 5)

            out_img = Image.fromarray(
                (out_f.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8), "RGB"
            )
            out_path = OUTPUT_DIR / f"enhanced_{name}.png"
            out_img.save(out_path)
            result["output_file"] = out_path.name
        del model, x_dev, out
        if "out_f" in locals():
            del out_f
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  [{name}] 失败：{result['error']}")
    return result


# ---------------------------------------------------------------------------
# 6. 前后对比拼图
# ---------------------------------------------------------------------------
def make_comparison(results: list[dict[str, Any]], baseline_path: Path, gt_path: Path) -> Path:
    labels = ["Degraded input", "Bicubic baseline", "CPU FP32", "GPU FP32", "GPU FP16", "Ground truth"]
    by_name = {r.get("name"): r for r in results}

    def output_of(name: str) -> Path:
        fname = by_name.get(name, {}).get("output_file")
        return OUTPUT_DIR / fname if fname else OUTPUT_DIR / "__none__.png"

    paths = [
        INPUT_DIR / "degraded_input.png",
        baseline_path,
        output_of("cpu_fp32"),
        output_of("gpu_fp32"),
        output_of("gpu_fp16"),
        gt_path,
    ]
    cell = 360
    label_h = 34
    canvas = Image.new("RGB", (cell * 3, (cell + label_h) * 2), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    for i, (label, path) in enumerate(zip(labels, paths)):
        col, row = i % 3, i // 3
        px, py = col * cell, row * (cell + label_h)
        if path.exists():
            img = Image.open(path).convert("RGB").resize((cell, cell), Image.BICUBIC)
            canvas.paste(img, (px, py + label_h))
        else:
            draw.rectangle((px, py + label_h, px + cell, py + cell + label_h), fill=(220, 220, 220))
            draw.text((px + 12, py + label_h + 12), "N/A (see results)", fill=(90, 90, 90))
        draw.rectangle((px, py, px + cell, py + label_h), fill=(30, 41, 59))
        draw.text((px + 8, py + 10), label, fill=(255, 255, 255))
    out = OUTPUT_DIR / "comparison_before_after.png"
    canvas.save(out)
    return out


# ---------------------------------------------------------------------------
# 7. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="实验 02：Real-ESRGAN CPU/GPU 图片增强")
    parser.add_argument("--cpu-warmup", type=int, default=1)
    parser.add_argument("--cpu-repeats", type=int, default=2)
    parser.add_argument("--gpu-warmup", type=int, default=2)
    parser.add_argument("--gpu-repeats", type=int, default=5)
    parser.add_argument("--tile", type=int, default=0, help="0=整图；显存不足时自动减半")
    parser.add_argument("--tile-pad", type=int, default=16)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")

    env: dict[str, Any] = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
    }
    if env["cuda_available"]:
        p = torch.cuda.get_device_properties(0)
        env["gpu"] = {
            "name": p.name,
            "compute_capability": f"{p.major}.{p.minor}",
            "vram_gib": round(p.total_memory / 1024 ** 3, 2),
            "sm_count": p.multi_processor_count,
        }
        env["telemetry_at_start"] = nvidia_telemetry()
    else:
        env["gpu"] = None
        env["telemetry_at_start"] = nvidia_telemetry()

    if not WEIGHTS_PATH.exists():
        raise SystemExit(f"缺少模型权重：{WEIGHTS_PATH}\n请从 {MODEL_URL} 下载（约 64 MiB）")

    t0 = time.perf_counter()
    asset_info = make_test_assets()
    gt_path = INPUT_DIR / asset_info["ground_truth"]
    degraded_path = INPUT_DIR / asset_info["degraded_input"]
    gt_t = to_float_tensor(Image.open(gt_path).convert("RGB"))
    x_t = to_float_tensor(Image.open(degraded_path).convert("RGB"))
    t1 = time.perf_counter()
    io_sec = round(t1 - t0, 4)

    # 加载权重（不计入推理耗时）
    t2 = time.perf_counter()
    weight_sd = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    # 官方权重把真正的 state_dict 放在 params_ema 下
    if isinstance(weight_sd, dict) and "params_ema" in weight_sd:
        weight_sd = weight_sd["params_ema"]
    elif isinstance(weight_sd, dict) and "params" in weight_sd:
        weight_sd = weight_sd["params"]
    t3 = time.perf_counter()
    weight_load_sec = round(t3 - t2, 4)

    model_info = {
        "name": "RealESRGAN_x4plus",
        "architecture": "RRDBNet nf=64 nb=23 gc=32 sf=4（与官方结构一致）",
        "source_url": MODEL_URL,
        "file_size_bytes": WEIGHTS_PATH.stat().st_size,
        "sha256": hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest(),
        "code_license": "BSD-3-Clause（Real-ESRGAN 仓库 LICENSE）",
        "weights_license_note": "官方 model_zoo 未对权重单独声明许可，按仓库 LICENSE 理解；商用前请自行确认",
        "face_restore": {
            "enabled": False,
            "reason": "GFPGAN 的 LICENSE 含 DFDNet CC BY-NC-SA 4.0 与 NVIDIA 非商业条款；Python 3.13/NumPy2 兼容性未验证，本轮默认关闭",
        },
    }

    print("=== 环境 ===")
    print(json.dumps(env, ensure_ascii=False, indent=2))

    results: list[dict[str, Any]] = []
    conditions = [
        ("cpu_fp32", torch.device("cpu"), torch.float32),
        ("gpu_fp32", torch.device("cuda:0"), torch.float32),
        ("gpu_fp16", torch.device("cuda:0"), torch.float16),
    ]
    for name, dev, dtype in conditions:
        if dev.type == "cuda" and not env["cuda_available"]:
            results.append({"name": name, "status": "skipped", "error": "CUDA 不可用"})
            continue
        print(f"\n--- 条件 {name} ---")
        rec = run_condition(name, dev, dtype, weight_sd, x_t, gt_t, args)
        results.append(rec)
        if rec["status"] == "ok":
            print(f"  平均 {rec['mean_sec']:.4f}s  PSNR {rec['psnr_db']} dB  SSIM {rec['ssim']}")

    comparison = make_comparison(results, OUTPUT_DIR / "baseline_bicubic.png", gt_path)

    payload = {
        "experiment": "02_image_enhance",
        "measured_at": env["measured_at"],
        "environment": env,
        "model": model_info,
        "input": asset_info,
        "settings": {
            "operation": "4x 超分辨率 + 模糊/压缩/噪声修复",
            "tile_requested": args.tile,
            "tile_pad": args.tile_pad,
            "cpu_warmup": args.cpu_warmup,
            "cpu_repeats": args.cpu_repeats,
            "gpu_warmup": args.gpu_warmup,
            "gpu_repeats": args.gpu_repeats,
            "weight_load_sec": weight_load_sec,
            "image_io_sec": io_sec,
            "core_timing_scope": {
                "includes_model_load": False,
                "includes_file_io": False,
                "includes_host_to_device_transfer": False,
                "gpu_sync_per_repeat": True,
            },
        },
        "conditions": results,
        "comparison_image": comparison.name,
        "known_limitations": [
            "GFPGAN 人脸修复未启用（许可与兼容性原因）",
            "PSNR/SSIM 只衡量与合成 ground truth 的像素/结构相似度，不等于人眼主观感受",
            "CPU 与 GPU 的 fp16 条件不都可用，精度差异已在各条件中标注",
            "分块推理的 tile 由用户指定；OOM 时才自动减半，不主动探测最优 tile",
        ],
    }
    json_path = BASE_DIR / "exp02_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = ["name", "status", "device", "dtype", "mean_sec", "std_sec", "psnr_db", "ssim", "vram_peak_mib", "tile_used", "oom_retries", "error"]
    with (BASE_DIR / "exp02_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    print(f"\n结果：{json_path}")
    print(f"对比图：{comparison}")


if __name__ == "__main__":
    main()
