#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复核实验 R2：Real-ESRGAN 输出的逐像素一致性与 FP16 溢出根因

三个必须回答的问题：
1. "CPU 与 GPU 画质指标相同" 是否等于 "逐像素一致"？——直接比数组，不比指标。
2. FP16 输出的 NaN/Inf 到底是哪一层、哪一步产生的？
3. 这台 GTX 1660 Ti（Turing，计算能力 7.5）有 Tensor Core，
   那么 "缺少 Tensor Core 所以 FP16 无效" 的说法是否成立？

输出 review/review02_image.json
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from exp02_image_enhance import RRDBNet  # noqa: E402
from lablib import hwinfo, timing  # noqa: E402

WEIGHTS = BASE / "weights" / "RealESRGAN_x4plus.pth"
OUT = BASE / "exp02_outputs"
FP16_MAX = 65504.0


# ------------------------------------------------------------------ 1. 逐像素
def load_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.int16)


def pixel_audit() -> dict:
    a = load_rgb(OUT / "enhanced_cpu_fp32.png")
    b = load_rgb(OUT / "enhanced_gpu_fp32.png")
    if a.shape != b.shape:
        return {"comparable": False, "shape_cpu": a.shape, "shape_gpu": b.shape}

    diff = a.astype(np.int32) - b.astype(np.int32)
    ad = np.abs(diff)
    n_pix = a.shape[0] * a.shape[1]
    n_diff_pix = int((ad.max(axis=2) > 0).sum())
    n_diff_val = int((ad > 0).sum())
    total_val = int(ad.size)
    mse = float((diff.astype(np.float64) ** 2).mean())
    psnr = float("inf") if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 3)

    def digest(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    return {
        "comparable": True,
        "shape": list(a.shape),
        "file_sha256_16": {"cpu": digest(OUT / "enhanced_cpu_fp32.png"),
                           "gpu": digest(OUT / "enhanced_gpu_fp32.png")},
        "bitwise_identical_file": digest(OUT / "enhanced_cpu_fp32.png") == digest(OUT / "enhanced_gpu_fp32.png"),
        "max_abs_diff": int(ad.max()),
        "mean_abs_diff": round(float(ad.mean()), 6),
        "median_abs_diff": float(np.median(ad)),
        "differing_pixels": n_diff_pix,
        "differing_pixels_pct": round(n_diff_pix / n_pix * 100, 4),
        "differing_channel_values": n_diff_val,
        "differing_channel_values_pct": round(n_diff_val / total_val * 100, 4),
        "psnr_between_cpu_and_gpu_db": psnr,
        "histogram_of_abs_diff": {
            "==0": int((ad == 0).sum()),
            "1": int((ad == 1).sum()),
            "2-3": int(((ad >= 2) & (ad <= 3)).sum()),
            "4-15": int(((ad >= 4) & (ad <= 15)).sum()),
            ">=16": int((ad >= 16).sum()),
        },
        "verdict": (
            "逐像素完全一致" if ad.max() == 0 else
            "非逐像素一致：存在可测量但极小的舍入差异"
        ),
    }


# --------------------------------------------------- 2. 逐层数值诊断
def build_model(dtype: torch.dtype, device: str) -> torch.nn.Module:
    m = RRDBNet()
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "params_ema" in sd:
        sd = sd["params_ema"]
    m.load_state_dict(sd, strict=True)
    return m.eval().to(device=device, dtype=dtype)


def weight_stats() -> dict:
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "params_ema" in sd:
        sd = sd["params_ema"]
    hits = []
    mx_all = 0.0
    for k, v in sd.items():
        if v.dtype.is_floating_point:
            mx = float(v.abs().max())
            mx_all = max(mx_all, mx)
            if mx > 1000:
                hits.append({"tensor": k, "max_abs": round(mx, 2)})
    small = [k for k, v in sd.items() if v.dtype.is_floating_point and float(v.abs().max()) < 6e-8]
    return {
        "n_tensors": len(sd),
        "max_abs_weight": round(mx_all, 4),
        "fp16_max": FP16_MAX,
        "headroom_x": round(FP16_MAX / mx_all, 1) if mx_all else None,
        "weights_above_1000": hits[:5],
        "weights_below_fp16_min_normal": len(small),
        "fp16_min_normal": 6.1e-05,
        "note": "fp16 最小正规数 6.1e-05，更小的值会变成次正规数（精度下降但不会溢出）",
    }


def trace_activations(model: torch.nn.Module, x: torch.Tensor, tag: str) -> dict:
    """按执行顺序记录每个子模块输出的 max|·| 与非有限值个数。"""
    recs: list[dict] = []

    def hook(name: str):
        def fn(_m, _i, o):
            t = o[0] if isinstance(o, (tuple, list)) else o
            if not torch.is_tensor(t) or not t.dtype.is_floating_point:
                return
            nonfinite = int((~torch.isfinite(t)).sum())
            recs.append({
                "idx": len(recs),
                "module": name,
                "max_abs": round(float(t.detach().abs().max()), 3) if nonfinite == 0 else None,
                "nonfinite": nonfinite,
            })
        return fn

    handles = []
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.LeakyReLU)):
            handles.append(mod.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            y = model(x)
    finally:
        for h in handles:
            h.remove()

    first_bad = next((r for r in recs if r["nonfinite"] > 0), None)
    finite = [r for r in recs if r["max_abs"] is not None]
    peak = max(finite, key=lambda r: r["max_abs"]) if finite else None
    return {
        "dtype": str(x.dtype).split(".")[-1],
        "n_modules_traced": len(recs),
        "output_nonfinite": int((~torch.isfinite(y)).sum()),
        "output_max_abs": round(float(y.abs().max()), 3) if torch.isfinite(y).all() else None,
        "first_nonfinite_module": first_bad,
        "peak_activation_module": peak,
        "first_12_modules": recs[:12],
        "last_8_modules": recs[-8:],
        "traced_all_nonfinite_modules": [r for r in recs if r["nonfinite"] > 0][:10],
    }


def conv_microbench(device: str = "cuda") -> dict:
    """单个卷积层的 fp32 vs fp16 对照，判断是否真的用上了 Tensor Core 路径。"""
    torch.manual_seed(0)
    res = {}
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        conv = torch.nn.Conv2d(64, 64, 3, 1, 1, bias=True).to(device=device, dtype=dt).eval()
        x = torch.randn(1, 64, 256, 256, device=device, dtype=dt)
        with torch.no_grad():
            samples = timing.bench_wall(lambda: conv(x), 10, 3, device)
        out = conv(x)
        res[str(dt).split(".")[-1]] = {
            **timing.summarize(samples),
            "nonfinite_out": int((~torch.isfinite(out)).sum()),
            "flops": 2 * 1 * 64 * 64 * 9 * 256 * 256,
        }
        del conv, x, out
    torch.cuda.empty_cache()
    return res


def precision_attempts(x_small: torch.Tensor) -> dict:
    """在真实模型上尝试三种低精度路径，记录是否可用、耗时、画质。"""
    res: dict = {}
    ref = None
    with torch.no_grad():
        m32 = build_model(torch.float32, "cuda")
        samples = timing.bench_wall(lambda: m32(x_small), 3, 2, "cuda")
        ref = m32(x_small).float().clamp(0, 1)
        res["fp32"] = {**timing.summarize(samples), "valid": True}
        del m32

    for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        try:
            m = build_model(dt, "cuda")
            # 关键：输入必须同步转成同一种精度，否则报的是类型错误而不是数值错误
            xd = x_small.to(dtype=dt)
            with torch.no_grad():
                out = m(xd)
                vram = hwinfo.vram_state()
                samples = timing.bench_wall(lambda: m(xd), 3, 2, "cuda")
            bad = int((~torch.isfinite(out)).sum())
            rec = {
                **timing.summarize(samples),
                "valid": bad == 0,
                "nonfinite_elements": bad,
                "vram_peak_mib": vram["peak_mib"],
            }
            if bad == 0 and ref is not None:
                o = out.float().clamp(0, 1)
                mse = float(((o - ref) ** 2).mean())
                rec["psnr_vs_fp32_db"] = round(10 * np.log10(1.0 / mse), 3) if mse > 0 else None
                rec["max_abs_diff_vs_fp32"] = round(float((o - ref).abs().max()), 6)
            res[name] = rec
            del m, out
        except Exception as exc:  # noqa: BLE001
            res[name] = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
        torch.cuda.empty_cache()

    # autocast：权重保持 fp32，只让前向走 fp16 计算
    try:
        m = build_model(torch.float32, "cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = m(x_small)
        bad = int((~torch.isfinite(out)).sum())
        res["autocast_fp16"] = {
            "valid": bad == 0,
            "nonfinite_elements": bad,
            "note": "权重 fp32、计算 fp16，输出自动回到 fp32",
        }
        if bad == 0 and ref is not None:
            o = out.float().clamp(0, 1)
            res["autocast_fp16"]["max_abs_diff_vs_fp32"] = round(float((o - ref).abs().max()), 6)
        del m, out
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        res["autocast_fp16"] = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}

    return res


def conv5_probe(x_small: torch.Tensor) -> dict:
    """定点探针：单独把 body.0.rdb1.conv5 拿出来，在多种开关下重算。

    事实前提（由 fp16_trace 与 fp32_trace 给出）：
    - 该层输入最大绝对值约 2.8，权重最大绝对值约 4.8；
    - 输出通道 64、输入通道 192、卷积核 3x3，即每次输出最多累加 1728 项；
    - 极端上界 1728 x 2.8 x 4.8 约 2.3e4，仍小于 fp16 上限 65504。
    因此若 fp16 输出出现 Inf/NaN，就不是"数值太大溢出"，而是计算路径的问题。
    """
    captured: dict = {}

    def grab(_m, inp, _o):
        captured["x"] = inp[0].detach()

    m = build_model(torch.float32, "cuda")
    h = m.body[0].rdb1.conv5.register_forward_hook(grab)
    with torch.no_grad():
        m(x_small.to("cuda").float())
    h.remove()
    conv = m.body[0].rdb1.conv5
    xi = captured["x"]
    res: dict = {
        "input_shape": list(xi.shape),
        "input_max_abs": round(float(xi.abs().max()), 4),
        "input_nonfinite": int((~torch.isfinite(xi)).sum()),
        "weight_max_abs": round(float(conv.weight.detach().abs().max()), 4),
        "receptive_terms_per_output": int(xi.shape[1] * 9),
        "worst_case_bound": round(float(xi.abs().max() * conv.weight.abs().max() * xi.shape[1] * 9), 1),
        "fp16_max": FP16_MAX,
        "runs": {},
    }
    with torch.no_grad():
        ref = conv(xi)

    def run(tag: str, xh, w, b, extra: dict | None = None) -> None:
        try:
            out = F.conv2d(xh, w, b, padding=1)
            torch.cuda.synchronize()
            res["runs"][tag] = {
                "nonfinite": int((~torch.isfinite(out)).sum()),
                "total": int(out.numel()),
                "max_abs": round(float(out.abs().max()), 4) if torch.isfinite(out).all() else None,
                "max_abs_diff_vs_fp32": (
                    round(float((out.float() - ref).abs().max()), 4)
                    if torch.isfinite(out).all() else None
                ),
                **(extra or {}),
            }
        except Exception as exc:  # noqa: BLE001
            res["runs"][tag] = {"error": f"{type(exc).__name__}: {exc}"}

    def toggle(flag: str, value) -> str:
        """当前 PyTorch 版本里某些 cuDNN 开关已被移除，必须如实记录用了哪个。"""
        try:
            setattr(torch.backends.cudnn, flag, value)
            return f"{flag}={value} (applied)"
        except Exception as exc:  # noqa: BLE001
            return f"{flag}={value} (unavailable: {type(exc).__name__})"

    xh = xi.half()
    wh, bh = conv.weight.detach().half(), conv.bias.detach().half()

    res["runs"]["toggle_availability"] = {
        "torch_version": torch.__version__,
        "cudnn_version": torch.backends.cudnn.version(),
        "note": "torch 2.14 已移除 cudnn.allow_fp16_reduced_precision_reduction，故该项无法测试",
    }
    run("fp16_default", xh, wh, bh)

    torch.backends.cudnn.enabled = False
    run("fp16_cudnn_disabled", xh, wh, bh, {"toggle": "cudnn.enabled=False"})
    torch.backends.cudnn.enabled = True

    # 打开 autotune，让 cuDNN 重新挑算法
    old_bench = torch.backends.cudnn.benchmark
    note = toggle("benchmark", True)
    run("fp16_cudnn_benchmark", xh, wh, bh, {"toggle": note})
    torch.backends.cudnn.benchmark = old_bench

    # 强制确定性算法（cuDNN 会挑另一类实现）
    old_det = torch.backends.cudnn.deterministic
    note = toggle("deterministic", True)
    run("fp16_cudnn_deterministic", xh, wh, bh, {"toggle": note})
    torch.backends.cudnn.deterministic = old_det

    # 数值大小是否相关：把输入缩小 16 倍再算，若仍出 NaN 就与幅度无关
    run("fp16_input_scaled_1_16", (xh / 16), wh, bh, {"scale": 0.0625})
    run("fp16_weight_scaled_1_16", xh, (wh / 16), (bh / 16), {"weight_scale": 0.0625})

    # 对照：fp32 计算，证明卷积数学本身没问题
    run("fp32_reference", xi, conv.weight.detach(), conv.bias.detach())

    del m
    torch.cuda.empty_cache()
    return res


def channel_sweep(device: str = "cuda") -> dict:
    """扫描输入通道数：判断 fp16 失败是否与通道数（累加长度）有关。"""
    torch.manual_seed(0)
    out = {}
    for cin in (3, 32, 64, 128, 192, 256):
        rec = {}
        x = torch.randn(1, cin, 128, 128, device=device)
        for dt in (torch.float32, torch.float16):
            conv = torch.nn.Conv2d(cin, 64, 3, 1, 1, bias=True).to(device=device, dtype=dt).eval()
            with torch.no_grad():
                y = conv(x.to(dt))
                s = timing.bench_wall(lambda: conv(x.to(dt)), 5, 2, device)
            rec[str(dt).split(".")[-1]] = {
                "nonfinite": int((~torch.isfinite(y)).sum()),
                "max_abs": round(float(y.abs().max()), 3) if torch.isfinite(y).all() else None,
                "median_ms": timing.summarize(s)["median_ms"],
            }
            del conv, y
        out[str(cin)] = rec
        del x
    torch.cuda.empty_cache()
    return out


def main() -> None:
    payload: dict = {
        "experiment": "R2 图片实验独立复核",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "pixel_audit": pixel_audit(),
        "weight_stats": weight_stats(),
    }

    # 诊断用小图：取一张 128x128 的原图裁剪，4 倍放大后 512x512，速度快且覆盖全网络
    src = Image.open(BASE / "exp02_inputs" / "degraded_input.png").convert("RGB")
    crop = src.crop((0, 0, min(128, src.width), min(128, src.height)))
    x_small = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0)
    x_small = x_small.permute(2, 0, 1).unsqueeze(0).contiguous()

    with torch.no_grad():
        m32 = build_model(torch.float32, "cuda")
        payload["fp32_trace"] = trace_activations(m32, x_small.to("cuda"), "fp32")
        del m32
        torch.cuda.empty_cache()

        m16 = build_model(torch.float16, "cuda")
        payload["fp16_trace"] = trace_activations(m16, x_small.half().to("cuda"), "fp16")
        del m16
        torch.cuda.empty_cache()

    payload["conv5_probe"] = conv5_probe(x_small)
    payload["channel_sweep"] = channel_sweep()
    payload["conv_microbench"] = conv_microbench()
    payload["precision_attempts"] = precision_attempts(x_small.to("cuda"))
    payload["known_limits"] = [
        "逐像素比对只针对已保存的两张 PNG；若源图或权重不同则不可比",
        "逐层诊断用 128x128 裁剪，全图分块推理可能有不同的数值路径",
        "conv_microbench 只覆盖 64→64 3x3 一种形状，不代表全部层",
    ]
    p = BASE / "review" / "review02_image.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    pa = payload["pixel_audit"]
    print(f"pixel: max_abs_diff={pa['max_abs_diff']} diff_px={pa['differing_pixels_pct']}% "
          f"psnr_cpu_vs_gpu={pa['psnr_between_cpu_and_gpu_db']} -> {pa['verdict']}")
    print("weight:", payload["weight_stats"]["max_abs_weight"], "headroom x",
          payload["weight_stats"]["headroom_x"])
    print("fp16 trace first nonfinite:", payload["fp16_trace"]["first_nonfinite_module"])
    print("fp16 trace peak(max_abs):", payload["fp16_trace"]["peak_activation_module"])
    print("conv5 probe:", json.dumps(payload["conv5_probe"]["runs"], ensure_ascii=False, indent=1))
    print("channel sweep:", json.dumps(payload["channel_sweep"], ensure_ascii=False))
    print("conv microbench:", {k: (v["median_ms"], v["nonfinite_out"]) for k, v in payload["conv_microbench"].items()})
    for k, v in payload["precision_attempts"].items():
        print("attempt", k, v.get("valid"), v.get("median_ms"), v.get("nonfinite_elements"), v.get("psnr_vs_fp32_db"))


if __name__ == "__main__":
    main()
