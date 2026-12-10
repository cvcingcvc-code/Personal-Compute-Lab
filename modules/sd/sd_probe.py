#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 15：Stable Diffusion 小模型文生图 + ComfyUI 可行性评估

技术原理（零基础版）
    扩散模型的学习目标是"去噪"：训练时给清晰图片不断加噪，让网络学会
    "看到一张糊图，预测出里面有多少噪声"。生成时反过来，从纯随机噪声开始，
    一步步减掉预测到的噪声，几十步后就浮现出一张图。
    文本通过 CLIP 文本编码器变成向量，以"交叉注意力"的方式注入 UNet，
    所以提示词能控制画面内容。

6 GB 显存能不能跑
    SD1.5 的 UNet 约 8.6 亿参数：
      fp32 → 3.4 GB，fp16 → 1.7 GB，加上 VAE 与文本编码器约 0.5~1 GB，
      再留出注意力计算的临时显存，512×512 出图在 6 GB 上属于"能跑但没余量"。
    注意模型本身还要占 CPU 内存与磁盘，首次使用需下载数 GB 权重。

ComfyUI 集成可行性（本机结论）
    ComfyUI 是节点式前端，通过 HTTP/队列调用本地模型，适合做可编排的流水线。
    它需要单独的 Python 环境与自定义节点，和本项目的"实验注册表 + REST"架构
    可以共存：本项目负责测量与教学，ComfyUI 负责复杂生成流程。
    本机未安装 ComfyUI，因此只做接口层可行性判断，不声称已集成。

局限
    - 若模型仓库需要登录授权（gated），脚本会明确记录，不绕过授权；
    - 文本到图像的质量评估是主观的，本脚本只记录客观耗时与显存。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

OUT = BASE / "exp15_outputs"

# 候选小模型：优先选非门禁（不需要登录授权）的蒸馏版
CANDIDATES = [
    {"repo": "segmind/tiny-sd", "params_b": 0.5, "gate": "unknown",
     "note": "SD1.5 蒸馏版，UNet 只有 4 个 block，适合 6 GB 显存"},
    {"repo": "stable-diffusion-v1-5/stable-diffusion-v1-5", "params_b": 0.98, "gate": "likely_gated",
     "note": "原版 SD1.5，仓库通常要求在网页上同意许可后才能下载"},
]


def hf_reachable(repo: str) -> dict:
    """只做 HEAD 请求判断可达性与是否被门禁拦住，不下载权重。"""
    import urllib.error
    import urllib.request

    url = f"https://huggingface.co/{repo}/resolve/main/model_index.json"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "gpu-lab/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return {"reachable": True, "status": r.status, "final_url": r.geturl()[:120]}
    except urllib.error.HTTPError as e:
        return {"reachable": False, "status": e.code,
                "reason": "需要登录或同意许可" if e.code in (401, 403) else f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"reachable": False, "status": 0, "reason": f"{type(e).__name__}: {e}"}


def vram_estimate() -> dict:
    """按参数量估算 fp16 推理显存：权重 + VAE/文本编码器 + 注意力临时占用。"""
    rows = []
    for c in CANDIDATES:
        w = c["params_b"] * 2  # 十亿参数 × 2 字节 = GB
        rows.append({
            "repo": c["repo"],
            "unet_fp16_gb": round(w, 2),
            "plus_vae_textenc_gb": round(w + 0.8, 2),
            "plus_activation_headroom_gb": round(w + 0.8 + 1.5, 2),
            "fits_6gb": (w + 0.8 + 1.5) < 5.5,
        })
    return {"rows": rows, "note": "估算值，非实测；实际占用随分辨率与 batch 变化"}


def try_generate(repo: str, prompt: str, steps: int, size: int, device: str) -> dict:
    import torch
    from diffusers import StableDiffusionPipeline

    t0 = time.perf_counter()
    pipe = StableDiffusionPipeline.from_pretrained(
        repo, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
    load_sec = time.perf_counter() - t0
    pipe = pipe.to(device)
    torch.cuda.reset_peak_memory_stats() if device == "cuda" else None

    # 预热一次，让内核与显存分配稳定
    with torch.inference_mode():
        pipe(prompt, num_inference_steps=2, height=size, width=size)
        timing_samples = []
        img = None
        for _ in range(2):
            t1 = time.perf_counter()
            out = pipe(prompt, num_inference_steps=steps, height=size, width=size)
            timing_samples.append(time.perf_counter() - t1)
            img = out.images[0]

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"sd_{repo.split('/')[-1]}_{size}.png"
    img.save(p)
    return {
        "repo": repo, "load_sec": round(load_sec, 1),
        "gen_sec_median": round(sorted(timing_samples)[len(timing_samples) // 2], 2),
        "steps": steps, "size": size,
        "vram_peak_mib": (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                          if device == "cuda" else None),
        "output": p.name, "prompt": prompt,
        "sec_per_step": round(sorted(timing_samples)[0] / steps, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="segmind/tiny-sd")
    ap.add_argument("--prompt", default="a red apple on a wooden table, soft light, photo")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "15 Stable Diffusion 小模型文生图",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "candidates": [c | hf_reachable(c["repo"]) for c in CANDIDATES],
        "vram_estimate": vram_estimate(),
        "comfyui": {
            "installed": False,
            "integration": "可行但未集成",
            "reason": "ComfyUI 需独立环境与自定义节点；本项目已提供 REST + 实验注册表，"
                      "可按同一接口对接其队列 API",
        },
        "known_limits": [
            "显存与耗时只对实际跑通的模型有效，其余为估算",
            "生成质量为主观判断，不做客观评分",
            "若模型仓库需授权，脚本不绕过，直接记录阻塞",
        ],
    }

    deps_ok = True
    try:
        import diffusers  # noqa: F401

        payload["diffusers_version"] = __import__("diffusers").__version__
    except ImportError:
        deps_ok = False
        payload["blocked_deps"] = "未安装 diffusers，无法加载任何扩散模型"

    status = "blocked"
    if deps_ok:
        cand = next((c for c in payload["candidates"] if c["repo"] == args.repo), None)
        if cand and cand.get("reachable"):
            if not hwinfo.device_info()["cuda_available"]:
                payload["note"] = "CUDA 不可用，将以 CPU 运行（会非常慢，仅作可行性验证）"
                args.device = "cpu"
            try:
                payload["run"] = try_generate(args.repo, args.prompt, args.steps, args.size, args.device)
                status = "ok"
            except Exception as exc:  # noqa: BLE001
                payload["blocked_run"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        else:
            payload["blocked_repo"] = f"{args.repo} 不可达或需要授权：{cand}"

    if status != "ok" and not deps_ok:
        payload["next_step"] = (
            "执行 pip install diffusers transformers accelerate safetensors，"
            f"再运行本脚本；模型 {args.repo} 首次使用需下载约 1~2 GB 权重"
        )
    payload["status"] = status
    payload["telemetry_after"] = hwinfo.telemetry()
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["candidates"], ensure_ascii=False, indent=1))
    print("status:", status, payload.get("blocked_deps") or payload.get("blocked_repo") or payload.get("blocked_run") or "")


if __name__ == "__main__":
    main()
