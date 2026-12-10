#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 07：视频超分辨率（分块处理 + 前后对比）

实际应用场景
    老视频修复、低清素材上架前放大、监控画面细节增强。

技术原理
    视频由一帧帧图片组成，所以"视频超分"本质是逐帧超分再重新编码。
    真正的难点有两个：
    1) 显存：1080p 放大 4 倍后单帧就要几百 MB，必须分块（tile）推理；
    2) 时序一致：逐帧独立处理时，同一块纹理在相邻帧可能被预测成不同样子，
       播放时会闪烁。本实验只做逐帧处理，因此闪烁是本实验的已知缺陷。

局限
    - 不含光流/时序一致性模块，快速运动场景会有闪烁；
    - 音轨直接复制，不做音频处理；
    - 帧数上限用于控制运行时间。

用法
    python modules/video_sr/video_sr.py --max-frames 8 --scale 2 --device cuda
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from exp02_image_enhance import RRDBNet, infer_tiled  # noqa: E402
from lablib import hwinfo, timing  # noqa: E402

WEIGHTS = BASE / "weights" / "RealESRGAN_x4plus.pth"


def ffmpeg(*args: str, timeout: int = 600) -> str:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
                       capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames,codec_name",
         "-show_entries", "format=duration,size", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace").stdout
    d = json.loads(out)
    s = (d.get("streams") or [{}])[0]
    f = d.get("format", {})
    return {
        "width": s.get("width"), "height": s.get("height"),
        "fps": s.get("r_frame_rate"), "codec": s.get("codec_name"),
        "duration_sec": round(float(f.get("duration", 0)), 3),
        "size_bytes": int(f.get("size", 0)),
    }


def load_model(device: torch.device) -> torch.nn.Module:
    m = RRDBNet()
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "params_ema" in sd:
        sd = sd["params_ema"]
    m.load_state_dict(sd, strict=True)
    return m.eval().to(device=device, dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="exp03_inputs/source_720p30_8s.mp4")
    ap.add_argument("--out", default="exp07_outputs")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--scale", type=int, default=2, choices=[2, 4])
    ap.add_argument("--tile", type=int, default=192)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    src = BASE / args.input
    out_dir = BASE / args.out
    frames_in = out_dir / "frames_in"
    frames_out = out_dir / "frames_out"
    for d in (frames_in, frames_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta_in = probe(src)
    payload = {
        "experiment": "07 视频超分辨率（逐帧分块）",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "settings": {
            "device": str(device), "scale": args.scale, "tile": args.tile,
            "max_frames": args.max_frames, "model": "RealESRGAN_x4plus(fp32)",
            "temporal_consistency": False,
            "note": "scale=2 时先 4 倍推理再下采样到 2 倍，避免直接改网络结构",
        },
        "input_video": meta_in,
        "known_limits": [
            "逐帧独立推理，无时序一致性，运动场景会闪烁",
            "ffmpeg 解码/编码时间与模型推理时间分开记录",
            "只处理前 max_frames 帧，不代表整段视频吞吐",
        ],
    }

    t0 = time.perf_counter()
    ffmpeg("-y", "-i", str(src), "-frames:v", str(args.max_frames),
           str(frames_in / "%05d.png"))
    decode_sec = time.perf_counter() - t0
    frames = sorted(frames_in.glob("*.png"))
    payload["frames_decoded"] = len(frames)

    model = load_model(device)
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None

    import numpy as np
    from PIL import Image

    per_frame = []
    t_all0 = time.perf_counter()
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        img = Image.open(f).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        t_pre = time.perf_counter() - t0

        t0 = time.perf_counter()
        with torch.no_grad():
            y = infer_tiled(model, x, args.tile, 16)
            timing.sync(device)
        t_inf = time.perf_counter() - t0

        t0 = time.perf_counter()
        out = Image.fromarray((y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255)
                              .round().astype(np.uint8))
        if args.scale == 2:
            out = out.resize((img.width * 2, img.height * 2), Image.LANCZOS)
        out.save(frames_out / f"{i:05d}.png")
        t_post = time.perf_counter() - t0
        per_frame.append({"preprocess": round(t_pre, 4), "infer": round(t_inf, 4),
                          "postprocess": round(t_post, 4)})
        print(f"  frame {i + 1}/{len(frames)} infer={t_inf:.3f}s")

    total_sec = time.perf_counter() - t_all0
    payload["vram_peak_mib"] = (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                                if device.type == "cuda" else None)

    out_video = out_dir / f"sr_x{args.scale}_{device.type}.mp4"
    t0 = time.perf_counter()
    try:
        ffmpeg("-y", "-framerate", "30", "-i", str(frames_out / "%05d.png"),
               "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
               "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", str(out_video))
        encode_ok = True
    except RuntimeError as exc:
        encode_ok = False
        payload["encode_error"] = str(exc)
    encode_sec = time.perf_counter() - t0

    infer_secs = [p["infer"] for p in per_frame]
    payload.update({
        "decode_sec": round(decode_sec, 3),
        "per_frame": per_frame,
        "infer_total_sec": round(sum(infer_secs), 3),
        "infer_mean_sec": round(sum(infer_secs) / len(infer_secs), 3) if infer_secs else None,
        "frames_per_sec": round(len(frames) / total_sec, 3) if total_sec else None,
        "pipeline_total_sec": round(total_sec, 3),
        "encode_sec": round(encode_sec, 3),
        "output_video": out_video.name if encode_ok else None,
        "output_meta": probe(out_video) if encode_ok and out_video.exists() else None,
        "telemetry_after": hwinfo.telemetry(),
        "effective_fps_if_continuous": (
            round(len(frames) / total_sec * 30 / 30, 3) if total_sec else None
        ),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("frames_decoded", "infer_mean_sec", "pipeline_total_sec", "vram_peak_mib",
                       "output_video", "output_meta")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
