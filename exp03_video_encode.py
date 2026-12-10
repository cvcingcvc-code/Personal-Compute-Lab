#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验 03：FFmpeg CPU 软编码 (libx264) vs NVIDIA NVENC 硬件编码

公平性设计：
- 同一个程序生成的测试源视频；相同分辨率、帧率、时长、像素格式；
- 相同目标码率（2 Mbps），避免 CRF/CQ 刻度不一致造成的误判；
- libx264 明确 -threads 6，与 PyTorch 的 CPU 线程数一致；NVENC 本身不支持多线程参数；
- 每个条件先做 1 次不计时预热，再重复 3 次；
- 记录墙钟时间、输出体积、PSNR/SSIM、显存/温度/利用率/功耗。

所有数据来自真实运行；失败项如实写入结果。
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "exp03_inputs"
OUTPUT_DIR = BASE_DIR / "exp03_outputs"
FFMPEG = shutil.which("ffmpeg")
NVIDIA_SMI = shutil.which("nvidia-smi")

FPS = 30
DURATION_SEC = 8
WIDTH, HEIGHT = 1280, 720


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def telemetry() -> dict[str, str]:
    if not NVIDIA_SMI:
        return {"temperature_C": "N/A", "utilization_percent": "N/A", "power_W": "N/A"}
    try:
        out = run([
            NVIDIA_SMI,
            "--query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used",
            "--format=csv,noheader",
        ], timeout=10).stdout.strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "temperature_C": parts[0],
            "utilization_percent": parts[1],
            "power_W": parts[2],
            "memory_used": parts[3] if len(parts) > 3 else "N/A",
        }
    except Exception:  # noqa: BLE001
        return {"temperature_C": "N/A", "utilization_percent": "N/A", "power_W": "N/A", "memory_used": "N/A"}


def detect_encoders() -> dict[str, Any]:
    if not FFMPEG:
        return {"available": False, "reason": "PATH 中未找到 ffmpeg", "libx264": False, "h264_nvenc": False}
    ver = run([FFMPEG, "-version"]).stdout.splitlines()[0]
    enc = run([FFMPEG, "-hide_banner", "-encoders"]).stdout
    return {
        "available": True,
        "ffmpeg_path": Path(FFMPEG).name if FFMPEG else "N/A",
        "ffmpeg_version": ver,
        "libx264": "libx264" in enc,
        "h264_nvenc": "h264_nvenc" in enc,
        "hevc_nvenc": "hevc_nvenc" in enc,
    }


def make_source() -> Path:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    src = INPUT_DIR / "source_720p30_8s.mp4"
    if src.exists():
        return src
    # 程序生成的动态测试图，非私人素材；crf 0 近似无损，作为比较基准
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={WIDTH}x{HEIGHT}:rate={FPS}",
        "-t", str(DURATION_SEC),
        "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p",
        "-threads", "6", str(src),
    ]
    r = run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"生成测试视频失败：{r.stderr[-1500:]}")
    return src


def encoder_cmd(encoder: str, src: Path, out: Path, height: int | None, threads: int) -> list[str]:
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
    ]
    if height and height < HEIGHT:
        cmd += ["-vf", f"scale=-2:{height}"]
    cmd += ["-an", "-t", str(DURATION_SEC), "-pix_fmt", "yuv420p"]
    if encoder == "libx264":
        cmd += ["-c:v", "libx264", "-preset", "medium", "-b:v", "2M", "-threads", str(threads)]
    elif encoder == "h264_nvenc":
        # NVENC 不接受 -threads（Threading capabilities: none）
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-b:v", "2M"]
    else:
        raise ValueError(encoder)
    cmd.append(str(out))
    return cmd


def quality(out: Path, ref: Path, height: int | None = None) -> dict[str, str | float]:
    """用 ffmpeg 自带 psnr/ssim 滤镜比较解码后的输出与参考源。"""
    result: dict[str, str | float] = {"psnr_db": "N/A", "ssim": "N/A"}
    ref_chain = f"[1:v]scale=-2:{height}[ref]" if height else "[1:v]null[ref]"
    for filt, key, pattern in [
        ("psnr", "psnr_db", r"average:([0-9.]+|inf)"),
        ("ssim", "ssim", r"All:([0-9.]+)"),
    ]:
        try:
            r = run([
                FFMPEG, "-hide_banner", "-i", str(out), "-i", str(ref),
                "-filter_complex", f"{ref_chain};[0:v][ref]{filt}", "-an", "-f", "null", "-",
            ], timeout=300)
            matches = re.findall(pattern, r.stderr)
            if matches:
                val = matches[-1]
                result[key] = float("inf") if val == "inf" else round(float(val), 4)
        except Exception as exc:  # noqa: BLE001
            result[key] = f"N/A ({type(exc).__name__})"
    return result


def run_condition(
    name: str, encoder: str, src: Path, height: int | None, threads: int, repeats: int, warmup: int
) -> dict[str, Any]:
    out = OUTPUT_DIR / f"{name}.mp4"
    rec: dict[str, Any] = {
        "name": name,
        "encoder": encoder,
        "target_bitrate": "2 Mbps",
        "resolution": f"{WIDTH}x{HEIGHT}" if not height else f"scaled to {height}p",
        "pixel_format": "yuv420p",
        "threads_arg": threads if encoder == "libx264" else "N/A (NVENC 无线程参数)",
        "status": "ok",
        "error": None,
    }

    # 预热：用相同命令编码到临时文件，不计时
    warm_path = OUTPUT_DIR / f"_warmup_{name}.mp4"
    wr = run(encoder_cmd(encoder, src, warm_path, height, threads))
    if wr.returncode != 0:
        rec["status"] = "failed"
        rec["error"] = wr.stderr[-1200:]
        return rec
    warm_path.unlink(missing_ok=True)

    telemetry_samples: list[dict[str, str]] = []
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            telemetry_samples.append(telemetry())
            stop.wait(0.25)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    times = []
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            r = run(encoder_cmd(encoder, src, out, height, threads))
            t1 = time.perf_counter()
            if r.returncode != 0:
                rec["status"] = "failed"
                rec["error"] = r.stderr[-1200:]
                break
            times.append(t1 - t0)
    finally:
        stop.set()
        th.join(timeout=2)

    if rec["status"] == "ok":
        rec["warmup"] = warmup
        rec["repeats"] = repeats
        rec["times_sec"] = [round(t, 4) for t in times]
        rec["mean_sec"] = round(statistics.mean(times), 4)
        rec["std_sec"] = round(statistics.pstdev(times), 4)
        rec["output_bytes"] = out.stat().st_size
        rec["output_mib"] = round(out.stat().st_size / 1024 ** 2, 2)
        rec["quality_vs_source"] = quality(out, src, height)
        rec["telemetry_peak"] = {
            k: max((s[k] for s in telemetry_samples if s[k] not in ("N/A", "N/A ")), default="N/A")
            for k in ["temperature_C", "utilization_percent", "power_W", "memory_used"]
        }
        rec["timing_scope"] = "包含 ffmpeg 进程启动、编码和文件写入；不含测量画质的时间"
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="实验 03：CPU x264 vs NVIDIA NVENC")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    encoders = detect_encoders()
    print("=== FFmpeg 编码器检测 ===")
    print(json.dumps(encoders, ensure_ascii=False, indent=2))
    if not encoders["available"]:
        raise SystemExit("FFmpeg 不可用，实验 03 无法运行")

    src = make_source()
    env = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "source_video": {
            "file": src.name,
            "bytes": src.stat().st_size,
            "resolution": f"{WIDTH}x{HEIGHT}",
            "fps": FPS,
            "duration_sec": DURATION_SEC,
            "generator": "ffmpeg lavfi testsrc2（程序生成，非私人素材）",
        },
        "gpu": telemetry(),
    }

    conditions: list[dict[str, Any]] = []
    plan = [
        ("cpu_x264_720p", "libx264", None),
        ("gpu_nvenc_720p", "h264_nvenc", None),
        ("cpu_x264_360p", "libx264", 360),
        ("gpu_nvenc_360p", "h264_nvenc", 360),
    ]
    for name, enc, height in plan:
        if not encoders.get(enc, False):
            conditions.append({"name": name, "status": "skipped", "error": f"编码器 {enc} 不可用"})
            continue
        print(f"\n--- {name} ---")
        rec = run_condition(name, enc, src, height, args.threads, args.repeats, args.warmup)
        conditions.append(rec)
        if rec["status"] == "ok":
            print(f"  平均 {rec['mean_sec']:.3f}s  体积 {rec['output_mib']} MiB  PSNR {rec['quality_vs_source']['psnr_db']}")
        else:
            print(f"  失败：{str(rec['error'])[:300]}")

    payload = {
        "experiment": "03_video_encode",
        "environment": env,
        "encoder_detection": encoders,
        "settings": {
            "warmup": args.warmup,
            "repeats": args.repeats,
            "cpu_threads": args.threads,
            "target_bitrate": "2 Mbps",
            "fairness_note": "CRF 与 CQ 刻度不可直接比较，因此统一使用固定码率 2 Mbps",
        },
        "conditions": conditions,
        "known_limitations": [
            "NVENC 与 x264 的画质/体积受各自实现影响，固定码率只保证条件一致，不保证画质完全相同",
            "测试源为合成图案，不能代表真实影视内容的压缩特性",
            "功耗/温度为 nvidia-smi 采样值，采样间隔 0.25s，非专业功耗计",
        ],
    }
    out_json = BASE_DIR / "exp03_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (BASE_DIR / "exp03_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["name", "encoder", "status", "mean_sec", "std_sec", "output_mib", "resolution", "error"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in conditions:
            w.writerow(r)
    print(f"\n结果：{out_json}")


if __name__ == "__main__":
    main()
