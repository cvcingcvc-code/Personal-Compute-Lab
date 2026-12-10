#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验 04：Whisper tiny 语音转文字 / 视频字幕 CPU vs GPU

- 测试音频由 edge-tts 在本机生成（非私人语音），参考文本已知，可计算字错误率 CER；
- 同时演示从视频抽音频 -> 转写 -> 导出 SRT 字幕；
- 模型加载、音频解码与推理计时分离；GPU 每次同步；记录显存峰值与温度/功耗；
- 所有数据来自真实运行，不伪造识别结果。

运行：
    .venv/Scripts/python.exe exp04_speech_to_text.py
"""

from __future__ import annotations

import csv
import hashlib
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

import numpy as np
import torch
import whisper

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "exp04_inputs"
OUTPUT_DIR = BASE_DIR / "exp04_outputs"
AUDIO = INPUT_DIR / "speech_zh.mp3"
VIDEO = INPUT_DIR / "test_video_with_audio.mp4"
FFMPEG = shutil.which("ffmpeg")
NVIDIA_SMI = shutil.which("nvidia-smi")
REFERENCE = "这是一段本地生成的中文测试语音。GPU 实验室正在测试语音识别速度。今天是十二月九日，星期三。"
MODEL_NAME = "tiny"
# 直接从已安装 whisper 的官方模型表读取 URL，避免手抄哈希出错
MODEL_URL = getattr(whisper, "_MODELS", {}).get(
    MODEL_NAME,
    "N/A (未从 whisper._MODELS 读到)",
)


def telemetry() -> dict[str, str]:
    if not NVIDIA_SMI:
        return {"temperature_C": "N/A", "utilization_percent": "N/A", "power_W": "N/A"}
    try:
        r = subprocess.run(
            [NVIDIA_SMI, "--query-gpu=temperature.gpu,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        parts = r.stdout.strip().splitlines()[0].split(",")
        return {"temperature_C": parts[0].strip(), "utilization_percent": parts[1].strip(), "power_W": parts[2].strip()}
    except Exception:  # noqa: BLE001
        return {"temperature_C": "N/A", "utilization_percent": "N/A", "power_W": "N/A"}


def make_video() -> Path | None:
    """把测试音频与视频画面合成为带音轨的视频，用于字幕演示。"""
    src_video = BASE_DIR / "exp03_inputs" / "source_720p30_8s.mp4"
    if not FFMPEG or not src_video.exists() or not AUDIO.exists():
        return None
    if VIDEO.exists():
        return VIDEO
    r = subprocess.run([
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_video), "-i", str(AUDIO),
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(VIDEO),
    ], capture_output=True, text=True, timeout=300)
    return VIDEO if r.returncode == 0 else None


def extract_audio(video: Path) -> Path | None:
    out = INPUT_DIR / "extracted_from_video.wav"
    r = subprocess.run([
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out),
    ], capture_output=True, text=True, timeout=300)
    return out if r.returncode == 0 else None


def cer(a: str, b: str) -> float:
    """字符错误率：Levenshtein 编辑距离 / 参考文本长度。"""
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return round(prev[n] / max(1, len(a)), 4)


def normalize(s: str) -> str:
    return re.sub(r"[\s，。！？,.!?]", "", s)


def write_srt(segments: list[dict[str, Any]], path: Path) -> None:
    def ts(t: float) -> str:
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(f"{ts(seg['start'])} --> {ts(seg['end'])}")
        lines.append(seg["text"].strip())
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_condition(
    name: str, device: str, model: Any, audio: np.ndarray, repeats: int, warmup: int
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "name": name,
        "device": device,
        "status": "ok",
        "error": None,
        "language": "zh",
        "temperature": 0.0,
    }
    try:
        dev = torch.device(device)
        # warmup 不计入正式时间
        for _ in range(warmup):
            model.transcribe(audio, language="zh", fp16=(device == "cuda"))
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        samples: list[dict[str, str]] = []
        stop = threading.Event()

        def sampler() -> None:
            while not stop.is_set():
                samples.append(telemetry())
                stop.wait(0.25)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        times, result = [], None
        try:
            for _ in range(repeats):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                result = model.transcribe(audio, language="zh", fp16=(device == "cuda"))
                if device == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                times.append(t1 - t0)
        finally:
            stop.set()
            th.join(timeout=2)

        rec["warmup"] = warmup
        rec["repeats"] = repeats
        rec["times_sec"] = [round(t, 4) for t in times]
        rec["mean_sec"] = round(statistics.mean(times), 4)
        rec["std_sec"] = round(statistics.pstdev(times), 4)
        rec["transcript"] = result["text"].strip()
        rec["cer"] = cer(normalize(REFERENCE), normalize(rec["transcript"]))
        rec["segment_count"] = len(result["segments"])
        txt_path = OUTPUT_DIR / f"transcript_{name}.txt"
        txt_path.write_text(rec["transcript"], encoding="utf-8")
        srt_path = OUTPUT_DIR / f"subtitle_{name}.srt"
        write_srt(result["segments"], srt_path)
        rec["output_txt"] = txt_path.name
        rec["output_srt"] = srt_path.name
        if device == "cuda":
            rec["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2)
            rec["vram_reserved_mib"] = round(torch.cuda.memory_reserved() / 1024 ** 2, 2)
        else:
            rec["vram_peak_mib"] = "N/A"
            rec["vram_reserved_mib"] = "N/A"
        rec["telemetry_peak"] = {
            k: max((s[k] for s in samples if s[k] != "N/A"), default="N/A")
            for k in ["temperature_C", "utilization_percent", "power_W"]
        }
        rec["timing_scope"] = "仅 transcribe 推理；不含模型加载与音频解码"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def main() -> None:
    if not AUDIO.exists():
        raise SystemExit("缺少测试音频，请先生成 exp04_inputs/speech_zh.mp3")

    t_load0 = time.perf_counter()
    model = whisper.load_model(MODEL_NAME)
    t_load1 = time.perf_counter()
    model_load_sec = round(t_load1 - t_load0, 4)

    cache_candidates = list((Path.home() / ".cache" / "whisper").glob(f"{MODEL_NAME}*.pt"))
    weight_path = cache_candidates[0] if cache_candidates else None
    model_info = {
        "name": MODEL_NAME,
        "source_url": MODEL_URL,
        "license": "MIT（openai-whisper 代码）；权重为 OpenAI 发布的公开模型",
        "cache_file": f"~/.cache/whisper/{weight_path.name}" if weight_path else "N/A",
        "file_size_bytes": weight_path.stat().st_size if weight_path else "N/A",
        "sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest() if weight_path else "N/A",
        "load_sec": model_load_sec,
    }

    t_dec0 = time.perf_counter()
    audio = whisper.audio.load_audio(str(AUDIO))
    t_dec1 = time.perf_counter()
    audio_decode_sec = round(t_dec1 - t_dec0, 4)

    video = make_video()
    extracted = extract_audio(video) if video else None

    env = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "audio": {
            "file": AUDIO.name,
            "bytes": AUDIO.stat().st_size,
            "duration_sec": round(len(audio) / 16000, 3),
            "sample_rate": 16000,
            "source": "edge-tts zh-CN-XiaoxiaoNeural（程序生成，非私人语音）",
        },
        "reference_text": REFERENCE,
    }

    print("=== 环境 ===")
    print(json.dumps(env, ensure_ascii=False, indent=2))
    print(f"模型 {MODEL_NAME} 加载耗时 {model_load_sec}s")

    results = []
    conditions = [("cpu", "cpu"), ("gpu", "cuda")]
    for name, device in conditions:
        if device == "cuda" and not env["cuda_available"]:
            results.append({"name": name, "status": "skipped", "error": "CUDA 不可用"})
            continue
        print(f"\n--- {name} ---")
        rec = run_condition(name, device, model, audio, repeats=3, warmup=1)
        results.append(rec)
        if rec["status"] == "ok":
            print(f"  平均 {rec['mean_sec']:.3f}s  CER {rec['cer']}  文本：{rec['transcript'][:80]}")
        else:
            print(f"  失败：{rec['error']}")

    payload = {
        "experiment": "04_speech_to_text",
        "environment": env,
        "model": model_info,
        "settings": {
            "audio_decode_sec": audio_decode_sec,
            "warmup": 1,
            "repeats": 3,
            "language": "zh",
            "video_demo": video.name if video else None,
            "audio_extracted_from_video": extracted.name if extracted else None,
        },
        "conditions": results,
        "known_limitations": [
            "tiny 模型准确率有限，CER 仅反映与合成参考文本的差异，不代表真实场景表现",
            "fp16 仅在 CUDA 条件启用；CPU 条件使用 fp32",
            "GPU 温度/功耗为 nvidia-smi 采样值，非专业功耗计",
        ],
    }
    out_json = BASE_DIR / "exp04_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (BASE_DIR / "exp04_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name", "status", "device", "mean_sec", "std_sec", "cer", "vram_peak_mib", "error"], extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\n结果：{out_json}")


if __name__ == "__main__":
    main()
