#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复核实验 R3：Whisper 为什么在 GPU 上更慢？

上一轮的结论是"tiny 模型在 GPU 上反而慢 1.34 倍，因为内核启动开销占主导"。
这只是一个解释，没有被实验验证过。本脚本用三组对照来验证或推翻它：

1. 模型规模对照：tiny(39M) vs base(74M)，模型越小，单个内核越"喂不饱" GPU；
2. 音频长度对照：8s / 24s / 48s。Whisper 会把音频补零或切分成 30s 窗口，
   因此 8s 和 24s 的计算量应当几乎相同，48s 应当接近两倍——如果不是这样，
   说明假设错了；
3. 阶段拆分：模型加载、音频解码、特征提取、主机到设备传输、纯编码器前向、端到端。

输出 review/review03_whisper.json
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from lablib import hwinfo, timing  # noqa: E402

IN_DIR = BASE / "exp04_inputs"
LENGTHS = [8, 24, 48]
MODELS = ["tiny", "base"]
REPEATS = 2
WARMUP = 1


def make_audio(seconds: int) -> Path:
    """把现有中文语音循环裁剪到指定长度，素材仍是本机合成、无隐私内容。"""
    src = IN_DIR / "speech_zh.mp3"
    dst = IN_DIR / f"speech_zh_{seconds}s.wav"
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-stream_loop", "-1", "-i", str(src), "-t", str(seconds),
         "-ar", "16000", "-ac", "1", str(dst)],
        check=True, timeout=120,
    )
    return dst


def main() -> None:
    import whisper
    import whisper.audio as wa

    payload: dict = {
        "experiment": "R3 Whisper 多模型多长度耗时拆分",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "whisper_version": getattr(whisper, "__version__", "N/A"),
        "settings": {
            "lengths_sec": LENGTHS,
            "models": MODELS,
            "repeats": REPEATS,
            "warmup": WARMUP,
            "language": "zh",
            "task": "transcribe",
            "beam_size": 1,
            "note": "Whisper 固定按 30 秒窗口处理，短音频会补零",
        },
        "results": [],
        "telemetry_before": hwinfo.telemetry(),
    }

    audios = {s: make_audio(s) for s in LENGTHS}

    for mname in MODELS:
        t0 = time.perf_counter()
        model = whisper.load_model(mname, device="cpu")
        load_sec = time.perf_counter() - t0
        model_rec = {
            "model": mname,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "n_mels": model.dims.n_mels,
            "n_audio_ctx": model.dims.n_audio_ctx,
            "load_sec_cpu": round(load_sec, 3),
            "cache_file": f"~/.cache/whisper/{mname}.pt",
            "source_url": whisper._MODELS.get(mname, "N/A"),
        }

        for sec, path in audios.items():
            # --- 阶段 1：解码音频文件（含文件读盘）
            t0 = time.perf_counter()
            audio = whisper.load_audio(str(path))
            decode_sec = time.perf_counter() - t0

            # --- 阶段 2：补齐/切窗 + 计算 log-Mel 频谱（CPU）
            t0 = time.perf_counter()
            padded = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(padded, model.dims.n_mels)
            mel_sec = time.perf_counter() - t0
            n_windows = int(np.ceil(len(audio) / (wa.SAMPLE_RATE * wa.CHUNK_LENGTH)))

            row = {
                "model": mname,
                "audio_sec": sec,
                "audio_file": path.name,
                "audio_bytes": path.stat().st_size,
                "decoded_samples": int(len(audio)),
                "windows_30s": max(1, n_windows),
                "decode_sec": round(decode_sec, 4),
                "mel_sec": round(mel_sec, 4),
            }

            for dev in ("cpu", "cuda"):
                if dev == "cuda" and not torch.cuda.is_available():
                    row[dev] = {"available": False}
                    continue

                t0 = time.perf_counter()
                model.to(dev)
                if dev == "cuda":
                    torch.cuda.synchronize()
                move_sec = time.perf_counter() - t0
                torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None

                # --- 阶段 3：主机到设备传输
                if dev == "cuda":
                    t0 = time.perf_counter()
                    mel_dev = mel.to(dev)
                    torch.cuda.synchronize()
                    transfer_sec = time.perf_counter() - t0
                else:
                    mel_dev = mel
                    transfer_sec = 0.0

                # --- 阶段 4：纯编码器前向（不含解码循环，隔离"喂不饱 GPU"现象）
                enc_samples = []
                with torch.no_grad():
                    for _ in range(WARMUP):
                        model.encoder(mel_dev[None].to(model.device))
                    for _ in range(max(3, REPEATS)):
                        timing.sync(dev)
                        t0 = time.perf_counter()
                        model.encoder(mel_dev[None].to(model.device))
                        timing.sync(dev)
                        enc_samples.append(time.perf_counter() - t0)

                # --- 阶段 5：端到端 transcribe
                e2e = []
                last_text = ""
                for _ in range(WARMUP):
                    model.transcribe(str(path), language="zh", task="transcribe", beam_size=1,
                                     fp16=(dev == "cuda"), verbose=False)
                for _ in range(REPEATS):
                    timing.sync(dev)
                    t0 = time.perf_counter()
                    r = model.transcribe(str(path), language="zh", task="transcribe", beam_size=1,
                                         fp16=(dev == "cuda"), verbose=False)
                    timing.sync(dev)
                    e2e.append(time.perf_counter() - t0)
                    last_text = r["text"].strip()

                vram = hwinfo.vram_state() if dev == "cuda" else {}
                row[dev] = {
                    "available": True,
                    "model_move_sec": round(move_sec, 4),
                    "transfer_mel_sec": round(transfer_sec, 6),
                    "encoder_forward": timing.summarize(enc_samples),
                    "e2e": timing.summarize(e2e),
                    "rtf": round(statistics.median(e2e) / sec, 4),
                    "vram_peak_mib": vram.get("peak_mib"),
                    "text": last_text,
                    "fp16": dev == "cuda",
                }
                if dev == "cuda":
                    model.to("cpu")
                    torch.cuda.empty_cache()

            # 同一模型同一长度下，CPU 与 GPU 的端到端、纯编码器对比
            if "cuda" in row and row.get("cuda", {}).get("available"):
                c, g = row["cpu"], row["cuda"]
                row["comparison"] = {
                    "e2e_gpu_over_cpu_time_ratio": round(
                        g["e2e"]["median_ms"] / c["e2e"]["median_ms"], 2),
                    "encoder_gpu_over_cpu_time_ratio": round(
                        g["encoder_forward"]["median_ms"] / c["encoder_forward"]["median_ms"], 2),
                    "fixed_overhead_share_pct_gpu": round(
                        g["transfer_mel_sec"] * 1e3 / g["e2e"]["median_ms"] * 100, 2),
                    "text_identical": g["text"] == c["text"],
                }
            payload["results"].append(row)
            print(json.dumps({k: row[k] for k in ("model", "audio_sec", "windows_30s", "comparison")},
                             ensure_ascii=False))

        payload.setdefault("models", []).append(model_rec)
        del model

    payload["telemetry_after"] = hwinfo.telemetry()
    payload["known_limits"] = [
        "transcribe 内部会重新解码音频，因此 e2e 与手工拆分的各阶段之和略有差异",
        "语音内容是同一段循环拼接，文本长度随风长变化，会增加解码步数",
        "repeats=2 样本量小，中位数仅作量级参考",
        "GPU 条件使用 fp16，CPU 条件使用 fp32，这是 Whisper 的默认用法，本身也构成差异",
    ]
    p = BASE / "review" / "review03_whisper.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {p}")


if __name__ == "__main__":
    main()
