#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 08：本地大模型推理（Ollama）——首 Token 延迟 / 生成速度 / 显存

三个必须分开的指标
    1) 首 Token 延迟（TTFT）：从发出请求到收到第一个字。它主要取决于
       "把多长的提示词读一遍"（prefill），提示词越长越慢。
    2) 生成速度（tokens/s）：之后每秒钟能吐多少字。取决于"每生成一个字
       要把多大的模型权重从显存里读一遍"，所以模型越大越慢。
    3) 显存占用：权重常驻 + KV 缓存（缓存已生成的上下文），上下文越长占用越大。

为什么小显卡要用小模型
    6 GB 显存里，模型权重按参数量和量化位数占位：
    0.5B 的 4 位量化约 0.4 GB，7B 的 4 位量化约 4.4 GB，再留出 KV 缓存与系统占用，
    7B 会非常勉强。这不是"能不能跑"的问题，而是"跑起来之后还剩多少余量"。

局限
    本机未预装 Ollama，脚本会先检测；未安装时如实记录阻塞原因与所需体积，
    绝不给出编造的延迟数字。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

OUT = BASE / "exp08_outputs"
API = "http://127.0.0.1:11434"
INSTALLER = {
    "name": "Ollama",
    "official_url": "https://ollama.com/download/windows",
    "zip_url": "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip",
    "zip_size_bytes": 1742541101,
    "installer_size_bytes": 2027628024,
    "license": "MIT",
}


def find_ollama() -> str | None:
    exe = shutil.which("ollama")
    if exe:
        return exe
    for rel in ("tools/ollama/ollama.exe", "tools/ollama.exe"):
        local = BASE / rel
        if local.exists():
            return str(local)
    cand = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
    return str(cand) if cand.exists() else None


def api(path: str, payload: dict | None = None, timeout: int = 300) -> tuple[int, str]:
    import urllib.error
    import urllib.request

    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(API + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


def wait_ready(seconds: int = 25) -> bool:
    t_end = time.time() + seconds
    while time.time() < t_end:
        code, _ = api("/api/tags", timeout=3)
        if code == 200:
            return True
        time.sleep(1)
    return False


def bench_generate(model: str, prompt: str, runs: int) -> dict:
    """用 /api/generate 的流式返回测量 TTFT 与 tokens/s。"""
    import urllib.request

    samples = []
    for _ in range(runs):
        body = json.dumps({"model": model, "prompt": prompt, "stream": True,
                           "options": {"temperature": 0}}).encode()
        req = urllib.request.Request(API + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        ttft = None
        n_tokens = 0
        chars = 0
        with urllib.request.urlopen(req, timeout=300) as r:
            for line in r:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("response"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_tokens += 1
                    chars += len(obj["response"])
                if obj.get("done"):
                    eval_count = obj.get("eval_count")
                    eval_dur_ns = obj.get("eval_duration")
                    break
        total = time.perf_counter() - t0
        samples.append({
            "ttft_sec": round(ttft, 4) if ttft else None,
            "total_sec": round(total, 3),
            "chunks": n_tokens,
            "chars": chars,
            "eval_count": eval_count,
            "tokens_per_sec_reported": (round(eval_count / (eval_dur_ns / 1e9), 2)
                                        if eval_count and eval_dur_ns else None),
        })
    return {"runs": samples,
            "ttft_median_sec": sorted(s["ttft_sec"] for s in samples if s["ttft_sec"])[len(samples) // 2]
            if all(s["ttft_sec"] for s in samples) else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:0.5b")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--prompt", default="用三句话解释什么是显卡。")
    ap.add_argument("--pull", action="store_true", help="模型不存在时自动拉取")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "08 本地大模型推理（Ollama）",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "installer": INSTALLER,
        "model_requested": args.model,
        "known_limits": [
            "TTFT 与 tokens/s 受 CPU 与显存带宽共同影响，单次测量波动较大",
            "Ollama 的 eval_count 为服务端自报，非独立计数",
            "显存占用取 nvidia-smi 瞬时值，可能错过峰值",
        ],
    }

    exe = find_ollama()
    payload["ollama_binary"] = exe or "未找到"
    if not exe:
        payload["status"] = "blocked"
        payload["blocked_reason"] = (
            "本机未安装 Ollama。官方 Windows 安装包 OllamaSetup.exe 大小 "
            f"{INSTALLER['installer_size_bytes'] / 1024 ** 2:.0f} MiB，"
            "免安装 zip 包 "
            f"{INSTALLER['zip_size_bytes'] / 1024 ** 2:.0f} MiB。"
            "需要用户确认后再下载安装（会占用磁盘并可能请求管理员权限）。"
        )
        (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(payload["blocked_reason"])
        return

    t0 = time.perf_counter()
    code, _ = api("/api/tags", timeout=3)
    if code != 200:
        payload["server_started"] = True
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ready = wait_ready()
        payload["server_ready"] = ready
        if not ready:
            payload["status"] = "blocked"
            payload["blocked_reason"] = "ollama serve 启动后 25 秒内 /api/tags 仍未响应"
            (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(payload["blocked_reason"])
            return
    payload["server_start_sec"] = round(time.perf_counter() - t0, 2)

    code, tags = api("/api/tags")
    models = [m.get("name") for m in json.loads(tags).get("models", [])] if code == 200 else []
    payload["models_present"] = models
    if args.model not in models:
        if not args.pull:
            payload["status"] = "blocked"
            payload["blocked_reason"] = f"模型 {args.model} 尚未拉取；加 --pull 可下载（体积见模型库页面）"
        else:
            t0 = time.perf_counter()
            r = subprocess.run([exe, "pull", args.model], capture_output=True, text=True,
                               timeout=1800, encoding="utf-8", errors="replace")
            payload["pull_sec"] = round(time.perf_counter() - t0, 1)
            payload["pull_ok"] = r.returncode == 0
            if r.returncode != 0:
                payload["status"] = "blocked"
                payload["blocked_reason"] = f"拉取失败：{r.stderr[-300:]}"
        if payload.get("status") == "blocked":
            (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(payload["blocked_reason"])
            return

    torch_loaded = hwinfo.device_info()
    payload["gpu_free_before_mib"] = hwinfo.telemetry().get("mem_used_mib")
    gen = bench_generate(args.model, args.prompt, args.runs)
    payload["generate"] = gen
    payload["status"] = "ok"
    payload["telemetry_after"] = hwinfo.telemetry()
    payload["vram_state_note"] = "Ollama 为独立进程，PyTorch 无法读其显存；请以 nvidia-smi 为准"
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(gen, ensure_ascii=False, indent=1))
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    main()
