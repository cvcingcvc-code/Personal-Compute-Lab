#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 13：SHA-256 哈希与工作量证明（纯教学，不接入任何矿池）

实际应用场景
    理解区块链"为什么费电"、理解哈希指纹如何校验文件完整性、
    理解"算力"这个词到底指什么。

技术原理
    1) SHA-256 把任意长度输入压成 256 位（32 字节）指纹，输入改 1 位，
       输出面目全非；且无法从指纹反推输入。
    2) 工作量证明：给定数据 + 一个可变整数 nonce，要求 sha256 的结果
       以若干个 0 开头。没有任何捷径，只能换 nonce 反复试，
       所以"每秒能试多少次"就等于算力。
    3) 难度每加 1 位十六进制 0，期望尝试次数 ×16。

安全边界（必须明确）
    - 不连接矿池、不生成或使用任何钱包、不广播交易、不后台常驻；
    - 只在内存里做哈希运算，结果写本地 JSON；
    - 这是教学实验，不构成任何挖矿或投资建议。

局限
    SHA-256 在本项目里只有 CPU 实现；GPU 需要专门的 CUDA/OpenCL 内核，
    因此"GPU 挖矿"这一环节本机未验证，不给出 GPU 哈希率数字。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from lablib import hwinfo  # noqa: E402

OUT = BASE / "exp13_outputs"


def sha256_throughput() -> list[dict]:
    """不同数据量下的哈希吞吐，说明 SHA-256 是纯串行计算。"""
    rows = []
    for mib in (1, 16, 64):
        data = os.urandom(mib * 1024 * 1024)
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            hashlib.sha256(data).hexdigest()
            samples.append(time.perf_counter() - t0)
        med = statistics.median(samples)
        rows.append({
            "size_mib": mib,
            "median_ms": round(med * 1e3, 2),
            "throughput_mib_s": round(mib / med, 1),
        })
        del data
    return rows


def proof_of_work(difficulty: int, seconds: float) -> dict:
    """找一个 sha256 前 difficulty 位十六进制为 0 的 nonce。"""
    prefix = "0" * difficulty
    payload = b"gpu_lab_teaching_only"
    attempts = 0
    found = None
    t_end = time.perf_counter() + seconds
    t0 = time.perf_counter()
    nonce = 0
    while time.perf_counter() < t_end:
        for _ in range(2000):  # 每 2000 次检查一次时间，避免频繁系统调用
            h = hashlib.sha256(payload + nonce.to_bytes(8, "little")).hexdigest()
            nonce += 1
            attempts += 1
            if h.startswith(prefix):
                found = {"nonce": nonce - 1, "hash": h}
                break
        if found:
            break
    elapsed = time.perf_counter() - t0
    return {
        "difficulty_hex_zeros": difficulty,
        "expected_attempts": 16 ** difficulty,
        "attempts": attempts,
        "elapsed_sec": round(elapsed, 3),
        "hash_per_sec": round(attempts / elapsed, 1) if elapsed else None,
        "found": found,
        "found_nonce_if_completed": found is not None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--difficulty", type=int, default=4)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tele_before = hwinfo.telemetry()

    payload: dict = {
        "experiment": "13 SHA-256 与工作量证明（教学）",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "environment": hwinfo.device_info(),
        "safety": {
            "pool": "未连接", "wallet": "未使用", "broadcast": "无",
            "background": "无，运行结束即退出",
            "note": "仅本地哈希计算，纯教学用途",
        },
        "cpu_cores_logical": os.cpu_count(),
        "throughput": sha256_throughput(),
        "pow_runs": [],
        "telemetry_before": tele_before,
        "known_limits": [
            "SHA-256 无 GPU 内核，本实验只测 CPU，GPU 哈希率未验证",
            "CPU 整机功耗无法通过 nvidia-smi 读取，电费只能按假设功率估算",
            "单进程单线程，不代表多线程/多卡聚合算力",
        ],
        "cost_assumption": {
            "cpu_package_power_w_assumed": 45,
            "note": "i7-9750H 标称 TDP 45 W，此处按满载 45 W 估算，属假设值而非实测",
        },
    }

    for diff in (1, 2, 3, 4):
        if diff > args.difficulty:
            break
        run = proof_of_work(diff, args.seconds)
        run["note"] = "难度越高，期望尝试次数每级 ×16"
        payload["pow_runs"].append(run)
        print(json.dumps(run, ensure_ascii=False))

    # 电费估算：只有"假设功率"，必须与实测区分
    best = max((r["hash_per_sec"] or 0) for r in payload["pow_runs"]) if payload["pow_runs"] else 0
    assumed_w = payload["cost_assumption"]["cpu_package_power_w_assumed"]
    payload["estimate"] = {
        "peak_hash_per_sec": best,
        "assumed_power_w": assumed_w,
        "kwh_per_hour_at_assumed_power": round(assumed_w / 1000, 4),
        "cost_per_hour_yuan_at_0_6": round(assumed_w / 1000 * 0.6, 3),
        "kind": "估算值（功率为假设），不是实测功耗",
    }
    payload["telemetry_after"] = hwinfo.telemetry()
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("估算：", payload["estimate"])
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    main()
