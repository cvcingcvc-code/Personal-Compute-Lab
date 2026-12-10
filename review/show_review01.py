# -*- coding: utf-8 -*-
"""打印复核 R1 的详细统计量（只读，不修改数据）。"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
d = json.loads((BASE / "review" / "review01_matmul.json").read_text(encoding="utf-8"))

hdr = ("N", "cpuA_med", "cpuA_cv%", "cpuA_min", "cpuBatch", "gpuA_med", "gpuA_cv%", "gpuEv", "gpuBatch", "sync%", "trial%")
print(" | ".join(hdr))
for s in d["sizes"]:
    c = s["cpu"]["method_a_wall"]
    g = s.get("gpu", {})
    row = (
        s["size"], c["median_ms"], c["cv_pct"], c["min_ms"], s["cpu"]["method_c_batched"]["median_ms"],
        g.get("method_a_wall", {}).get("median_ms"), g.get("method_a_wall", {}).get("cv_pct"),
        g.get("method_b_events", {}).get("median_ms"), g.get("method_c_batched", {}).get("median_ms"),
        g.get("sync_share_pct_of_method_a"), g.get("trial_spread_pct"),
    )
    print(" | ".join(str(x) for x in row))

print()
print("CPU 单线程对照:",
      [(s["size"], s["cpu"].get("single_thread_wall", {}).get("median_ms"), s["cpu"].get("threads_speedup"))
       for s in d["sizes"] if "single_thread_wall" in s["cpu"]])
print("历史 CPU 均值:", d["baseline_reference"])
print("历史 GPU 均值:", d["baseline_reference_gpu"])
print("遥测前:", d["telemetry_before"])
print("遥测后:", d["telemetry_after"])
print("CPU 并行度:", d["cpu_parallelism"])
