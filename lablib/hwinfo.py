# -*- coding: utf-8 -*-
"""硬件与软件环境信息采集。

设计原则：
1. 采集失败时返回 "N/A" 并记录原因，绝不猜测；
2. 不采集用户名、序列号、计算机名等隐私字段；
3. 所有字段都标注来源（PyTorch / nvidia-smi / 系统）。
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Any

import torch

NA = "N/A"


def _smi(query: str) -> str:
    """调用 nvidia-smi 查询单个指标，失败返回 N/A。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return NA
    try:
        out = subprocess.check_output(
            [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL, encoding="utf-8", errors="replace",
        )
        return out.strip().splitlines()[0].strip() if out.strip() else NA
    except Exception:  # noqa: BLE001
        return NA


def cpu_name() -> str:
    """CPU 型号：Windows 走注册表，其它平台退回 platform.processor()。"""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except Exception:  # noqa: BLE001
            pass
    return platform.processor() or NA


def device_info() -> dict[str, Any]:
    """返回 CPU / GPU / CUDA 的完整可用性信息。"""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_name": cpu_name(),
        "cpu_threads_torch": torch.get_num_threads(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_count": torch.cuda.device_count(),
    }
    if not torch.cuda.is_available():
        info["gpu"] = None
        info["why_no_cuda"] = (
            "PyTorch 为 CPU 版本（torch.version.cuda 为空）"
            if torch.version.cuda is None
            else "已装 CUDA 版 PyTorch，但未检测到可用的 NVIDIA 设备或驱动"
        )
        return info

    p = torch.cuda.get_device_properties(0)
    info["gpu"] = {
        "name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "vram_total_mib": round(p.total_memory / 1024 ** 2),
        "tensor_core_arch": p.major >= 7,  # Volta/Turing 起才有 Tensor Core
        "source": "torch.cuda.get_device_properties",
    }
    info["driver"] = _smi("driver_version")
    info["power_limit_w"] = _smi("power.limit")
    return info


def telemetry() -> dict[str, str]:
    """一次瞬时遥测。采样间隔有限，短任务可能取不到峰值，必须注明。"""
    return {
        "gpu_util_pct": _smi("utilization.gpu"),
        "mem_used_mib": _smi("memory.used"),
        "temp_c": _smi("temperature.gpu"),
        "power_w": _smi("power.draw"),
        "clock_sm_mhz": _smi("clocks.sm"),
        "sampled_at": datetime.now().isoformat(timespec="seconds"),
        "method": "nvidia-smi 瞬时采样，非峰值统计",
    }


def vram_state() -> dict[str, float]:
    """PyTorch 显存计数器（需在 GPU 上有分配后调用）。"""
    if not torch.cuda.is_available():
        return {"allocated_mib": 0.0, "reserved_mib": 0.0, "peak_mib": 0.0}
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / 1024 ** 2, 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / 1024 ** 2, 2),
        "peak_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2),
    }
