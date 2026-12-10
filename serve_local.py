#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""兼容入口：v0.1 的静态报告服务器，现已改为启动 v0.2 工作台。

保留这个文件是为了让旧文档、旧快捷方式里的命令仍然能用；
实际服务由 `workbench/server.py` 提供（硬件检测、实验运行、日志流、
任务取消、素材上传、结果画廊）。同样只绑定 127.0.0.1，不开启公网分享。

旧报告的静态页面仍然可以访问：
    实验报告.html / P0_实验报告.html / V02_验收报告.html
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("提示：serve_local.py 已并入 v0.2 工作台，正在转交 workbench/server.py …")
    target = ROOT / "workbench" / "server.py"
    sys.argv = [str(target), "--port", "8765"]
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
