#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地中文工作台（实验中心）

设计取舍（为什么不直接上 Gradio）
    1. 需求是"跑子进程 + 流式日志 + 可取消 + 展示结果文件"，标准库
       http.server 足够，零新增依赖，干净虚拟环境装完就能跑；
    2. Gradio 会额外引入数十个包（体积大、与 Python 3.13 的兼容性需重新验证），
       而它擅长的是"函数即界面"，不擅长长任务日志与取消；
    3. 若后续要做交互式滑杆调参，再把 Gradio 作为可选前端接入即可，
       当前 REST 接口已经能复用。

安全边界
    - 默认只绑定 127.0.0.1，不监听 0.0.0.0，也不自动开启任何公网隧道；
    - 只允许执行注册表里登记过的脚本，参数按白名单校验；
    - 静态文件与产物文件的路径必须落在项目目录内，拒绝 ../ 穿越。

启动
    python workbench/server.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from lablib import hwinfo, registry  # noqa: E402

ALLOWED_SUFFIX = {".json", ".csv", ".png", ".jpg", ".jpeg", ".webp", ".md", ".html", ".mp4", ".srt", ".txt"}

# 素材上传：只接受这些类型、这个大小以内；文件名必须干净；永不覆盖已有文件
UPLOAD_SUFFIX = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mov", ".wav", ".mp3", ".m4a", ".flac", ".txt"}
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
NAME_OK = re.compile(r"^[\w\u4e00-\u9fa5][\w\u4e00-\u9fa5 .()\-]{0,80}$")

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
MAX_JOBS = 20

# 从日志里认进度用的模式（tqdm / huggingface_hub / ollama 三种写法都覆盖）
_RE_PCT = re.compile(r"(\d{1,3})\s*%")
_RE_RATE = re.compile(r"([\d.]+)\s*([KMG]i?B?)\s*/\s*s", re.IGNORECASE)
_RE_PAIR = re.compile(r"([\d.]+)\s*([KMG]i?B?)\s*/\s*([\d.]+)\s*([KMG]i?B?)", re.IGNORECASE)
_STAGE_HINTS = (
    ("pulling", "拉取模型"),
    ("downloading", "下载模型"),
    ("下载", "下载"),
    ("loading", "加载模型"),
    ("加载", "加载模型"),
    ("collecting", "安装依赖"),
    ("installing", "安装依赖"),
    ("building wheel", "编译依赖"),
)


def parse_progress(lines: list[str]) -> dict[str, Any] | None:
    """从日志尾部识别下载/加载进度。

    识别不到就返回 None——宁可界面不显示进度条，也不凭空编一个百分比。
    """
    for ln in reversed(lines[-40:]):
        m = _RE_PCT.search(ln)
        if not m:
            continue
        pct = int(m.group(1))
        if pct > 100:
            continue
        stage = "进行中"
        low = ln.lower()
        for key, label in _STAGE_HINTS:
            if key in low:
                stage = label
                break
        rate = ""
        rm = _RE_RATE.search(ln)
        if rm:
            rate = f"{rm.group(1)} {rm.group(2)}/s"
        moved = ""
        pm = _RE_PAIR.search(ln)
        if pm:
            moved = f"{pm.group(1)} {pm.group(2)} / {pm.group(3)} {pm.group(4)}"
        return {"pct": pct, "stage": stage, "rate": rate, "moved": moved, "line": ln.strip()[:200]}
    return None


# ------------------------------------------------------------------ 素材上传
def input_dir_of(exp: dict) -> Path | None:
    """实验声明的素材目录，必须落在项目内。"""
    rel = exp.get("input_dir")
    if not rel:
        return None
    p = (BASE / rel).resolve()
    try:
        p.relative_to(BASE.resolve())
    except ValueError:
        return None
    return p


def list_inputs(exp: dict) -> list[dict[str, Any]]:
    d = input_dir_of(exp)
    if d is None or not d.is_dir():
        return []
    out = []
    for f in sorted(d.iterdir()):
        if f.is_file():
            out.append({"name": f.name, "size": f.stat().st_size})
    return out


def save_upload(exp_id: str, filename: str, data: bytes) -> dict[str, Any]:
    """把上传的素材落到该实验的输入目录，绝不覆盖已有文件。"""
    exp = registry.get(exp_id)
    if not exp:
        raise ValueError("未知实验")
    d = input_dir_of(exp)
    if d is None:
        raise ValueError("该实验不接受上传素材")
    raw = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if not raw:
        raise ValueError("缺少文件名")
    suffix = Path(raw).suffix.lower()
    if suffix not in UPLOAD_SUFFIX:
        raise ValueError(f"不支持的文件类型：{suffix or '无后缀'}（允许 {', '.join(sorted(UPLOAD_SUFFIX))}）")
    stem = Path(raw).stem
    if not NAME_OK.match(stem):
        raise ValueError("文件名只能包含中英文、数字、空格、下划线、点、括号和短横线")
    if not data:
        raise ValueError("文件内容为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB 上限")
    d.mkdir(parents=True, exist_ok=True)
    target = d / f"{stem}{suffix}"
    n = 1
    while target.exists():          # 与基线素材重名时加序号，绝不覆盖原文件
        target = d / f"{stem}_{n}{suffix}"
        n += 1
    target.write_bytes(data)
    return {"name": target.name, "size": len(data), "dir": d.relative_to(BASE).as_posix()}


# ------------------------------------------------------------------ 参数校验
def build_command(exp: dict, params: dict[str, Any]) -> list[str]:
    """把界面参数翻译成命令行，只接受注册表声明过的名字与类型。"""
    cmd = [sys.executable, str(BASE / exp["script"])]
    for spec in exp.get("params", []):
        name = spec["name"]
        if name not in params or params[name] in ("", None):
            continue
        val = params[name]
        flag = "--" + name.replace("_", "-")
        t = spec["type"]
        if t == "int":
            try:
                ival = int(val)
            except (TypeError, ValueError):
                raise ValueError(f"{spec['label']} 必须是整数") from None
            lo, hi = spec.get("min"), spec.get("max")
            if lo is not None and ival < lo or hi is not None and ival > hi:
                raise ValueError(f"{spec['label']} 超出范围 {lo}~{hi}")
            cmd += [flag, str(ival)]
        elif t == "choice":
            if str(val) not in spec["choices"]:
                raise ValueError(f"{spec['label']} 只能是 {spec['choices']}")
            cmd += [flag, str(val)]
        else:
            sval = str(val)
            if len(sval) > 200 or any(c in sval for c in ("\n", "\r", "|", "&", ";")):
                raise ValueError(f"{spec['label']} 含非法字符")
            cmd += [flag, sval]
    return cmd


# ------------------------------------------------------------------ 任务执行
def runner(job_id: str) -> None:
    job = JOBS[job_id]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    try:
        proc = subprocess.Popen(
            job["cmd"], cwd=str(BASE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env, bufsize=1,
        )
    except Exception as exc:  # noqa: BLE001
        with JOBS_LOCK:
            job["status"] = "failed"
            job["log"].append(f"[启动失败] {type(exc).__name__}: {exc}")
            job["ended"] = time.time()
        return

    job["pid"] = proc.pid
    assert proc.stdout is not None
    for line in proc.stdout:
        with JOBS_LOCK:
            job["log"].append(line.rstrip("\n"))
            if len(job["log"]) > 800:
                job["log"] = job["log"][-800:]
        if job.get("cancel_requested"):
            proc.terminate()
            break
    rc = proc.wait()
    with JOBS_LOCK:
        job["returncode"] = rc
        job["ended"] = time.time()
        if job.get("cancel_requested"):
            job["status"] = "cancelled"
        else:
            job["status"] = "succeeded" if rc == 0 else "failed"
        job["artifacts"] = collect_artifacts(job["exp"])


def collect_artifacts(exp: dict) -> list[dict[str, Any]]:
    """收集该实验声明的结果文件与同目录下的图片，供界面展示。"""
    rel = exp.get("result_file")
    if not rel:
        return []
    p = BASE / rel
    items: list[dict[str, Any]] = []
    if p.exists() and p.suffix in ALLOWED_SUFFIX:
        items.append({"path": rel, "kind": "data", "size": p.stat().st_size})
    folder = p.parent
    if folder.is_dir():
        for f in sorted(folder.iterdir(), key=lambda x: -x.stat().st_mtime if x.is_file() else 0):
            if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                r = f.relative_to(BASE).as_posix()
                if not any(i["path"] == r for i in items):
                    items.append({"path": r, "kind": "image", "size": f.stat().st_size})
            if len(items) >= 12:
                break
    return items


def start_job(exp_id: str, params: dict[str, Any]) -> dict[str, Any]:
    exp = registry.get(exp_id)
    if not exp:
        raise ValueError("未知实验")
    script = BASE / exp["script"]
    if not script.exists():
        raise ValueError(f"脚本不存在：{exp['script']}")
    cmd = build_command(exp, params)
    with JOBS_LOCK:
        if len(JOBS) >= MAX_JOBS:
            oldest = min(JOBS.items(), key=lambda kv: kv[1]["started"])
            if oldest[1]["status"] in ("succeeded", "failed", "cancelled"):
                JOBS.pop(oldest[0], None)
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {
            "id": job_id, "exp": exp, "cmd": cmd, "params": params,
            "status": "running", "started": time.time(), "ended": None,
            "log": [f"$ {' '.join(Path(c).name if i < 2 else c for i, c in enumerate(cmd))}"],
            "returncode": None, "artifacts": [], "cancel_requested": False, "pid": None,
        }
    threading.Thread(target=runner, args=(job_id,), daemon=True).start()
    return {"job_id": job_id}


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "GPULabWorkbench/0.2"

    def log_message(self, fmt: str, *args: Any) -> None:  # 静音默认访问日志，避免刷屏
        pass

    # ---------- 工具
    def _json(self, obj: Any, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _safe_path(self, rel: str) -> Path | None:
        rel = unquote(rel).lstrip("/")
        p = (BASE / rel).resolve()
        try:
            p.relative_to(BASE.resolve())
        except ValueError:
            return None
        if not p.exists() or not p.is_file() or p.suffix.lower() not in ALLOWED_SUFFIX:
            return None
        return p

    def _file(self, rel: str) -> None:
        p = self._safe_path(rel)
        if p is None:
            self._json({"error": "文件不存在或不允许访问"}, 404)
            return
        ctype, _ = mimetypes.guess_type(p.name)
        data = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ---------- 路由
    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        path = u.path

        if path in ("/", "/index.html"):
            self._file("workbench/index.html")
            return
        if path.startswith("/static/"):
            self._file("workbench/" + path[len("/static/"):])
            return
        if path.startswith("/files/"):
            self._file(path[len("/files/"):])
            return

        if path == "/api/hw":
            self._json({
                "device": hwinfo.device_info(),
                "telemetry": hwinfo.telemetry(),
                "vram": hwinfo.vram_state(),
                "cpu_threads": os.cpu_count(),
            })
            return
        if path == "/api/experiments":
            self._json({
                "experiments": registry.all_experiments(),
                "categories": registry.categories(),
            })
            return
        if path == "/api/jobs":
            since = float(q.get("since", ["0"])[0] or 0)
            with JOBS_LOCK:
                out = []
                for j in JOBS.values():
                    if j["started"] < since:
                        continue
                    out.append({
                        "id": j["id"], "exp": j["exp"]["id"], "title": j["exp"]["title"],
                        "status": j["status"], "started": j["started"], "ended": j["ended"],
                        "returncode": j["returncode"], "artifacts": j["artifacts"],
                        "n_lines": len(j["log"]), "progress": parse_progress(j["log"]),
                    })
            self._json({"jobs": sorted(out, key=lambda x: -x["started"])})
            return

        m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})", path)
        if m:
            jid = m.group(1)
            with JOBS_LOCK:
                j = JOBS.get(jid)
                if not j:
                    self._json({"error": "任务不存在"}, 404)
                    return
                since = int(q.get("since", ["0"])[0] or 0)
                payload = {
                    "id": jid, "status": j["status"], "returncode": j["returncode"],
                    "started": j["started"], "ended": j["ended"],
                    "artifacts": j["artifacts"],
                    "log": j["log"][since:], "next": len(j["log"]),
                    "elapsed": round((j["ended"] or time.time()) - j["started"], 2),
                    "progress": parse_progress(j["log"]),
                }
            self._json(payload)
            return

        if path == "/api/history":
            hist = []
            for exp in registry.all_experiments():
                rel = exp.get("result_file")
                p = BASE / rel if rel else None
                if p and p.exists():
                    mtime = p.stat().st_mtime
                    hist.append({
                        "id": exp["id"], "title": exp["title"],
                        "mtime": datetime.fromtimestamp(mtime).isoformat(timespec="seconds"),
                        "mtime_ts": mtime,
                        "size": p.stat().st_size, "path": rel,
                    })
            # 按真实时间戳排序；界面显示用的是格式化的字符串，不要混用两者
            self._json({"history": sorted(hist, key=lambda x: -x["mtime_ts"])})
            return

        if path == "/api/inputs":
            exp = registry.get((q.get("exp", [""])[0] or ""))
            if not exp:
                self._json({"error": "未知实验"}, 400)
                return
            self._json({
                "dir": exp.get("input_dir"),
                "max_mib": MAX_UPLOAD_BYTES // (1024 * 1024),
                "suffixes": sorted(UPLOAD_SUFFIX),
                "files": list_inputs(exp),
            })
            return

        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)

        # 素材上传走原始二进制，必须在 JSON 大小上限之前处理
        if u.path == "/api/upload":
            if length <= 0:
                self._json({"error": "请求体为空"}, 400)
                return
            if length > MAX_UPLOAD_BYTES:
                self._json({"error": f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB 上限"}, 413)
                return
            exp_id = (parse_qs(u.query).get("exp", [""])[0] or "")
            data = self.rfile.read(length)
            fname = unquote(self.headers.get("X-Filename") or "")
            try:
                info = save_upload(exp_id, fname, data)
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
                return
            self._json(info, 201)
            return

        if length > 64 * 1024:
            self._json({"error": "请求体过大"}, 413)
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._json({"error": "请求体不是合法 JSON"}, 400)
            return

        if u.path == "/api/run":
            try:
                res = start_job(str(body.get("id", "")), body.get("params") or {})
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
                return
            self._json(res, 202)
            return

        m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})/cancel", u.path)
        if m:
            jid = m.group(1)
            with JOBS_LOCK:
                j = JOBS.get(jid)
                if not j:
                    self._json({"error": "任务不存在"}, 404)
                    return
                if j["status"] != "running":
                    self._json({"error": f"任务已结束：{j['status']}"}, 409)
                    return
                j["cancel_requested"] = True
            self._json({"ok": True, "message": "已发送取消请求"})
            return

        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU Lab 本地工作台")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="默认仅本机；改成 0.0.0.0 会暴露到局域网")
    args = ap.parse_args()

    if args.host != "127.0.0.1":
        print("警告：正在绑定非本机地址，实验产物可能被局域网访问。")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"GPU Lab 工作台已启动：http://{args.host}:{args.port}")
    print(f"实验数量：{len(registry.all_experiments())}  项目目录：{BASE}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭…")
        httpd.shutdown()


if __name__ == "__main__":
    main()
