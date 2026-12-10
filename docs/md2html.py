#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把项目里的 Markdown 报告转成单文件 HTML（无第三方依赖）。

只支持本项目实际用到的语法：标题、段落、粗体、行内代码、表格、无序/有序列表、
围栏代码块、引用块、分隔线、链接。够用即可，不追求通用。
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

CSS = """
:root{--bg:#f6f7f9;--panel:#fff;--ink:#1c2330;--muted:#65707f;--line:#e3e7ee;
--accent:#2b6cb0;--accent-soft:#eaf1fa;--mono:"Cascadia Mono",Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.75 "Microsoft YaHei","Segoe UI",system-ui,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:28px 22px 60px}
h1{font-size:26px;margin:0 0 6px;letter-spacing:.2px}
h2{font-size:19px;margin:34px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:16px;margin:22px 0 8px;color:#2c3c52}
h1,h2,h3{font-weight:600}
p{margin:9px 0}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
code{background:var(--accent-soft);color:#1d4e89;padding:1px 5px;border-radius:4px;
font-family:var(--mono);font-size:.9em}
pre{background:#fbfcfd;border:1px solid var(--line);border-radius:8px;padding:12px 14px;
overflow:auto;font-family:var(--mono);font-size:13px;line-height:1.6}
pre code{background:none;color:inherit;padding:0}
table{width:100%;border-collapse:collapse;margin:12px 0;font-size:13.5px;
background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#f2f5f9;color:var(--muted);font-weight:600;white-space:nowrap}
tr:last-child td{border-bottom:none}
blockquote{margin:12px 0;padding:9px 14px;background:var(--accent-soft);
border-left:3px solid var(--accent);border-radius:0 6px 6px 0;color:#2c3c52}
blockquote p{margin:0}
ul,ol{margin:8px 0 8px 22px;padding:0}
li{margin:4px 0}
hr{border:none;height:1px;background:var(--line);margin:26px 0}
strong{font-weight:600}
.note{font-size:12.5px;color:var(--muted);margin-top:8px}
"""


def inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def table_html(lines: list[str]) -> str:
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    header, body = rows[0], rows[2:] if len(rows) > 2 else []
    out = ["<table><thead><tr>"]
    out += [f"<th>{inline(c)}</th>" for c in header]
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def convert(md: str, title: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(html.escape(lines[i]))
                i += 1
            i += 1
            out.append("<pre><code>" + "\n".join(buf) + "</code></pre>")
            continue

        if re.match(r"^\|.*\|$", line.strip()) and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            buf = []
            while i < len(lines) and re.match(r"^\|.*\|$", lines[i].strip()):
                buf.append(lines[i])
                i += 1
            out.append(table_html(buf))
            continue

        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            i += 1
            continue

        if line.strip() in ("---", "***"):
            out.append("<hr>")
            i += 1
            continue

        if line.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip(">").strip())
                i += 1
            out.append("<blockquote><p>" + inline(" ".join(buf)) + "</p></blockquote>")
            continue

        if re.match(r"^[-*]\s+", line):
            buf = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i]):
                buf.append(re.sub(r"^[-*]\s+", "", lines[i]))
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in buf) + "</ul>")
            continue

        if re.match(r"^\d+\.\s+", line):
            buf = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i]):
                buf.append(re.sub(r"^\d+\.\s+", "", lines[i]))
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in buf) + "</ol>")
            continue

        if not line.strip():
            i += 1
            continue

        out.append(f"<p>{inline(line)}</p>")
        i += 1

    return (
        f"<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
        f"<div class=\"wrap\">{''.join(out)}"
        f"<p class=\"note\">由 GPU Lab 的 Markdown 报告自动生成，数据与 Markdown 版本一致。</p>"
        f"</div></body></html>"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="V02_验收报告.md")
    ap.add_argument("--output", default="V02_验收报告.html")
    args = ap.parse_args()
    src = Path(args.input)
    md = src.read_text(encoding="utf-8")
    Path(args.output).write_text(convert(md, src.stem), encoding="utf-8")
    print(f"生成 {args.output}（{len(md)} 字符）")


if __name__ == "__main__":
    main()
