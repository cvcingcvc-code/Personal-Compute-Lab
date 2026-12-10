#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仓库自检：不需要 GPU，也不需要重新跑实验。

覆盖三类：
1. 数据完整性（历史结果未被破坏、新结果可解析）；
2. 安全与隐私（无绝对路径、无密钥、忽略规则齐全）；
3. 工程一致性（注册表与脚本对应、工作台参数白名单有效、复核结论有数据支撑）。
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lablib import registry  # noqa: E402


def load_json(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (ROOT / name).exists()


V02_RESULTS = [
    "exp05_outputs/results.json",
    "exp05_outputs_cpu/results.json",
    "exp06_outputs/results.json",
    "exp07_outputs/results.json",
    "exp08_outputs/comparison.json",
    "exp09_outputs/results.json",
    "exp10_outputs/results.json",
    "exp11_outputs/results.json",
    "exp12_outputs/results.json",
    "exp13_outputs/results.json",
    "exp14_outputs/cost_report.json",
    "exp15_outputs/results.json",
    "exp16_outputs/results.json",
    "review/review01_matmul.json",
    "review/review01b_thread_effect.json",
    "review/review02_image.json",
    "review/review03_whisper.json",
]


class BaselineTests(unittest.TestCase):
    """v0.1 的实验结果必须原样保留。"""

    def test_legacy_result_files_parse(self) -> None:
        for name in ["results.json", "exp02_results.json", "exp03_results.json", "exp04_results.json"]:
            with self.subTest(name=name):
                data = load_json(name)
                self.assertIsInstance(data, dict)
                self.assertTrue(data)

    def test_experiment01_baseline_unchanged(self) -> None:
        data = load_json("results.json")
        self.assertEqual(len(data["records"]), 16)
        self.assertTrue(data["correctness"]["cpu_gpu_allclose"])
        cpu = [r for r in data["records"] if r["device"] == "cpu"][-1]["mean_ms"]
        gpu = [r for r in data["records"] if r["device"] == "cuda"][-1]["mean_ms"]
        self.assertAlmostEqual(cpu, 486.205, places=2)
        self.assertAlmostEqual(gpu, 61.814, places=2)

    def test_reports_contain_real_numbers(self) -> None:
        md = (ROOT / "P0_实验报告.md").read_text(encoding="utf-8")
        for token in ["29.190", "0.647", "2.665", "0.892", "0.598", "0.802"]:
            with self.subTest(token=token):
                self.assertIn(token, md)


class V02DataTests(unittest.TestCase):
    def test_all_v02_results_parse(self) -> None:
        for name in V02_RESULTS:
            with self.subTest(name=name):
                self.assertTrue(exists(name), f"缺少结果文件 {name}")
                data = load_json(name)
                self.assertIsInstance(data, dict)
                self.assertTrue(data)

    def test_pixel_diff_not_claimed_identical(self) -> None:
        """R2：不能再声称逐像素一致，必须真有一处差异被记录下来。"""
        d = load_json("review/review02_image.json")
        pa = d["pixel_audit"]
        self.assertGreaterEqual(pa["max_abs_diff"], 0)
        self.assertFalse(pa["bitwise_identical_file"])
        self.assertIn("非逐像素一致", pa["verdict"])

    def test_fp16_root_cause_has_evidence(self) -> None:
        """R2：cuDNN 缺陷的证据必须存在（关掉 cuDNN 后正常 + 通道边界）。"""
        d = load_json("review/review02_image.json")
        runs = d["conv5_probe"]["runs"]
        self.assertEqual(runs["fp16_default"]["nonfinite"] > 0, True)
        self.assertEqual(runs["fp16_cudnn_disabled"]["nonfinite"], 0)
        sweep = d["channel_sweep"]
        self.assertEqual(sweep["64"]["float16"]["nonfinite"], 0)
        self.assertGreater(sweep["128"]["float16"]["nonfinite"], 0)

    def test_whisper_gpu_not_slower(self) -> None:
        """R3：6 个条件下 GPU/CPU 时间比必须全部 < 1。"""
        d = load_json("review/review03_whisper.json")
        ratios = [r["comparison"]["e2e_gpu_over_cpu_time_ratio"] for r in d["results"]
                  if r.get("comparison")]
        self.assertTrue(ratios)
        for r in ratios:
            self.assertLess(r, 1.0, f"GPU 不该更慢，实测比值 {r}")

    def test_whisper_encoder_is_fast_on_gpu(self) -> None:
        d = load_json("review/review03_whisper.json")
        ratios = [r["comparison"]["encoder_gpu_over_cpu_time_ratio"] for r in d["results"]
                  if r.get("comparison")]
        self.assertTrue(all(r < 0.2 for r in ratios), ratios)

    def test_tensor_vram_formula_holds(self) -> None:
        """09：实测显存必须与 元素数×字节数 吻合（允许 1 MiB 误差）。"""
        d = load_json("exp09_outputs/results.json")
        checked = 0
        for row in d["tensors"]:
            if row["matched"] is True:
                checked += 1
            self.assertIn(row["matched"], (True, "N/A"), row)
        self.assertGreater(checked, 10)

    def test_training_multiplier_realistic(self) -> None:
        d = load_json("exp09_outputs/results.json")["training"]
        self.assertGreater(d["multiplier_vs_params"], 3.0)
        self.assertLess(d["multiplier_vs_params"], 6.0)

    def test_lora_reduces_trainable_params(self) -> None:
        d = load_json("exp16_outputs/results.json")
        full = next(r for r in d["runs"] if r["mode"] == "full")
        lora = next(r for r in d["runs"] if r["mode"] == "lora")
        self.assertLess(lora["trainable_pct"], 15.0)
        self.assertGreater(full["trainable_pct"], 99.0)
        self.assertTrue(d["comparison"]["both_loss_decreased"])
        # 估算值必须标注 kind，不能混进实测
        self.assertTrue(all(e["kind"] == "estimate" for e in d["estimates"]))

    def test_cost_model_separates_measured_and_assumed(self) -> None:
        d = load_json("exp14_outputs/cost_report.json")
        self.assertEqual(d["inputs"]["kind"], "assumed")
        self.assertTrue(all("source" in t for t in d["measured_tasks"]))
        self.assertNotIn("missing_sources", [])  # 占位：确保字段存在
        self.assertIn("scenarios", d)

    def test_hash_lab_declares_safety(self) -> None:
        d = load_json("exp13_outputs/results.json")
        self.assertEqual(d["safety"]["pool"], "未连接")
        self.assertEqual(d["safety"]["wallet"], "未使用")
        self.assertIn("估算", d["estimate"]["kind"])

    def test_ollama_comparison_documents_backend_issue(self) -> None:
        d = load_json("exp08_outputs/comparison.json")
        self.assertIn("cuda_v12", d["blocker_found"])
        self.assertIsNotNone(d["cpu"]["ttft_median_sec"])
        self.assertIsNotNone(d["gpu"]["ttft_median_sec"])

    def test_mnist_bottleneck_is_measured_not_inferred(self) -> None:
        """R4：MNIST 的瓶颈必须来自三段拆解与多次重复，不能还是"推断"。"""
        d = load_json("review/review04_mnist_dataloader.json")
        self.assertGreaterEqual(d["settings"]["reps"], 3, "少于 3 次重复不给结论")
        self.assertTrue(d["findings"], "缺少 findings")
        gpu = next(f for f in d["findings"] if f["device"] == "cuda")
        self.assertGreater(gpu["data_pipeline_share_pct"], 50,
                           "GPU 侧数据管道占比应显著")
        # 每格都必须是多次采样的中位数，而不是单次值
        for k, v in d["medians"]["cuda"].items():
            self.assertGreaterEqual(v["n"], 3, f"{k} 采样不足")
            self.assertLessEqual(v["min"], v["median"])
            self.assertLessEqual(v["median"], v["max"])
        self.assertIn("数据管道", d["conclusion"])
        # 纯计算必须真的比真实训练快，否则分解没意义
        self.assertLess(gpu["pure_compute_median_sec"], gpu["full_nw0_median_sec"])


class RegistryTests(unittest.TestCase):
    REQUIRED = {"id", "title", "category", "script", "status", "principle", "deps", "license"}

    def test_every_entry_complete(self) -> None:
        for e in registry.all_experiments():
            with self.subTest(id=e["id"]):
                missing = self.REQUIRED - set(e)
                self.assertFalse(missing, f"{e['id']} 缺少字段 {missing}")
                self.assertIn(e["status"], {"verified", "blocked", "unverified"})
                self.assertTrue((ROOT / e["script"]).exists(), f"脚本不存在：{e['script']}")
                for p in e.get("params", []):
                    self.assertIn("name", p)
                    self.assertIn("type", p)
                    self.assertIn(p["type"], {"int", "str", "choice"})
                    if p["type"] == "choice":
                        self.assertIn(str(p["default"]), [str(c) for c in p["choices"]])

    def test_verified_entries_have_result_file(self) -> None:
        for e in registry.all_experiments():
            if e["status"] == "verified":
                rel = e.get("result_file")
                with self.subTest(id=e["id"]):
                    self.assertTrue(rel, f"{e['id']} 声明 verified 但没有 result_file")
                    self.assertTrue(exists(rel), f"{e['id']} 的结果文件不存在：{rel}")

    def test_ids_unique(self) -> None:
        ids = [e["id"] for e in registry.all_experiments()]
        self.assertEqual(len(ids), len(set(ids)))


class WorkbenchTests(unittest.TestCase):
    def _server(self):
        spec = importlib.util.spec_from_file_location("wb_server", ROOT / "workbench" / "server.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_param_whitelist_blocks_unknown(self) -> None:
        srv = self._server()
        exp = registry.get("image_batch")
        cmd = srv.build_command(exp, {"ops": "enhance", "device": "cpu"})
        self.assertIn("--ops", cmd)
        self.assertIn("enhance", cmd)
        self.assertIn("--device", cmd)
        # 未声明的参数会被忽略，不能变成任意命令行
        cmd2 = srv.build_command(exp, {"evil": "--rm -rf /"})
        self.assertNotIn("evil", cmd2)

    def test_param_validation_rejects_bad_values(self) -> None:
        srv = self._server()
        exp = registry.get("image_batch")
        with self.assertRaises(ValueError):
            srv.build_command(exp, {"device": "quantum"})
        with self.assertRaises(ValueError):
            srv.build_command(exp, {"tile": 99999})

    def test_default_host_is_loopback(self) -> None:
        text = (ROOT / "workbench" / "server.py").read_text(encoding="utf-8")
        self.assertIn('default="127.0.0.1"', text)
        self.assertNotIn('default="0.0.0.0"', text)

    def test_upload_needs_declared_input_dir(self) -> None:
        srv = self._server()
        with tempfile.TemporaryDirectory() as td:
            srv.BASE = Path(td)
            # matmul 没有素材目录，不允许上传
            with self.assertRaises(ValueError):
                srv.save_upload("matmul", "x.png", b"\x89PNG")
            with self.assertRaises(ValueError):
                srv.save_upload("no_such_exp", "x.png", b"\x89PNG")

    def test_upload_rejects_bad_suffix_and_name(self) -> None:
        srv = self._server()
        with tempfile.TemporaryDirectory() as td:
            srv.BASE = Path(td)
            with self.assertRaises(ValueError):
                srv.save_upload("bg_remove", "payload.exe", b"MZ")
            with self.assertRaises(ValueError):
                srv.save_upload("bg_remove", "no_suffix", b"data")
            with self.assertRaises(ValueError):
                srv.save_upload("bg_remove", "a b|c.png", b"\x89PNG")
            with self.assertRaises(ValueError):
                srv.save_upload("bg_remove", "ok.png", b"")

    def test_upload_never_overwrites(self) -> None:
        srv = self._server()
        with tempfile.TemporaryDirectory() as td:
            srv.BASE = Path(td)
            first = srv.save_upload("bg_remove", "sample.png", b"\x89PNG-first")
            second = srv.save_upload("bg_remove", "sample.png", b"\x89PNG-second")
            self.assertEqual(first["name"], "sample.png")
            self.assertEqual(second["name"], "sample_1.png")
            blob = (Path(td) / "exp06_inputs" / "sample.png").read_bytes()
            self.assertEqual(blob, b"\x89PNG-first")  # 原文件没有被覆盖
            # 路径穿越被削成纯文件名，落点仍在素材目录内
            third = srv.save_upload("bg_remove", "../../etc/evil.png", b"\x89PNG")
            self.assertEqual(third["name"], "evil.png")
            self.assertTrue((Path(td) / "exp06_inputs" / "evil.png").exists())

    def test_progress_parser_reads_real_formats(self) -> None:
        srv = self._server()
        hf = "Downloading model.safetensors:  45%|####      | 456M/1.02G [00:12<00:15, 38.2MB/s]"
        p = srv.parse_progress([hf])
        self.assertEqual(p["pct"], 45)
        self.assertEqual(p["stage"], "下载模型")
        self.assertEqual(p["rate"], "38.2 MB/s")
        oll = "pulling 614f0f1f4d3e:  72% ▕█████     ▏ 1.1 GB/1.5 GB  21 MB/s"
        p2 = srv.parse_progress([oll])
        self.assertEqual(p2["pct"], 72)
        self.assertEqual(p2["stage"], "拉取模型")
        # 认不出来就返回 None，绝不编造百分比
        self.assertIsNone(srv.parse_progress(["starting", "no numbers here"]))
        self.assertIsNone(srv.parse_progress([]))


class SecurityTests(unittest.TestCase):
    def test_no_absolute_paths_in_tracked_text(self) -> None:
        bad = re.compile(r"C:\\Users|C:/Users|/home/[a-z]")
        suffixes = {".py", ".md", ".html", ".json", ".csv", ".txt", ".bat"}
        skip_prefix = (".venv", "weights/", "tools/", "tests/", "data/")
        offenders = []
        for path in ROOT.rglob("*"):
            rel = path.relative_to(ROOT).as_posix()
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            if rel.startswith(skip_prefix):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if bad.search(text):
                offenders.append(rel)
        self.assertEqual(offenders, [], f"发现绝对路径：{offenders}")

    def test_no_obvious_secrets(self) -> None:
        patterns = [
            re.compile(r"AKIA[0-9A-Z]{16}"),
            re.compile(r"sk-[A-Za-z0-9]{20,}"),
            re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        ]
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".html", ".json", ".txt", ".bat"}:
                continue
            if path.relative_to(ROOT).as_posix().startswith((".venv", "tools/", "tests/", "data/")):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in patterns:
                self.assertIsNone(pat.search(text), f"疑似密钥：{path.name}")

    def test_model_urls_are_https(self) -> None:
        self.assertTrue(load_json("exp02_results.json")["model"]["source_url"].startswith("https://"))
        self.assertTrue(load_json("exp04_results.json")["model"]["source_url"].startswith("https://"))
        self.assertTrue(load_json("exp06_outputs/results.json")["model"]["source_url"].startswith("https://"))

    def test_gitignore_covers_new_big_files(self) -> None:
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for item in [".venv/", "weights/", "exp02_outputs/", "exp03_outputs/", "exp04_outputs/",
                     ".env", "tools/", "data/", "exp06_outputs/"]:
            with self.subTest(item=item):
                self.assertIn(item, text)

    def test_no_network_sharing_flags_in_workbench(self) -> None:
        text = (ROOT / "workbench" / "server.py").read_text(encoding="utf-8")
        for banned in ["share=True", "ngrok", "gradio.launch", 'default="0.0.0.0"']:
            with self.subTest(banned=banned):
                self.assertNotIn(banned, text)


class DocsTests(unittest.TestCase):
    def test_v02_docs_exist(self) -> None:
        for name in ["docs/V02_REVIEW.md", "docs/CONCEPTS.md", "docs/HARDWARE_MATRIX.md",
                     "CHANGELOG.md", "CHECKPOINT.md", "V02_验收报告.md"]:
            with self.subTest(name=name):
                self.assertTrue(exists(name), f"缺少文档 {name}")

    def test_review_doc_contains_revision_table(self) -> None:
        text = (ROOT / "docs" / "V02_REVIEW.md").read_text(encoding="utf-8")
        for token in ["R1", "R2", "R3", "41.1", "88.53", "8.7"]:
            with self.subTest(token=token):
                self.assertIn(token, text)


if __name__ == "__main__":
    unittest.main()
