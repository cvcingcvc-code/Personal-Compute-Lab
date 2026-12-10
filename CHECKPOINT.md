# CHECKPOINT：当前进度快照

> 用途：让下一个接手的人（包括未来的自己或 AI）在 5 分钟内知道"做到哪了、数据在哪、下一步是什么"。
> 更新时间：2026-12-10 21:20（V0.2 收尾补丁 0.2.1）

## 一、一句话现状

V0.2 的六大块（复核、生产能力、训练教学、算力经济、工作台、开源交付）**都已在本机真实运行并产出数据**；剩余未完成项集中在"需要额外软件或更大硬件"的三处，已在下方明确列出，未做任何伪造。

## 二、已完成且已验证（可重跑）

| 模块 | 脚本 | 结果文件 | 关键实测 |
|---|---|---|---|
| 矩阵乘法 | `benchmark.py` | `results.json` | N=4096 GPU 7.42×，显存峰值 200 MiB |
| 图片增强 | `exp02_image_enhance.py` | `exp02_results.json` | CPU 29.19 s / GPU 0.647 s（45×） |
| 视频编码 | `exp03_video_encode.py` | `exp03_results.json` | 720p NVENC 0.892 s vs x264 2.665 s |
| 语音识别 | `exp04_speech_to_text.py` | `exp04_results.json` | CER 0.333（合成语音） |
| 批量图片 | `modules/image_batch/batch_pipeline.py` | `exp05_outputs/results.json` | 61.2 张/分（GPU），同图 CPU 慢 17× |
| 抠图 | `modules/bg_remove/remove_bg.py` | `exp06_outputs/results.json` | U-2-Net 0.63 s/张，软边占 0.98% |
| 视频超分 | `modules/video_sr/video_sr.py` | `exp07_outputs/results.json` | 11.44 s/720p 帧，显存 875 MiB |
| 本地推理 | `modules/ollama/ollama_probe.py` | `exp08_outputs/comparison.json` | CPU 246 tok/s，GPU 248 tok/s |
| 张量显存 | `modules/training/tensor_vram.py` | `exp09_outputs/results.json` | 训练显存 = 参数 ×4.13 |
| 传输成本 | `modules/training/transfer_cost.py` | `exp10_outputs/results.json` | 5.3–6.0 GB/s；256 MiB ≈ 7.9 次矩阵乘 |
| 自动求导 | `modules/training/autograd_lab.py` | `exp11_outputs/results.json` | 解析=autograd；lr=1.05 发散 |
| MNIST | `modules/training/mnist_train.py` | `exp12_outputs/results.json` | GPU 35.4 s / CPU 56.1 s，val 98.4%；拆分见 R4 |
| 哈希/PoW | `modules/hash/pow_lab.py` | `exp13_outputs/results.json` | 0.61 MH/s（CPU），吞吐 270–352 MiB/s |
| 成本模型 | `modules/cost/cost_model.py` | `exp14_outputs/cost_report.json` | 1000 张 GPU 成本 208.61 元（人工占主导） |
| 文生图 | `modules/sd/sd_probe.py` | `exp15_outputs/results.json` | tiny-sd 8 步 8.14 s，1386 MiB |
| LoRA | `modules/training/lora_check.py` | `exp16_outputs/results.json` | 可训练 4.55%，显存 43.0 vs 53.7 MiB |
| 工作台 | `workbench/server.py` | — | 任务/日志/取消/画廊/素材上传/下载进度全部实测通过 |

复核 R4 补充：`review/review04_mnist_dataloader.py` 把"MNIST 为啥只快 1.6×"从推断变成测量——
GPU 一轮里 80.3% 时间不在算；纯计算 GPU 比 CPU 快 3.26×；Windows 上 `num_workers>0` 反而更慢。

复核数据文件：`review/review01_matmul.json`、`review01b_thread_effect.json`、`review02_image.json`、`review03_whisper.json`、`review04_mnist_dataloader.json`。

## 二之二、交付侧（0.2.1 补齐）

| 项 | 状态 |
|---|---|
| 中英文 README | 对等重写，均覆盖 16 个实验与三处修正结论 |
| 一键安装/启动/测试/卸载 | `start_windows.bat` 四模式，卸载需交互确认 |
| 新手教程 | `docs/TUTORIAL.md`（10 步） |
| 贡献指南 | `CONTRIBUTING.md` 按 `modules/` + 注册表流程重写 |
| 复现命令 | `REPRODUCE.md` 覆盖 16 个实验 + 5 份复核脚本 |
| 自检 | 32 项，`start_windows.bat test` 可跑 |

## 三、明确未完成（阻塞，不是"没做"）

| 项 | 原因 | 需要什么 |
|---|---|---|
| 抠图 GPU 加速 | 安装的是 CPU 版 onnxruntime，provider 无 CUDA | `onnxruntime-gpu` + 与 CUDA 12 匹配的 cuDNN |
| ComfyUI 集成 | 未安装，需独立环境与自定义节点 | 用户确认后另建 venv 安装 |
| 7B 级 LoRA | fp16 权重 14 GB > 6 GB 显存 | 需 QLoRA 4bit 量化（未验证）或更大显存 |
| AMD/Intel/Apple | 无硬件 | 需要对应设备实测 |
| Gradio 前端 | 评估后未采用（标准库已够用） | 若需滑杆调参再引入 |

## 四、如何继续（给下一个人的操作顺序）

```bash
cd gpu_lab
.venv\Scripts\python.exe workbench\server.py      # 打开 http://127.0.0.1:8765
```

1. 先跑 `python -m unittest discover -s tests -v`，确认环境和数据都还在；
2. 想改某个实验 → 看 `lablib/registry.py` 里该实验的 `params` 白名单，改脚本时保持参数名一致；
3. 新增实验 → 在 `registry.py` 加一条（id/脚本/状态/原理/依赖/许可/局限），工作台会自动出现；
4. 改结论前 → 先跑对应的 `review/*.py` 生成对照组，禁止只改文字。

## 五、本轮踩过的坑（避免重复）

1. 中文引号写进 Python 字符串会直接语法错误 → 用 `「」` 或转义。
2. `torch.backends.cudnn.allow_fp16_reduced_precision_reduction` 在 torch 2.14 已移除，不能写死。
3. `MultiheadAttention` 内部的 `out_proj` 不能包成自定义 Linear，它会直接读 `.weight`。
4. Ollama 默认 cuda_v13 后端在本机崩溃，必须 `OLLAMA_LLM_LIBRARY=cuda_v12`。
5. 开代理时 edge-tts / whisper 下载会失败，下载类命令要清空 `*_PROXY`。
6. 无头 Chrome 截图必须传 Windows 绝对路径，否则报"系统找不到指定的路径"。
7. **不要在受限沙箱里跑 `workbench/server.py`**：子进程被拦，表现为遥测全 `N/A`、
   任务 `returncode=5` 秒退。这是环境限制，不是工作台 bug——换真实终端启动即可。
8. `ThreadingHTTPServer` 在 Windows 上 `allow_reuse_address=True`，**同一端口能被两个进程同时监听**，
   排查"改了代码没生效"时先 `netstat -ano | grep 端口` 看是不是有旧进程还活着。
9. `/api/history` 里 `mtime` 是格式化字符串，排序要用另存的 `mtime_ts`，不要对字符串调 `.timestamp()`。
10. 短测量（二十几秒级）**单次结果不可用**：R4 第一版每配置只跑 1 次，两次运行结论方向相反。
    现在 `review04` 强制 `--reps 3` 只报中位数与极差。

## 六、仓库状态

- 当前目录**不是 Git 仓库**，未创建远程仓库、未推送任何内容。
- 大文件（`weights/`、`tools/`、`data/`、`*_outputs/`）已写入 `.gitignore`，不会进版本库。
- 结果文件中的本机绝对路径已清理为相对路径或文件名。
