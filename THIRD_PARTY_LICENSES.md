# 第三方许可证说明

本文件记录 Personal-Compute-Lab 实际使用或验证过的第三方组件许可证。版本来自本机 `pip show` / `ffmpeg -L` 的真实输出。

| 组件 | 版本 | 许可证 | 用途 | 来源 / 备注 |
|---|---|---|---|---|
| PyTorch (torch) | 2.14.1+cu130 | Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND MIT 等组合 | 全部张量计算 | 从 PyTorch 官方 cu130 索引安装 |
| NumPy | 2.5.5 | BSD-3-Clause 等组合 | 数组与图像数据处理 | PyPI |
| Matplotlib | 3.11.2 | Matplotlib License（BSD 风格） | 实验 01 对比图 | PyPI |
| Pillow | 13.0.0 | MIT-CMU | 图像读写与拼图 | PyPI |
| openai-whisper | 20250625 | MIT | 实验 04 语音识别 | PyPI |
| numba | 0.68.1 | BSD | Whisper 依赖 | PyPI |
| llvmlite | 0.50.0 | BSD-2-Clause / Apache-2.0 WITH LLVM-exception | Whisper 依赖 | PyPI |
| tiktoken | 0.14.0 | MIT | Whisper 依赖 | PyPI |
| requests | 2.34.2 | Apache-2.0 | Whisper 依赖 | PyPI |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | 进度显示 | PyPI |
| regex | 2026.12.8 | Apache-2.0 AND CNRI-Python | Whisper 依赖 | PyPI |
| edge-tts | 7.4.2 | LGPL-3.0-only AND MIT | **仅开发期生成测试音频** | 不随项目分发；测试音频为本机合成 |
| FFmpeg (Gyan full build) | 8.1.1-full_build | `--enable-gpl --enable-version3`，按 GPLv3+ 条款使用 | 实验 03 视频编码与画质测量 | 外部可执行程序，不随仓库分发；用户需自行安装 |
| Real-ESRGAN（代码） | - | BSD-3-Clause | 网络结构参考（本项目自行实现 RRDBNet） | https://github.com/xinntao/Real-ESRGAN |
| RealESRGAN_x4plus（权重） | v0.1.0 | 官方 model_zoo 未对权重单独声明许可，按仓库 LICENSE 理解 | 实验 02 超分模型 | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth |
| GFPGAN | - | 主体 Apache-2.0；第三方含 DFDNet CC BY-NC-SA 4.0、NVIDIA License 非商业条款 | **默认关闭，未启用** | https://github.com/TencentARC/GFPGAN |

## 重要提示

1. 本项目代码为 MIT，但 **不包含**任何第三方模型权重或可执行程序；这些文件由用户按上述来源自行下载。
2. GFPGAN 因非商业条款与 Python 3.13 / NumPy 2 兼容性未验证，实验 02 中默认关闭。若你启用它，请自行确认是否符合你的使用场景。
3. FFmpeg 的 Gyan full build 开启了 GPL/version3；如果对本项目的分发形式有疑问，请改用符合你许可需求的 FFmpeg 构建。
4. 仓库中的 `results*.json` / `results*.csv` 是本机真实测量数据，包含 GPU 型号、驱动版本等硬件信息，但不包含序列号、用户名或绝对路径。
