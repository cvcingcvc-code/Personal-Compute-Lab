# GitHub 发布前安全与许可证审查

审查时间：2026-12-09，0.2.1 补审：2026-12-10。本轮**未创建远程仓库、未推送代码、未公开本地数据**。

## 1. 数据隐私

| 检查项 | 结果 | 说明 |
|---|---|---|
| 私人照片 / 录音 | 未发现 | 图片为程序生成合成图；语音由 edge-tts 本机合成；视频为 FFmpeg testsrc |
| 绝对路径 | 已清理 | `exp03_results.json` 的 ffmpeg 路径改为文件名；`exp04_results.json` 的缓存路径改为 `~/.cache/whisper/tiny.pt`；视频/音频文件名改为 basename |
| 序列号 / 用户名 | 未发现 | 结果仅含 GPU 型号、驱动版本、CPU 型号描述 |
| API Key / token / .env | 未发现 | `.gitignore` 已排除 |
| 原始文件被覆盖 | 否 | 所有输出写入独立 `expNN_outputs/` |

## 2. 网络安全

- 脚本不上传数据、不连接矿池、不操作钱包、不常驻后台。
- 本地服务只绑定 `127.0.0.1:8765`；不启用 Gradio share / ngrok / 隧道。
- 模型下载只使用官方 HTTPS 来源：GitHub Releases 与 OpenAI Azure Blob；校验和已记录。
- 代理环境变量可能为失效配置，文档已说明取消方式。

### 2.1 工作台上传接口（0.2.1 新增的对外入口）

素材上传是本项目唯一接受外部写入的接口，独立复查如下：

| 风险 | 处理 |
|---|---|
| 路径穿越（`../../`） | 只取 `basename`，路径分隔符先统一再切分；落点必须是注册表声明的 `input_dir`，且 `resolve()` 后仍在该目录内 |
| 任意文件写入 | 后缀白名单（12 种图片/视频/音频/文本），文件名必须匹配 `^[\w\u4e00-\u9fa5][\w\u4e00-\u9fa5 .()\-]{0,80}$` |
| 磁盘塞满 | 单文件上限 64 MiB，`Content-Length` 超限在读请求体之前返回 413 |
| 覆盖证据/基线素材 | **永不覆盖**，同名自动加 `_1`、`_2` 序号 |
| 越权访问其他实验目录 | `GET /api/inputs` 与上传都只认注册表里的 `input_dir`，不接受任意目录参数 |
| 远程投递恶意文件 | 只会写到本机 `127.0.0.1`，不监听外网；上传内容不会被服务端执行 |

## 3. 许可证

| 项目 | 结论 |
|---|---|
| 本项目代码 | MIT（`LICENSE`） |
| Real-ESRGAN 代码 | BSD-3-Clause |
| RealESRGAN_x4plus 权重 | 官方未单独声明权重许可，按仓库许可理解；商用前需自行确认 |
| GFPGAN | 主体 Apache-2.0，但第三方含 CC BY-NC-SA 4.0 与 NVIDIA 非商业条款；**默认关闭**，未参与本轮实验 |
| openai-whisper | MIT |
| edge-tts | LGPL-3.0-only AND MIT，仅开发期生成素材，不作为运行时依赖分发 |
| FFmpeg Gyan full build | `--enable-gpl --enable-version3`，按 GPLv3+ 使用，不随仓库分发 |
| PyTorch / NumPy 等 | 组合许可证，见 `THIRD_PARTY_LICENSES.md` |

## 4. 已知残留风险

1. 结果 JSON 中保留 GPU 型号、驱动版本与 CPU 描述。这些不是序列号，但如果贡献者要求完全匿名，可在提交前手动打码。
2. 本机 `WSS_PROXY` 等环境变量曾指向失效代理；仓库文档只说明如何取消，不写入任何代理凭据。
3. `weights/*.pth` 与生成的多媒体目录已被 `.gitignore` 排除，但仍存在于本地工作区；提交前请确认 `git status` 无这些文件。
4. GFPGAN 代码未引入仓库，但若后续贡献者启用，需要重新做许可证审查。

## 5. 结论

在没有用户明确确认前，不执行 `git init`（当前目录尚非 Git 仓库）、不创建远程仓库、不推送。若决定开源，按 `README.md` → `REPRODUCE.md` → `THIRD_PARTY_LICENSES.md` 顺序核查即可。
