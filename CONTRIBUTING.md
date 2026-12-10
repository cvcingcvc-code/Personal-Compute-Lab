# 贡献指南（v0.2）

欢迎贡献新实验模块、文档改进或可复现性修复。这份指南按 v0.2 的真实目录结构重写，
和 v0.1 的区别：新实验不再直接放在根目录，而是放进 `modules/` 并**在注册表登记一条**。

---

## 一、四个硬约束（违反的 PR 不接受）

1. **不破坏已有实验。** `benchmark.py`、`exp02_*`、`exp03_*`、`exp04_*` 及其结果文件是已验证基线。
   自检里有一条专门断言实验 01 的 N=4096 数值未变（486.205 / 61.814 ms）。
2. **数据必须来自真实运行。** 禁止硬编码"看起来合理"的数字。跑不通就写进结果并注明原因，
   不要静默跳过、不要把失败条件算成通过、不要用估算值冒充实测值。
3. **不提交隐私与密钥。** 私人照片、录音、绝对路径、序列号、API Key、token、`.env` 一律不许进库。
   测试素材必须程序生成或来源与许可证明确。
4. **本地优先。** 默认不联网；不开启公网服务或隧道；不做矿池/钱包相关操作；不改电压、不超频。

---

## 二、目录约定

```
lablib/          共享库：hwinfo（硬件/遥测）、timing（三种计时法）、registry（注册表）
modules/<能力>/   新实验放这里，一个能力一个子目录
review/          独立复核脚本（只读历史数据，另写自己的 json）
workbench/       server.py（REST + 子进程）+ index.html（中文界面）
tests/           自检（不需要 GPU、不重跑实验）
docs/            复核报告、概念地图、硬件矩阵、新手教程、截图
requirements/    按实验拆分的锁定依赖，另加 v02-all.txt 全量
```

新增依赖必须**单独一个 `requirements/expNN.txt`**，并在 `v02-all.txt` 里加 `-r` 引用。
不要把新包塞进 `base.txt`——那会让最小安装变重。

---

## 三、新增一个实验：三步

### 第 1 步：写脚本

放到 `modules/<能力>/<名字>.py`。脚本必须满足：

- 用 `argparse` 声明参数，参数名与注册表 `params` 里的 `name` 完全一致；
- 结果写 `expNN_outputs/results.json`（或注册表里声明的路径），**保留原始测量值**；
- 记录：设备型号、显存总量、软件版本、输入与精度、预热次数、重复次数、计时范围；
- GPU 计时必须 `torch.cuda.synchronize()`；模型加载 / 数据搬运 / 计算 / 文件 I/O 分开记；
- 测不到的指标写 `"N/A"` 并给出原因，**不要填估算值**；
- 显存不足要有明确处理（降 tile / 降分辨率 / 明确报 OOM），不要把 OOM 当通过；
- 输入只读，输出写独立目录，**不覆盖源文件**。

共享能力请直接用 `lablib`，不要复制一遍：

```python
from lablib import hwinfo, timing

dev = hwinfo.device_info()          # 设备信息，含 tensor_core_arch
stat = timing.summarize(samples)    # mean/median/p05/p95/std/cv_pct
timing.sync("cuda")                 # 非 CUDA 设备会自动跳过
```

### 第 2 步：在注册表登记

打开 `lablib/registry.py`，在 `EXPERIMENTS` 里加一条。字段缺一不可：

```python
{
    "id": "my_exp",                      # 唯一，工作台路由用它
    "title": "中文标题",
    "category": "理解算力",                # 需与已有分类一致，否则界面多一个分组
    "script": "modules/xxx/my_exp.py",
    "status": "verified",                # verified / blocked / unverified，见下
    "result_file": "exp20_outputs/results.json",
    "input_dir": "exp20_inputs",         # 仅当实验接受素材上传时才有这一项
    "seconds_hint": "约 20 秒",
    "principle": "给零基础的人讲这个实验在算什么，2–4 句，不要写成参数说明。",
    "deps": "torch、Pillow",
    "license": "本项目 MIT；<第三方> <许可证>",
    "params": [
        {"name": "epochs", "label": "训练轮数", "type": "int", "default": 2, "min": 1, "max": 20},
    ],
    "limits": "这个实验做不到什么——必须写，不能留空。",
}
```

`status` 三态的含义是硬性的：

| 值 | 含义 | 界面表现 |
|---|---|---|
| `verified` | 本机真实跑过，`result_file` 存在 | 可运行，绿标"已实测" |
| `blocked` | 环境/资源不满足，已写原因 | 按钮变灰，红标"受阻" |
| `unverified` | 代码就绪但未跑出结果 | 可运行，黄标"未验证" |

**登记了 `verified` 却没有结果文件，自检会失败。** 这是故意的。

参数类型只支持 `int` / `choice` / `str`，值会经过白名单校验（范围、枚举、长度、危险字符）。
不要试图在参数里传命令。

### 第 3 步：补文档与自检

- 在 `docs/V02_REVIEW.md` 或新报告里写清"怎么验证的、失败条件是什么"；
- 有第三方依赖就更新 `THIRD_PARTY_LICENSES.md`；
- 在 `tests/test_repo.py` 加至少一条断言该结果可解析、且关键结论有数据支撑；
- 跑：

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

工作台不需要改代码——注册表一加，实验自动出现在界面里。

---

## 四、提交规范

- Conventional commits：`feat:` / `fix:` / `docs:` / `test:` / `refactor:` / `chore:`。
- 一个提交只做一件事。
- 不要提交 `.venv/`、`.venv-clean/`、`weights/`、`tools/`、`data/`、生成的多媒体目录。
- 改了结论必须同时改数据文件与文档；**禁止只改文字不改实验**。

---

## 五、报告问题请附带

操作系统版本、Python / PyTorch / CUDA 版本、GPU 型号与驱动、你运行的完整命令、完整错误输出。
不要粘贴私人数据、绝对路径里的用户名、或任何 token。

---

## 六、当前明确不接受的贡献

- 只含计划、没有可运行代码的 PR；
- 把 `blocked` 改成 `verified` 但没有真实运行的 PR；
- 引入需要联网服务的默认路径（本项目定位是离线本地）；
- 引入 `0.0.0.0` 绑定或任何公网分享能力；
- 为提高"跑分"而修改计时方法学（去掉 sync、去掉 warmup）。
