# TEAM：跨模态具身智能体（媒体与认知 2026 课程大作业 Project 1）

用一句自然语言指令，让 myCobot 280 M5 机械臂通过俯视摄像头找到对应的方块，用吸泵把它放到指定位置。

## 现在到哪一步

| 模块 | 状态 |
|---|---|
| 机械臂控制、吸泵、相机标定工具 | ✅ 可用 |
| 端到端：一句话 → 认方块 → 抓取 → 投桶（`main.py`） | 🟡 已跑通：2026-12-13 两轮共 8 条指令、8 次投放全部投对，四个桶都投过，平均约 42 秒一块；摆法还少，成功率要继续积累 |
| 按方块本体颜色选（“红色方块”） | ⬜ 已有代码，但方块侧面露得少时认不准 |
| 大模型看图、本地执行的流程 | 🟡 `main.py --vlm` 已上实机：2026-12-20 明确的指令 5 块全部投对；相似物体（柴犬、胶片相机）还会认错；用千问 `qwen3.7-plus`，规范见 skill `vlm-sort`，方案见 [doc/model_flow_plan.md](doc/model_flow_plan.md) |
| 放到台面中间 | ⬜ 已有代码并通过模拟，没上实机 |
| Stage 1 离线评测（框的准确率） | ⬜ 未开始，等助教的样例 |

最新实验情况、遗留问题和下次上机顺序见 [doc/bench_progress_20261213.md](doc/bench_progress_20261213.md)，整体计划见 [doc/project_plan.md](doc/project_plan.md)。

## 安装

需要 Windows、Python 3.12。在仓库根目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-cpu.txt
```

也可以用已有的 conda 环境（如 `media-cog`），把同样的依赖装进去。下文的 `python` 都指这个环境里的 Python。装包遇到问题见 [doc/environment_setup.md](doc/environment_setup.md) 第 6 节。

然后把 `config/local.example.toml` 复制成 `config/local.toml`，填本机设置：

- **串口**：只接一台机械臂时可以不填，会自动识别。
- **摄像头**可按 `usb_vid` 和 `usb_pid` 选择。两台摄像头型号相同时，用 `usb_path` 指定俯视镜头，避免插拔后选错。

识别用的 CLIP 权重约 600 MB。下载和运行时用同一个 `HF_HOME`。如果权重已经缓存在项目的 `models/hf/hub`，可在仓库根目录执行 `$env:HF_HOME = (Resolve-Path 'models/hf').Path`，然后从同一个 PowerShell 窗口启动程序。

`console.cmd` 按 `PY`、项目 `.venv`、当前环境的 `python` 顺序选择解释器，沿用当前环境的缓存设置。

```powershell
hf download laion/CLIP-ViT-B-16-laion2B-s34B-b88K open_clip_model.safetensors --revision 7288da5a0d6f0b51c4a2b27c624837a9236d0112
```

## 选择工作台

换机械臂、移动底座或更换俯视镜头后，按[标定和示教步骤](doc/teaching_calibration.md)重新采样和拟合。先在 `config/local.toml` 的 `[bench]` 段填入本次标定文件，路径相对仓库根目录。正式分拣还需补齐第 2.5 节列出的工作台参数。

```toml
[bench]
calibration = "config/benches/bench-a.json"
```

也可用 `--calibration 文件路径` 临时指定，以本次命令为准。未指定工作台或文件无效时，主程序会在打开相机和串口前退出。程序无法自动判断机械臂是否已更换，换机后要更新上面的路径。

清空方块区，拍一张空台面照片。默认与标定文件同目录，例如 `bench-a.empty.jpg`。标定文件中的 `background` 可指定其他路径，命令行 `--empty` 优先级最高。拍摄和读取使用同一规则。

```powershell
python main.py --save-empty
```

## 运行

放回方块后，先用 `python main.py --look` 核对启动时显示的标定文件、空台面照片和识别结果。确认现场可以运动后再执行分拣。

```powershell
python main.py "把闹钟放进绿桶" "put the rose into bin C"
```

不带指令时会逐条询问；加 `--look` 只看不动，`--image 照片.jpg --look` 用照片离线试。能听懂的说法见 `team/language.py` 开头和 `tests/test_language.py`。Bin A、C、D 指白色方格上的印字，颜色指桶本身。

运行时会动机械臂、开泵，人要在旁边，能随时断电。每次的照片、识别结果和动作日志在 `runs/<日期>/task_<时间>/`，所有实机结果汇总在 `runs/trials.jsonl`。

## 检查一切正常

**不接硬件：**

```powershell
python -m unittest discover -s tests
python scripts/sort_blocks.py
```

**接上机械臂和摄像头**（外接电源已开，屏幕进入 **Transponder → USB UART** 并显示 `Atom: ok`），下面两条不动关节、不开泵：

```powershell
python scripts/check_env.py
python scripts/check_stationary.py
```

注意：`scripts/test_*.py` 是**硬件**测试，其中 `test_micro_motion.py` 会动机械臂，`test_pump.py` 会开泵。离线测试只在 `tests/` 里。

## 常用命令

| 想做什么 | 命令 |
|---|---|
| 看状态 / 拍一张图 | `python scripts/arm_cli.py status` / `snap --name test` |
| 去中转点 / 回零位 | `python scripts/arm_cli.py hub` / `home` |
| 开关吸泵 | `python scripts/arm_cli.py pump on` / `pump off` |
| 换臂或移动相机后重新标定 | 按[标定步骤](doc/teaching_calibration.md)采样，指定本次采样文件、工具尺寸和输出路径 |
| 人递方块，测试放置路线 | `python scripts/place_test.py bin_D` |

每个脚本都支持 `--help`，开头的说明里写了安全要求。

## 仓库结构

```
├── main.py                    # 入口：指令 → 识别 → 抓取 → 投放
├── config/
│   ├── local.example.toml     # 本机设置模板：复制成 local.toml 再改（local.toml 不提交）
│   ├── benches/               # 本机工作台的标定文件和空台面照片，不提交
│   └── calibration.json       # 历史标定样例，仅供显式指定的离线回放
├── team/                      # 共享代码（Python 包）
│   ├── config.py              # 本机设置、自动识别串口、按 USB 标识选摄像头
│   ├── robot.py               # 连接、移动（move_joints_safe：先检查路径再动，边动边看）、吸泵、LED、带接触检测的下降
│   ├── camera.py              # 常开摄像头（黑屏会自动重开）、定位码、中文路径安全地存图
│   ├── calibration.py         # LED 检测、相机模型、像素 ↔ 机械臂坐标
│   ├── kinematics.py          # 正运动学、关节路径检查
│   ├── teach.py               # 读写示教记录和放置路线
│   ├── language.py            # 中英文指令 → 目标、颜色、方位、目的地（规则 + 词表）
│   ├── recognize.py           # CLIP 认图案、方块颜色、选出指令所指的方块
│   ├── blocks.py              # 找方块：用立方体轮廓拟合顶面中心，能分开紧挨着的方块
│   ├── bins.py                # 从照片找桶，生成并检查投桶路线
│   ├── picker.py              # 抓取、投桶、放到台面；容忍值集中在文件开头
│   └── board_motion.py, rose.py  # 12 月 12 日实验专用：限定范围的运动、玫瑰检测
├── .claude/skills/local-sort/ # 本地分拣流程的规范：离线验证、上机、记录成绩（Claude Code 会自动读）
├── .claude/skills/vlm-sort/   # 大模型看图的分拣流程：开局建档案、每条指令选编号、本地对号执行
├── scripts/
│   ├── arm_cli.py             # 单步控制：看 / 动 / 吸泵 / LED / 示教 / 按像素悬停
│   ├── check_env.py, check_stationary.py, test_*.py, reset_arm.py   # 硬件检查和回零
│   ├── led_calibrate.py, fit_calibration.py                         # 标定：采集 → 拟合
│   ├── record_traj.py, make_route.py, tilt_route.py, shift_route.py, place_test.py   # 放置路线：录 → 生成 → 微调 → 回放
│   └── sort_blocks.py, rose_transfer.py   # 12 月 12 日的固定场景实验，命令行只做离线预览
├── tests/                     # 离线测试，不连硬件
├── data/
│   ├── teach/                 # 示教记录、手送轨迹、放置路线（提交）
│   ├── calib/                 # 已有离线测试样本，新增 LED 采样保留在本机
│   └── captures/              # 【不提交】本机参考图
├── runs/                      # 【不提交】每次运行的图片和日志
└── doc/                       # 文档，见下
```

## 文档

| 文档 | 内容 |
|---|---|
| [project_requirements.md](doc/project_requirements.md) | 课程要求和评分标准 |
| [project_plan.md](doc/project_plan.md) | 系统框架、里程碑、分工 |
| [bench_progress_20261213.md](doc/bench_progress_20261213.md) | 最新实验进度、遗留问题、下次上机顺序 |
| [model_flow_plan.md](doc/model_flow_plan.md) | 大模型参与的流程：方案、待办、模型服务对比 |
| [environment_setup.md](doc/environment_setup.md) | 硬件、串口、固件、Python 环境、摄像头 |
| [teaching_calibration.md](doc/teaching_calibration.md) | 标定和示教的步骤 |
| [calibration_20261212.md](doc/calibration_20261212.md) | 48 点标定和吸取高度的实测数据 |
| [lessons_learned.md](doc/lessons_learned.md) | 踩过的坑 |

## 约定

**提交：**
- 在分支上改，提 PR 合并到 `main`。合并前跑一遍离线测试。
- 本机设置、模型缓存、照片、日志和新采集的标定数据保留在本机。仓库中的历史样本供离线测试使用。
- 实机跑过的代码要连启动入口一起提交，否则别人没法复现。

**机械臂安全：**
- 放松舵机前必须有人扶住机械臂。
- 没有示教过高度的地方，不允许往下探。
- 末端在低处时，先抬高再回零。
- 更换机械臂、底座或相机后重新标定，切换到新文件并核对工作台设置。详见[标定方案](doc/teaching_calibration.md)第 2.4 节。
