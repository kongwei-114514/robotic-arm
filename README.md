# TEAM：跨模态具身智能体（媒体与认知 2026 课程大作业 Project 1）

用一句自然语言指令，让 myCobot 280 M5 机械臂通过俯视摄像头找到对应的方块，用吸泵把它放到指定位置。

- 课程要求：[doc/project_requirements.md](doc/project_requirements.md)
- 阶段计划与系统框架：[doc/project_plan.md](doc/project_plan.md)
- 2026-12-12 完成 [48 点标定和红块吸取实测](doc/calibration_20261212.md)，验证了汉堡块原位提放。猫块成功提起过，尚未完成猫块进蓝桶、闹钟进红桶的连续分拣。
- 2026-12-13 整理了[实验进度、吸泵排查和接手步骤](doc/bench_progress_20261213.md)。下次实机测试前先确认泵能抽气，重新读取起始姿态和桶位。

## 不接硬件复核进度

在仓库根目录用下文的 Python 环境执行。第一条运行离线测试，第二条用记录的两个目标中心检查接近、提起、投放和返回路线。两条命令都不会打开串口、相机或吸泵。

```powershell
python -m unittest discover -s tests
python scripts/sort_blocks.py
```

## 仓库结构

```
├── README.md
├── config/
│   ├── local.example.toml     # 本机设置模板：复制成 local.toml 再改（local.toml 不提交）
│   ├── calibration.json       # 相机标定结果（和工作台有关，提交）
│   └── local.toml             # 【不提交】本机的串口号、摄像头编号
├── team/                      # 共享代码（Python 包）
│   ├── config.py              # 读取本机设置；自动识别机械臂串口
│   ├── robot.py               # 连接、移动（等停稳 / 闭环修正下沉）、吸泵、LED、带接触检测的下降、示教记录
│   ├── camera.py              # 常开摄像头、经过校验的工作台画面、ArUco 定位码、中文路径安全地存图
│   ├── calibration.py         # LED 检测、投影矩阵拟合、像素 ↔ 机械臂坐标
│   ├── kinematics.py          # 法兰正运动学和灯阵倾斜校正
│   ├── board_motion.py       # 实验台运动范围、回读检查与日志
│   └── rose.py               # 玫瑰图案检测和顶面坐标换算
├── scripts/                   # 可直接运行的工具
│   ├── arm_cli.py             # 单步控制：看 / 动 / 吸泵 / LED / 示教（release、record、lock）/ 按像素悬停
│   ├── led_calibrate.py       # LED 自动标定：机械臂走网格，记录坐标和 LED 像素
│   ├── fit_calibration.py     # 拟合相机模型，写 config/calibration.json
│   ├── record_traj.py         # 人手带着机械臂走，按 10 次/秒记录关节角和坐标
│   ├── make_route.py          # 从轨迹或示教记录生成放置路线 → data/teach/routes.json
│   ├── tilt_route.py          # 改路线的倾角（J4）
│   ├── shift_route.py         # 把路线点沿径向收回/伸出，倾角和高度不变
│   ├── place_test.py          # 放置测试：learn 学下沉补偿 / smooth 平滑回放
│   ├── check_env.py           # 检查库、摄像头和定位码
│   ├── check_stationary.py    # 机械臂原位自检，读取姿态和工作台画面，可选闪灯
│   ├── rose_transfer.py       # 玫瑰块图像分析和实验路线
│   ├── sort_blocks.py         # 猫块、闹钟块的离线路线预览和分拣实验组件
│   ├── test_connection.py     # 只读连接测试
│   ├── test_micro_motion.py   # 每个关节微动 5°
│   ├── test_pump.py           # 吸泵开关测试
│   └── reset_arm.py           # 回零位
├── doc/
│   ├── environment_setup.md   # 硬件、串口、固件、Python 环境、摄像头（实测记录）
│   ├── project_requirements.md
│   ├── project_plan.md
│   ├── teaching_calibration.md  # 手动示教 + 视觉锚点的标定方案
│   ├── lessons_learned.md     # 踩过的坑与经验
│   ├── images/
│   └── references/            # 课程 PDF
├── data/
│   ├── teach/                 # 示教记录 records.jsonl、手送轨迹 traj_*.jsonl、放置路线 routes.json（提交，组员共用）
│   ├── calib/                 # LED 标定原始数据 led_*.jsonl（提交）
│   └── captures/              # 【不提交】摄像头采集的图片、参考图
└── runs/                      # 【不提交】每次运行的图片和日志
```

## 第一次使用（新电脑）

### Windows 本地环境

在仓库根目录用 Python 3.12 创建独立环境。已有 `.venv` 的电脑可以直接用下一段的自检命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-cpu.txt
```

首次使用请从 `config/local.example.toml` 复制出 `config/local.toml`。只接了一块 BASIC 时，可以让程序自动识别串口。原位自检需要在 `[camera]` 下配置镜头。在本次实验台，启用 `usb_vid = 0x32E4` 和 `usb_pid = 0x9422` 选择居中的俯视镜头。其他工作台先用 `scripts/check_env.py` 找到镜头，再填入 `index` 或对应的 USB 标识。USB 标识优先于 `index`。

在底座选择 **Transponder → USB UART**，确认屏幕显示 `Atom: ok`。确保至少一个工作台定位码可见。

```powershell
.\.venv\Scripts\python.exe scripts\check_stationary.py
```

这条命令只读取设备，显示关节角、末端坐标和定位码，把现场图保存到 `data/captures/overhead_check.jpg`。
加 `--blink` 可短暂熄灭末端灯再点亮绿色，检查 5×5 灯阵并保存 `data/captures/led_stationary.jpg`。两种方式都不移动关节，不启停吸泵。

**原位检查不生成标定结果。** `led_calibrate.py --test` 会实际移动机械臂并回零，运行前先确认起始姿态、吸管和运动空间。后续步骤见[标定方案](doc/teaching_calibration.md)。

**当前工作台的网格与默认网格不同。** 旧的默认测试点落在 Bin A 一侧，默认路线不适用于当前布置。本次按两个定位码和灯阵可见范围重新选择了 16 个平面位置，每处测 3 个高度。[标定原始数据](data/calib/led_20261212_205629.jsonl)中的 `cmd` 表示采样目标，拟合使用停稳后的 `coords`。不能将采样点列表直接当作机器人运动路线。

### 原有 Conda 环境

1. 安装 Python 环境：conda 环境 `media-cog`，Python 3.12，需要 `pymycobot`、`opencv-python`、`torch`（CPU 版）、`transformers`、`open_clip_torch`。装包时遇到问题见 [doc/environment_setup.md](doc/environment_setup.md) 第 6 节。
2. 把 `config/local.example.toml` 复制成 `config/local.toml`，填好自己电脑的串口号和摄像头编号；不填的话，串口会自动识别。
3. 机械臂接上外接电源，在屏幕菜单里进入 **Transponder → USB UART**，测试页显示 `Atom: ok`。
4. 在仓库根目录运行：

```powershell
D:\miniconda3\envs\media-cog\python.exe scripts/check_env.py
D:\miniconda3\envs\media-cog\python.exe scripts/test_connection.py
```

## 常用命令

```powershell
D:\miniconda3\envs\media-cog\python.exe scripts/arm_cli.py status
D:\miniconda3\envs\media-cog\python.exe scripts/arm_cli.py snap --name test
D:\miniconda3\envs\media-cog\python.exe scripts/arm_cli.py home
D:\miniconda3\envs\media-cog\python.exe scripts/arm_cli.py --help
```

## 约定

- **本机设置不进仓库。** 串口号、摄像头编号写在 `config/local.toml` 里，代码通过 `team.config` 读取，不要写死在脚本里。
- **和工作台有关的数据要提交。** 示教记录（`data/teach/`）和以后的标定结果（`config/calibration.json`）对所有组员都有用。
- **机械臂安全：**
  - 放松舵机前必须有人扶住机械臂；
  - 没有示教过高度的地方，不允许往下探；
  - 末端在低处时，先抬高再回零。
