# TEAM：跨模态具身智能体（媒体与认知 2026 课程大作业 Project 1）

用一句自然语言指令，让 myCobot 280 M5 机械臂通过俯视摄像头找到对应的方块，用吸泵把它放到指定位置。

- 课程要求：[doc/project_requirements.md](doc/project_requirements.md)
- 阶段计划与系统框架：[doc/project_plan.md](doc/project_plan.md)
- 当前进度：硬件已经打通（M0）。第一次自主抓取没有成功，正在按"LED 自动标定 + 人工示教高度"的方案做标定，见 [doc/teaching_calibration.md](doc/teaching_calibration.md)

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
│   └── kinematics.py          # 正运动学（M5 尺寸，和读数吻合）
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
