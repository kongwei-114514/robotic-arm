# 机械臂实验环境总结

> 课程：媒体与认知 大作业（Project 1，机械臂部分）
> 最后更新：2026-12-02
> 本文记录这台电脑 + 这台机械臂的实际配置、调试过程和已知问题。标注"未实测"的内容来自文档或常见用法，还没在这台设备上验证。
> 课程作业要求见 [project_requirements.md](project_requirements.md)，阶段计划见 [project_plan.md](project_plan.md)。

---

## 1. 一页速查

| 项目 | 值 |
|---|---|
| 机械臂型号 | myCobot 280 M5（底座 M5Stack **Basic** + 末端 M5 **Atom**） |
| 控制串口 | **COM13**（CH9102），波特率 **115200** |
| 机械臂工作模式 | 屏幕菜单 **Transponder → USB UART**，测试页显示 `Atom: ok` |
| Basic 固件 | **v2.4**（`MyCobot280_basic_v2.4_20230827.bin`，2026-12-02 重新烧录） |
| Atom 固件 | **7.3**（原厂，未改动） |
| Python 环境 | conda 环境 **media-cog**：`D:\miniconda3\envs\media-cog\python.exe` |
| 控制库 | `pymycobot 4.0.7`，类名 `MyCobot280` |
| 俯视摄像头 | 两个 "H264 USB Camera"（双目，都俯拍工作台），OpenCV 编号 **2**（VID_32E4，画面居中）和 **1**；最高 1920×1080@30 MJPEG；定位码 DICT_6X6_50 |
| 测试脚本（在 `scripts/` 下） | `test_connection.py`（只读）、`test_micro_motion.py`（每个关节微动 5°）、`test_pump.py`（吸泵开关）、`reset_arm.py`（回零位，实测约 6 秒）、`arm_cli.py`（单步控制与示教） |

### 本机设置不进仓库

每台电脑的串口号、摄像头编号都不一样，所以这些值放在 **`config/local.toml`** 里，这个文件已经写进 `.gitignore`，不会提交。

- 新电脑第一次使用时，把 `config/local.example.toml` 复制成 `config/local.toml`，按自己电脑的情况填写。
- 不填也可以：脚本会**自动识别**机械臂的串口（CH9102 / CP2104 芯片）。
- 优先级：命令行的 `--port` > `config/local.toml` > 自动识别。实现见 `team/config.py`。
- 本文档里写的 COM13、摄像头编号 2、`D:\miniconda3` 路径、代理端口等，都是**本文作者那台电脑**的情况，仅供参考。

`.gitignore` 还忽略了：摄像头采集的图片（`data/captures/`）、运行输出（`runs/`、`logs/`、`*.log`）、模型权重（`models/`、`*.pt`、`*.safetensors` 等）、Python 缓存、编辑器和 Claude Code 的个人设置、`.env`。

最常用的两条命令（在项目根目录下运行）：

```powershell
D:\miniconda3\envs\media-cog\python.exe scripts/test_connection.py
D:\miniconda3\envs\media-cog\python.exe scripts/test_micro_motion.py --delta 5 --speed 20
```

（串口取自 `config/local.toml`，没有这个文件时自动识别；也可以在命令后面加 `--port COMx` 手动指定。`test_connection.py` 直接把串口写在后面，比如 `scripts/test_connection.py COM5`。）

---

## 2. 任务背景（摘自 `doc/references/Project_team.pdf`）

- 用文字提示（如 "a photo of a dog"）从工作台上若干方块中识别出唯一目标，用吸泵吸起，放进对应的垃圾桶。识别部分用开放词汇方法（CLIP 等），测试时会出现没见过的类别。
- 方块是固定尺寸的立方体，按一定朝向摆放。
- **目标要放在 Camera Zone 远离机械臂的区域（指导书里的黄色区域）；靠近机械臂的那一条（红色区域）不要放目标**，机械臂在近处难以解算姿态。
- 评分：识别准确率 5%、动作准确率与效率 9%、系统设计 5%、代码可读性 2%、鲁棒性 4%，共 25%。

---

## 3. 机械臂硬件

### 3.1 组成

| 部件 | 位置 | 说明 |
|---|---|---|
| M5Stack Basic | 底座，带屏幕和 3 个按键 | 芯片 ESP32-D0WDQ6-V3，16MB Flash，MAC `b0:b2:1c:c3:e7:94`。负责菜单和 USB 转发 |
| M5 Atom | 机械臂末端 | 直接控制 6 个舵机。**实测（2026-12-02）：Atom 和 J5、J6 靠 Atom 自己的 Type-C 口供电**：拔掉这根线，Atom 立刻断开、J5/J6 变软。这根线只需要供电（接电脑、充电头都行），不需要和电脑传数据 |
| 外接电源 | 底座圆口 | **8–12V 5A**。只插 USB 时屏幕也会亮，但 Atom 和舵机不上电 |
| 吸泵 | 灰色盒子，用杜邦线接到 Basic 侧面引脚 | 由 Basic 的 GPIO 控制，见 3.4 |

### 3.2 主要参数

- 6 自由度，工作半径 280 mm，有效负载 250 g，重复定位精度 ±0.5 mm，重量 850 g。
- 坐标：`get_coords()` / `send_coords()` 返回或接收 `[x, y, z, rx, ry, rz]`，单位 mm 和度。原点在底座，z 轴朝上（见指导书第 11、17 页的坐标系图）。

### 3.3 关节限位（从固件读出）

| 关节 | 最小 | 最大 |
|---|---|---|
| J1 | -168 | 168 |
| J2 | -140 | 140 |
| J3 | -150 | 150 |
| J4 | -150 | 150 |
| J5 | -155 | 160 |
| J6 | -180 | 180 |

调试时的静止姿态（参考）：角度约 `[39.9, -6.1, 16.2, 136.1, -150.4, 21.2]`，末端坐标约 `[42.7, -75.0, 259.6, 121.1, -0.8, 94.4]`。

### 3.4 吸泵（已实测可用）

低电平 = 打开。2026-12-02 用 `test_pump.py` 跑了两轮"开 3 秒 → 关 + 泄压 1 秒"，**现场确认吸泵按命令启停**。

- **没有压力或真空传感器**：泵和阀只有输出信号，没有信号回传，所以无法直接知道有没有吸住。替代办法见 [teaching_calibration.md](teaching_calibration.md) 第 5 节。
- 吸附头在 2026-12-02 被戳歪了，使用前要检查。

```powershell
D:\miniconda3\envs\media-cog\python.exe scripts/test_pump.py --on 3 --cycles 2
```

引脚定义：

```python
mc.set_basic_output(5, 0)   # 吸泵开
mc.set_basic_output(5, 1)   # 吸泵关
mc.set_basic_output(2, 0)   # 泄压阀开（放下物体时）
mc.set_basic_output(2, 1)   # 泄压阀关
```

Basic 没有运行固件时（比如烧录失败黑屏），控制引脚没被拉到"关"，**吸泵会一直空转**。遇到这种情况先拔掉吸泵的线。

---

## 4. 串口与驱动

| 端口 | 设备 | 用途 |
|---|---|---|
| **COM13** | USB-Enhanced-SERIAL **CH9102**（VID_1A86 PID_55D4） | **Basic，日常控制和烧录 Basic 都用这个** |
| COM14 | USB Serial Port（FTDI VID_0403 PID_6001） | 末端 Atom 的 Type-C 口（2026-12-02 拔线确认）。只在烧 Atom 固件时需要数据连接；平时这根线只给 Atom 供电，COM14 不出现也没关系 |
| COM11 / COM12 | 蓝牙虚拟串口 | 与机械臂无关 |

- CH9102 驱动：WCH CH343SER **v1.4（2021-04）**，版本较旧，高速烧录不稳定（见第 5 节）。如果以后还要用 MyStudio 烧录，建议去 wch.cn 下载最新的 CH343SER 驱动。
- **打开串口会不会重启 Basic：**
  - `pymycobot` 打开串口前会设 `rts = False`，**不会**重启 Basic，可以放心用。
  - 用 PowerShell / .NET 的 `System.IO.Ports.SerialPort` 打开 COM13，曾经把 Basic 重启回主菜单。重启后要重新进入 Transponder → USB UART。
  - 用自己写的 pyserial 代码时，也要在 `open()` 之前设置 `rts = False`。

### 4.1 每次上电后的连接步骤

1. 插上底座外接电源，机械臂自动开机，显示 miniRoboFlow 主菜单。
2. 用按键（DOWN / UP / OK）选择 **Transponder → USB UART**。
3. 测试页显示 `Atom: ok` 即可。如果显示 `no`，先检查外接电源，再检查 **Atom 的 Type-C 线有没有接上 USB 电源**（Atom 和 J5、J6 靠它供电）。
4. 用 Type-C → USB-A 线连接电脑，运行 `scripts/test_connection.py` 确认能读到数据。

---

## 5. 固件与烧录

### 5.1 结论先说

**机械臂出厂已经烧好固件，平时不需要烧录。** 能看到 miniRoboFlow 菜单，说明 Basic 固件正常；测试页显示 `Atom: ok`，说明 Atom 固件也正常。只有黑屏、菜单进不去、或 Atom 一直连不上并且排除了电源问题时，才需要考虑烧录。

### 5.2 本次调试经过（2026-12-02）

1. 一开始测试页显示 `Atom: no`。原因最可能是没插外接电源，插上后变成了 `ok`。
2. 之后按指导书用 MyStudio 烧录 Basic。MyStudio 用 **921600** 波特率，烧录工具没读到 Flash 芯片 ID（`FlashID=0x0`），写完第一个 8KB 文件后报 `Timed out waiting for packet header`，烧录中断。**Basic 黑屏**，吸泵开始空转。
3. 在 115200 下读 Flash ID 正常（厂商 `0x46`，型号 `0x4018`，16MB），说明硬件没坏，问题出在高速通信。
4. 用 MyStudio 自带的 esptool，以 **115200** 重新烧录 Basic v2.4。4 个文件全部 `Hash of data verified`，Basic 恢复正常，`Atom: ok`。

### 5.3 MyStudio 相关路径

| 内容 | 路径 |
|---|---|
| MyStudio 安装目录 | `D:\Program Files (x86)\myStudio` |
| esptool | `...\resources\static\esptool.exe`（v3.1-dev） |
| Basic / Atom 固件 | `...\resources\static\res\mycobot\`（`MyCobot280_basic_v2.x_*.bin`、`MyCobot280_atom_v*.bin`、`AtomMain-3.1.ino.bin` 等） |
| 引导程序和分区表 | `...\resources\static\ino\` |

### 5.4 手动烧录 Basic（115200，已验证可用）

这条命令和 MyStudio 内部用的完全一样（从它的 `app.asar` 中找到），只是把波特率从 921600 改成了 115200。整个过程约 100 秒。烧录前先关掉 MyStudio 的烧录窗口，否则 COM13 被占用。

```powershell
$s = "D:\Program Files (x86)\myStudio\resources\static"
& "$s\esptool.exe" --chip esp32 --port COM13 --baud 115200 --before default_reset --after hard_reset write_flash -z --flash_mode dio --flash_freq 80m --flash_size detect 0xe000 "$s\ino\boot_app0.bin" 0x1000 "$s\ino\bootloader_qio_80m.bin" 0x10000 "$s\res\mycobot\MyCobot280_basic_v2.4_20230827.bin" 0x8000 "$s\ino\default.bin"
```

**注意分区表：** Basic 固件约 1.7MB，必须配 `ino\default.bin`，它的程序区是 1.9MB。不能用 `ino\partitions.bin`，它的程序区只有 1.3MB，装不下。

只检查芯片、不写入：

```powershell
& "D:\Program Files (x86)\myStudio\resources\static\esptool.exe" --chip esp32 --port COM13 --baud 115200 flash_id
```

### 5.5 Atom 烧录（本次未做）

MyStudio 对 myCobot280 Atom v6.5 及以上的固件，用 115200 波特率，分区文件用 `ino\new_bin\` 下的那一套，固件写在 0x10000。Atom 现在是 7.3，工作正常，**不要动**。

---

## 6. Python 环境

| 项目 | 值 |
|---|---|
| 环境 | `D:\miniconda3\envs\media-cog`（Python 3.12.14） |
| pymycobot | 4.0.7（类名 `MyCobot280`，构造函数 `MyCobot280(port, baudrate="115200", timeout=0.1)`） |
| pyserial | 3.5 |
| numpy | 2.5.3 |
| pillow | 12.3.0 |
| opencv-python | 5.1.0（自带 `cv2.aruco`） |
| torch / torchvision | 2.15.0+cpu / 0.29.2+cpu（CPU 版，8 线程，没有 CUDA） |
| transformers | 5.25.0 |
| open_clip_torch | 4.2.2 |

以上库都在 2026-12-02 装好；还**没有下载任何模型权重**。环境检查运行 `scripts/check_env.py`。

- 系统里直接敲 `python` 会跳到 Microsoft Store，**一定要用 media-cog 环境的完整路径**，或者先 `conda activate media-cog`。
- **pip 装包的坑：**
  - 电脑开着代理：环境变量 `HTTP(S)_PROXY=127.0.0.1:17897`，系统代理是 `127.0.0.1:7897`。
  - pip 全局配置的清华镜像（`pypi.tuna.tsinghua.edu.cn`）经过代理后返回 **403 Forbidden**，pip 显示成 "from versions: none"。
  - 官方源可以用，但下载大文件时连接偶尔会被断开（SSL EOF），要加大超时时间和重试次数：

```powershell
D:\miniconda3\envs\media-cog\python.exe -m pip install -i https://pypi.org/simple --timeout 120 --retries 15 <包名>
```

  如果还是失败，可以把代理切到"规则模式"或暂时关掉，或者换阿里云镜像（`https://mirrors.aliyun.com/pypi/simple/`，经代理访问能连上）。

### 6.1 最小控制示例

```python
from pymycobot import MyCobot280
import time

mc = MyCobot280("COM13", 115200)
time.sleep(0.5)
print(mc.is_controller_connected())   # 1 = Atom 已连接
print(mc.get_angles())                 # 6 个关节角（度）
print(mc.get_coords())                 # [x, y, z, rx, ry, rz]
mc.send_angle(1, 40, 20)               # 关节号, 角度, 速度(1-100)
mc.send_angles([0, 0, 0, 0, 0, 0], 20)
mc.send_coords([x, y, z, rx, ry, rz], 20, 0)   # mode: 0 = 角度插值, 1 = 直线
mc.stop()                              # 急停
```

---

## 7. 摄像头

电脑上有两个都叫 **"H264 USB Camera"** 的摄像头，支持的格式一样：MJPEG，1920×1080 / 1280×720 / 640×480 / 640×360 / 320×240 / 320×180，5–30 fps。

**两个 H264 摄像头都从上方俯拍工作台，左右略微错开**，应该就是课件里说的"已连接好的双目摄像头"。

| OpenCV 编号（`CAP_DSHOW`） | 设备 | ffmpeg dshow 设备号 | 画面 |
|---|---|---|---|
| 0 | 笔记本前置摄像头 | — | 拍的是人，与项目无关 |
| **1** | H264 USB Camera，VID_05A3（按画面对比推断） | 0 | 俯视工作台，视野偏左、更广，桶形畸变更明显 |
| **2** | H264 USB Camera，**VID_32E4** | 1 | 俯视工作台，Camera Zone 基本在画面中央（见下图） |
| 3 | OBS Virtual Camera | — | 占位图，与项目无关 |

- **编号会变，所以按 USB 标识选镜头**：2026-12-13 重新插拔后，居中的俯视镜头从 2 号变成了 0 号，1 号变成了笔记本自带摄像头。在 `config/local.toml` 里写 `usb_vid = 0x32E4`、`usb_pid = 0x9422`（需要 `cv2-enumerate-cameras`），不要写 `index`。插拔设备或重启后，OpenCV 的编号顺序不保证不变。程序里不要写死编号，最好启动时检查画面里能不能找到 ArUco 定位码来自动识别。`scripts/check_env.py` 就是这样做的，而且只保存能看到定位码的画面。**实测中途也会变**：同一个编号有时会拿到 OBS 虚拟摄像头或黑屏，所以 `team/camera.py` 的 `grab_board` 会校验**每一帧**（见 [lessons_learned.md](lessons_learned.md)）。
- **中文路径**：仓库在 `D:\course\媒体与认知\...` 下，`cv2.imwrite`、`cv2.imread` 遇到非 ASCII 路径会**悄悄失败**，必须用 `team/camera.py` 里的 `write_jpg` 和 `imread_unicode`。
- **ArUco 定位码**：码表是 **DICT_6X6_50**（6X6_1000 也能识别出来）。左上角的定位码 **ID = 2**，在编号 2 的画面里中心约在像素 (802, 471)；右下角的定位码 **ID = 1**，中心约在 (1207, 916)（2026-12-02 晚理线后测得）。

**俯视摄像头画面**（1920×1080，2026-12-02）：

![俯视摄像头](images/overhead_cam_1080p.jpg)

- 画面里是 Camera Zone（木色底板），两个 ArUco 定位码分别在图像左上和右下。左边是 Bin A，右边是 Bin C / Bin D，左上是 Loading Area。机械臂和吸管从图像**下边**进来。
- 观察到的问题：
  - 右下角的定位码被吸管和杜邦线挡住了一部分，可能影响检测，建议理线。（2026-12-02 晚已理线，两个码都能检测到）
  - 白色区域略过曝，方块表面有反光，指导书也提到了镜面反光问题。
  - 靠近图像下边的那一排就是"红色区域"，不要在那里放目标。
- **OpenCV 的摄像头编号和 dshow 的设备号不一样**（见上表），用 `cv2.VideoCapture(i, cv2.CAP_DSHOW)` 时以画面为准。
- OpenCV 抓帧前先设置 `CAP_PROP_FOURCC = MJPG`、1920×1080，再丢掉前 30 帧，等自动曝光稳定。

用 ffmpeg 抓一帧（不需要 OpenCV）：

```powershell
ffmpeg -hide_banner -y -f dshow -video_device_number 1 -i "video=H264 USB Camera" -vf "select=gte(n\,30)" -frames:v 1 snapshot.jpg
```

（`select=gte(n\,30)` 表示跳过前 30 帧，等自动曝光稳定后再取图。）

---

## 8. 测试脚本与结果

### 8.1 `scripts/test_connection.py`（只读，不会让机械臂动）

依次读取：Atom 是否连接、Atom 固件版本、舵机是否上电、关节角、末端坐标。2026-12-02 的结果：

```
Atom connected                 1
Atom firmware                  7.3
Servos powered                 1
Joint angles (deg)             [38.93, -6.67, 15.64, 135.0, -151.34, 20.12]
End coords [x,y,z,rx,ry,rz]    [42.7, -75.0, 259.6, 121.08, -0.76, 94.42]
```

另外读到 `get_basic_version() = 2.4`、`get_modify_version() = 4`。

### 8.2 `scripts/test_micro_motion.py`（会让机械臂动）

每个关节单独动 `--delta` 度（默认 5，上限 10），速度 `--speed`（默认 20，上限 40）。到位后退回，最后整体回到起始姿态。靠近限位的关节会自动反方向动；按 Ctrl+C 会调用 `stop()` 急停，然后回到起始姿态。

| 关节 | 起始 | 目标 | 实际到达 | 结果 |
|---|---|---|---|---|
| J1 | 38.93 | 43.93 | 43.06 | OK |
| J2 | -6.67 | -1.67 | -2.02 | OK |
| J3 | 15.64 | 20.64 | 19.77 | OK |
| J4 | 135.00 | 140.00 | 约 136.4 | **超时** |
| J5 | -151.34 | -146.34 | -148.00 | OK |
| J6 | 20.21 | 25.21 | 24.43 | OK |

回到起始姿态后各关节误差 0.5°–1.05°。

---

## 9. 已知问题与待办

- [ ] **J4 在 135° 附近不跟手**：往 140° 只能到约 136.4°，往 130° 能到 132.0°，舵机状态和错误码都是 0。更像是机械阻力（管线拉紧或负载），不像舵机故障。需要检查 J4 附近的吸管和线缆。抓取用的姿态一般不会用到这么大的 J4 角度。
- [x] 在 media-cog 中安装 opencv-python、torch（CPU）、transformers、open_clip（2026-12-02）。
- [x] 确认 VID_05A3 那个摄像头：它也俯拍工作台，和 VID_32E4 是一对双目（2026-12-02）。
- [x] 右下角定位码的 ID = 1（2026-12-02 晚，理线后）。
- [x] 实测吸泵开关（3.4 节的 GPIO 命令）：2026-12-02 确认可用。
- [ ] 实测吸泵吸起方块的效果：需要多大吸附时间，抬升过程中会不会掉。
- [ ] **吸附头校正**：2026-12-02 第一次自主抓取时被戳歪，需要扶正或更换（见 [lessons_learned.md](lessons_learned.md)）。
- [ ] 相机标定：按 [teaching_calibration.md](teaching_calibration.md) 的方法，用 LED 自动标定建立"像素 → 机械臂坐标"的映射，再手动示教各处高度。
- [ ] （可选）更新 CH9102 驱动，以后用 MyStudio 高速烧录才不会失败。

---

## 10. 故障排查速查

| 现象 | 原因 / 处理 |
|---|---|
| 测试页 `Atom: no`，或者 J5、J6 突然变软、程序报 Atom not connected | 先检查 **Atom 的 Type-C 线**（Atom 和 J5、J6 靠它供电，2026-12-02 拔线时出现过）和底座**外接电源**；再断电重启，重新进入 Transponder → USB UART；还不行再考虑 Atom 固件 |
| MyStudio 烧录报 `Timed out waiting for packet header` / `FlashID=0x0` | 921600 高速通信不稳定（CH9102 驱动旧）。改用 5.4 节的 115200 手动烧录，或更新驱动 |
| 烧录失败后屏幕黑屏 | 固件只写了一部分，不是硬件坏了。重新完整烧录一次即可 |
| 吸泵一直空转 | Basic 没在运行固件，控制引脚没被拉到"关"。先拔吸泵线；固件正常后用 `set_basic_output(5, 1)` 关闭 |
| 程序连上了但读不到数据 / 返回 -1 | 机械臂不在 USB UART 模式（可能被重启回了主菜单），重新进入 Transponder → USB UART |
| `python` 跳到 Microsoft Store | 没用对环境，改用 `D:\miniconda3\envs\media-cog\python.exe` |
| ffmpeg / OpenCV 打不开摄像头（`Could not run graph`） | 摄像头被其他程序占用，比如 Windows 相机、微信视频、OBS，先关掉它们 |
| pip 报 `from versions: none` | 清华镜像的问题，加 `-i https://pypi.org/simple` 走官方源 |
