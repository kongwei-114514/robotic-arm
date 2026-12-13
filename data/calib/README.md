# LED 标定数据

`led_<时间>.jsonl`：`scripts/led_calibrate.py --replay --zone-clear`（重跑已有网格）或 `--zone-clear`（新网格）每跑一次生成一个文件，要提交到仓库，组员共用。拟合用 `scripts/fit_calibration.py`，结果写到 `config/calibration.json`。

- 第一行 `{"type": "meta", ...}`：摄像头编号、画面尺寸、开始时两个定位码的像素位置、末端姿态、参考图路径。
- 其余每行 `{"type": "point", ...}`：指令坐标 `cmd`、实测坐标 `coords`、关节角 `angles`、LED 检测结果 `led`（`uv` 像素中心，没找到时为 null）、照片路径 `image`。
- 照片在 `runs/` 下，不提交，只在本机上有。
- 方法和验收标准见 [doc/teaching_calibration.md](../../doc/teaching_calibration.md) 第 2 节。
