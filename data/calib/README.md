# LED 标定数据

`scripts/led_calibrate.py` 每次完整采样会生成 `led_<时间>.jsonl`。新数据保留在本机，仓库已有样本用于离线测试。运行 `python scripts/fit_calibration.py FILE --led-to-tip D --led-to-flange L` 时，用本次采样文件替换 FILE，填入实测尺寸 D 和 L。默认结果保存在 `config/benches/`，需在 `config/local.toml` 中选用。

- 第一行 `{"type": "meta", ...}`：摄像头编号、画面尺寸、开始时两个定位码的像素位置、末端姿态、参考图路径。
- 其余每行 `{"type": "point", ...}`：指令坐标 `cmd`、实测坐标 `coords`、关节角 `angles`、LED 检测结果 `led`（`uv` 像素中心，没找到时为 null）、照片路径 `image`。
- 照片在 `runs/` 下，不提交，只在本机上有。
- 方法和验收标准见 [doc/teaching_calibration.md](../../doc/teaching_calibration.md) 第 2 节。
