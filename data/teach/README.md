# 示教记录

`records.jsonl`：每一行是一条手动示教的记录，由 `scripts/arm_cli.py record LABEL` 追加写入。这个文件要提交到仓库，组员共用。

```json
{"time": "2026-12-03 19:30:00", "label": "cube_apple_top", "angles": [6 个关节角], "coords": [x, y, z, rx, ry, rz], "note": "刚好接触", "image": "runs/2026-12-03/teach_cube_apple_top.jpg"}
```

- label 命名约定和示教流程见 [doc/teaching_calibration.md](../../doc/teaching_calibration.md) 第 2 节。
- `image` 指向的照片在 `runs/` 下，不提交，只在本机上有。
- 吸附头校正或更换之后，旧的高度类记录要在 `note` 里注明，或者直接删掉。
