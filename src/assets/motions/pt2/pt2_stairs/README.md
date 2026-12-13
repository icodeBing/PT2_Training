# PT2 加宽步态 + low v2 数据集

PT2 默认训练数据集，共 10 条轨迹。

- 9 条完整步态加宽轨迹：原样复制自 `motion_previews/pt2_full_gait_repair_staging/`。
- 1 条最新 low 小步轨迹：基于 `motion_previews/pt2_half_stride_heel_roll_v2/B15_forward_only_stageii_low.npz`，并通过下肢 IK 保持原有脚步，使 `waist_yaw_link` 的完整世界姿态保持固定。
- 加宽轨迹为 50 fps；最新 low 保留预览版本的 40 fps 和匹配的速度通道（0.8 倍速度）。
- low 稳定腰链接完整姿态后通过 MuJoCo FK 重算了全部位姿、关节速度和刚体速度；踝部世界目标与向前迈步时序保持不变。
- `manifest.json` 记录每个文件的来源、SHA-256、帧数、帧率和双踝横向间距。

训练与启动复位共同使用 `src/tasks/amp_loco/config/pt2/env_cfgs.py` 中的 `MOTION_DATASET_DIR`。
10% 启动直行子集使用本目录的 `B15_forward_only_stageii_low.npz`。

| 轨迹 | 帧数 | fps |
| --- | ---: | ---: |
| `B10_-__Walk_turn_left_45_stageii.npz` | 299 | 50 |
| `B10_walk_turn_right_45_mirrored_stageii.npz` | 299 | 50 |
| `B13_-__Walk_turn_right_90_stageii.npz` | 281 | 50 |
| `B14_-__Walk_turn_right_45_t2_stageii.npz` | 290 | 50 |
| `B15_-__Walk_turn_around_stageii.npz` | 375 | 50 |
| `B15_forward_only_rebased_xy_stageii.npz` | 136 | 50 |
| `B15_forward_only_stageii.npz` | 136 | 50 |
| `B15_forward_only_stageii_low.npz` | 136 | 40 |
| `B9_-__Walk_turn_left_90_stageii.npz` | 252 | 50 |
| `B9_walk_turn_right_90_mirrored_stageii.npz` | 252 | 50 |
