# PT2 UMR 完整轨迹

与 `../pt2_umr` 的 20 个 NPZ 一一对应，文件名、帧数及 50 Hz 采样率完全相同。共 10748 帧、214.96 秒。

13 条走路和跑步轨迹用 v4 的直行结果作为目标。双脚目标变换到各段原始行进方向，用五次曲线在约 0.54 秒（走路）或 0.36 秒（跑步）内过渡，再通过腿部逆运动学校正落脚。全段沿用原始根部 XY 路线。转弯及其他未编辑帧沿用原始姿态。重算已编辑文件的关节与刚体运动学字段。

站立、直线后退、转弯后退、左右侧移和左右原地转向共 7 条逐字节复制。全部文件已通过 AMP 和复位加载验证。原始转弯动作中已有的自碰撞随源姿态保留。

[B10 完整左转原始与优化对比](previews/B10_left_turn_45_full_original_vs_optimized.mp4)。两边同为 597 帧、11.94 秒，中间高亮段为两段直行优化之间保留的转弯片段。

完整映射和源文件校验和见 [manifest.json](manifest.json)。直行处理范围采用从 0 开始的左闭右开区间。

| 轨迹 | 完整帧数 | 直行优化范围 |
| --- | ---: | --- |
| [127_04_stageii.npz](127_04_stageii.npz) | 371 | `[280, 371)` |
| [127_06_stageii.npz](127_06_stageii.npz) | 143 | `[5, 143)` |
| [A1_-_Stand_stageii.npz](A1_-_Stand_stageii.npz) | 299 | 原样复制 |
| [B10_-__Walk_turn_left_45_stageii.npz](B10_-__Walk_turn_left_45_stageii.npz) | 597 | `[100, 286)`、`[368, 551)` |
| [B10_walk_turn_right_45_mirrored_stageii.npz](B10_walk_turn_right_45_mirrored_stageii.npz) | 597 | `[100, 286)`、`[368, 551)` |
| [B13_-__Walk_turn_right_90_stageii.npz](B13_-__Walk_turn_right_90_stageii.npz) | 561 | `[70, 233)`、`[297, 561)` |
| [B14_-__Walk_turn_right_45_t2_stageii.npz](B14_-__Walk_turn_right_45_t2_stageii.npz) | 579 | `[99, 302)`、`[397, 579)` |
| [B15_-__Walk_turn_around_stageii.npz](B15_-__Walk_turn_around_stageii.npz) | 751 | `[76, 271)`、`[481, 751)` |
| [B15_forward_only_rebased_xy_stageii.npz](B15_forward_only_rebased_xy_stageii.npz) | 271 | `[76, 271)` |
| [B15_forward_only_stageii.npz](B15_forward_only_stageii.npz) | 271 | `[76, 271)` |
| [B9_-__Walk_turn_left_90_stageii.npz](B9_-__Walk_turn_left_90_stageii.npz) | 503 | `[62, 225)`、`[335, 503)` |
| [B9_walk_turn_right_90_mirrored_stageii.npz](B9_walk_turn_right_90_mirrored_stageii.npz) | 503 | `[62, 225)`、`[335, 503)` |
| [C12_-_run_turn_left_45_stageii.npz](C12_-_run_turn_left_45_stageii.npz) | 219 | `[1, 80)`、`[142, 211)` |
| [C17_-_run_change_direction_stageii.npz](C17_-_run_change_direction_stageii.npz) | 305 | `[10, 113)`、`[183, 305)` |
| [backward_slow_small_step.npz](backward_slow_small_step.npz) | 477 | 原样复制 |
| [backward_turn_left_wide_arc.npz](backward_turn_left_wide_arc.npz) | 560 | 原样复制 |
| [e1_side_l.npz](e1_side_l.npz) | 1022 | 原样复制 |
| [e1_side_r.npz](e1_side_r.npz) | 878 | 原样复制 |
| [e1_turn_l.npz](e1_turn_l.npz) | 974 | 原样复制 |
| [e1_turn_r.npz](e1_turn_r.npz) | 867 | 原样复制 |
