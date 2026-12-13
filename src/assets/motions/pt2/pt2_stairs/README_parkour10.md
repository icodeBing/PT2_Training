# pt2_stairs / parkour10 子集（AMP 训练格式）

本目录原有的 15 条 PT2 动作保持不变；本次新增 4 条由 UMR 从 CMU SMPL-X
parkour 动作重定向到 PT2 的轨迹，并转换为 `AMP-mjlab-new` 的 AMP 训练格式。

| 文件 | 帧数 @50 Hz | 时长 | 源 UMR 帧数 @60 Hz | 足底最低碰撞盒 z |
| --- | ---: | ---: | ---: | ---: |
| `114_08_stageii.npz` | 670 | 13.38 s | 804 | +0.0050 m |
| `114_09_stageii.npz` | 949 | 18.96 s | 1139 | +0.0050 m |
| `36_01_stageii.npz` | 232 | 4.62 s | 279 | +0.0050 m |
| `36_11_stageii.npz` | 1736 | 34.70 s | 2084 | +0.0050 m |

## 数据格式

与 `pt2_wide_gait_low_v2` / `pt2_umr_turn_50fps` 完全一致：

| 键 | 形状 / 说明 |
| --- | --- |
| `fps` | `(1,)` = 50.0 |
| `joint_pos` / `joint_vel` | `(F, 21)`，已去掉 `head_pitch_joint`，顺序同 PT2 MJCF |
| `body_pos_w` | `(F, 23, 3)`，MJCF 中除 `world` 外的全部刚体 |
| `body_quat_w` | `(F, 23, 4)`，wxyz，世界系 |
| `body_lin_vel_w` / `body_ang_vel_w` | `(F, 23, 3)`，世界系 |
| `body_names` / `joint_names` | 与 MJCF 顺序一致 |
| `source_file` / `source_fps` | 上游 UMR 结果与 60 Hz 源帧率 |
| `grounding` | `target_clearance=0.005000;reference=…;dz=…` |

转换约定：

- UMR 60 Hz `qpos` → 50 Hz：位置/关节线性插值，根四元数 SLERP；
- 保留 UMR 的根轨迹（不重定 xy），整体沿 z 平移，使最低足底碰撞盒离地 5 mm；
- 关节/刚体线速度用 `np.gradient(..., edge_order=1)`，角速度用世界系中心 SO(3) 差分；
- 用 **AMP-mjlab-new 自己的** `src/assets/robots/pt2/xmls/pt2.xml` 做 MuJoCo FK，
  因此 `joint_pos`、`body_*` 与该框架的 MJCF 完全一致。

## 校验

```bash
# UMR 工作区
/home/wcc185012/.miniconda3/envs/UMR/bin/python \
  output/parkour10_pt2/validate_amp_npz.py \
  /home/wcc185012/RL/AMP-mjlab-new/src/assets/motions/pt2/pt2_stairs
```

4/4 通过：schema/顺序、四元数归一化、有限值、速度自洽（<5e-7）、FK 复算误差
（<1.2e-7 m）、足底 5 mm、上身关节与根 xy 相对 UMR 源未改动。框架的
`MotionLoader` 也已实测可加载 4 条轨迹（`fps=50`、`joint_pos (F,21)`、
`body_pos_w (F,23,3)`）。

## 如何在训练中使用

框架现在提供独立的 `PT2_stairs` 任务
（`src/tasks/amp_loco/config/pt2_stairs/`），它只把 AMP 数据集指向本目录，
**不需要修改** `src/tasks/amp_loco/config/pt2/constants.py` 的全局
`PT2_MOTION_SET`，因此 `PT2` / `PT2_gait` / `PT2_watch` 仍使用
`pt2_wide_gait_low_v2`。

```bash
cd /home/wcc185012/RL/AMP-mjlab-new
conda run -n Instinctmj --no-capture-output python scripts/train.py PT2_stairs \
  --env.scene.num-envs=4096 --gpu-ids '[0]'
```

`PT2_stairs` 的启动复位片段指向本目录的
`B15_forward_only_stageii_low.npz`（已存在），无需额外改动。

## 复现

```bash
# 1) UMR 结果 -> AMP NPZ（在 UMR 工作区）
python scripts/export_pt2_amp_npz.py \
  --input output/parkour10_pt2/pt2/{114_08,114_09,36_01,36_11}_stageii_pt2.npz \
  --output-dir output/parkour10_pt2/amp_npz --fps 50 --target-clearance 0.005

# 2) 校验
python output/parkour10_pt2/validate_amp_npz.py output/parkour10_pt2/amp_npz

# 3) 复制到本目录
cp output/parkour10_pt2/amp_npz/*.npz \
  /home/wcc185012/RL/AMP-mjlab-new/src/assets/motions/pt2/pt2_stairs/
```

逐文件 SHA-256 / 帧数 / grounding 见同目录 [`manifest_parkour10.json`](manifest_parkour10.json)。
