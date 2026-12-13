# PT2_stairs

独立的 PT2 楼梯训练任务：地形、深度相机、边缘检测与 `PT2_watch` 一致；
把 AMP 动作数据集换成 `src/assets/motions/pt2/pt2_stairs`，关闭延迟 reset
（两个 delay 事件、对应奖励/指标和延迟奖励掩码参数），并把直接速度命令
`twist` 换成目标点跟踪命令 `base_velocity`（`vx = 0–1.0 m/s`）。

> `PT2` / `PT2_gait` / `PT2_watch` 仍使用 `pt2_wide_gait_low_v2`，本任务不会修改
> `pt2/constants.py` 的任何全局值。

## 数据集

| 项目 | 值 |
|---|---|
| 目录 | `src/assets/motions/pt2/pt2_stairs` |
| 内容 | 原有 15 条动作 + 本次 4 条 UMR parkour 动作（共 19 条） |
| 采样率 | 50 Hz（`B15_forward_only_stageii_low.npz` 为 40 Hz） |
| 启动复位 | 同目录的 `B15_forward_only_stageii_low.npz` |

`PT2_stairs` 的环境事件（`init_startup_forward_motion_loader` /
`reset_startup_forward_from_motion`）和 AMP 判别器都指向该目录；路径定义在
[`constants.py`](constants.py)。

## 训练

```bash
cd /home/wcc185012/RL/AMP-mjlab-new

conda run -n Instinctmj --no-capture-output python scripts/train.py PT2_stairs \
  --env.scene.num-envs=4096 \
  --gpu-ids '[0]'
```

先跑 2 步冒烟：

```bash
conda run -n Instinctmj --no-capture-output python scripts/train.py PT2_stairs \
  --env.scene.num-envs=64 \
  --agent.max-iterations=2 \
  --gpu-ids '[0]'
```

日志目录：`logs/rsl_rl/pt2_stairs_amp_locomotion/<timestamp>/`。

## 目标点跟踪命令

与 `yidong_watch_v1` 一样，`PT2_stairs` 不再直接采样 `vx/vy/wz`，而是：

1. 在地形 `flat_patches["target"]` 上采样一个世界系目标点；
2. 将目标点转换到机体坐标系；
3. 用 `velocity_control_stiffness=2.0` 生成速度命令；
4. 用 `heading_control_stiffness=2.0` 朝目标点转向；
5. 距离目标小于 `0.4 m` 时命令清零，8–12 s 后重新采样目标。

命令范围：

| 通道 | 范围 |
|---|---|
| `vx` | **0.0 – 1.0 m/s**（`only_positive_lin_vel_x=True`） |
| `vy` | 0（不采样侧向速度） |
| `wz` | -1.0 – 1.0 rad/s（朝目标点转向） |

PT2 的自适应步态相位没有丢：本地 `Pt2PoseVelocityCommand` 把
`UniformVelocityCommand` 的 phase oscillator 移植到了 `PoseVelocityCommand`
上，`gait_phase` 观测和 `gait_phase_contact` 奖励改为跟踪
`base_velocity`。

速度跟踪也改成了**只看水平**：

- 原来的 `track_anchor_linear_velocity` 把 anchor 的 z 速度与 0 比较，
  会惩罚爬楼梯所需的竖直运动；
- `PT2_stairs` 改用 `track_anchor_linear_velocity_xy`，只约束 x/y；
- `PT2_watch` 仍保留原来的 3D 跟踪项。

侧移采样已经去掉：

- `lin_vel_y=(0, 0)`，`vy` 始终为 0；
- `PoseVelocityCommand` 没有 `rel_pure_lateral_envs` 这个纯侧移子集；
- 仅侧移时生效的 `pure_lateral_yaw` 奖励已删除（当前 `pt2_stairs` 数据集中
  也没有 `e1_side_*` 侧移轨迹）；
- `turn_lateral_*` 奖励保留，因为它们同时用于纯转向（`wz`），不是只服务侧移。

## 延迟 reset 已关闭

本任务不启用 PT2 的 delayed-reset robustness：

| 项目 | PT2_watch | PT2_stairs |
|---|---|---|
| `init_delayed_reset` | 启用 | **删除** |
| `airborne_delay_reset` | 启用 | **删除** |
| `delayed_reset_default_joint_pose` 奖励 | 启用 | **删除** |
| `mean_delay_steps` 指标 | 启用 | **删除** |
| 其他奖励里的 `mask_delay` / `delay_env_rew_ratio` | 启用 | **删除参数** |

删除后由普通 termination manager 直接 reset，不再有摔倒延迟窗口或周期性
垂直抬升。`PT2_watch` 的这套配置保持不变。

## 地形适配（与 Watch-V1 一致）

PT2 的楼梯地形不是全在 z=0：实测生成器给出的 spawn origin 高度约为

```text
flat / rough / gaps : 0 m
pyramid_stairs      : +0.494 m
pyramid_stairs_inv  : -0.456 m
```

如果继续用 PT2 平地的 `root_height_below_minimum(0.20)`，下楼梯环境一出生
root z 约为 `-0.04 m`，会立刻判定 `bad_base_height`。因此 `PT2_stairs`：

- 把 `bad_base_height` 换成 `root_height_below_env_origin_minimum`，按地形
  origin 相对高度判断；
- reset 改成 Watch-V1 的 parkour 范围：x/y ±0.1 m、yaw ±0.1 rad、速度 ±0.2；
- 关节初始偏移改为 ±0.15 rad；
- 删除 `init_startup_forward_motion_loader` / `reset_startup_forward_from_motion`，
  因为 motion reset 写入的是绝对 root z（平地步态约 0.4 m），在 ±0.5 m 的楼梯
  origin 上会把机器人放进台阶里或悬空。

## 与 PT2_watch 的差异

| 项目 | PT2_watch | PT2_stairs |
|---|---|---|
| AMP 数据集 | `pt2_wide_gait_low_v2` | `pt2_stairs` |
| 启动复位数据 | `pt2_wide_gait_low_v2/B15_*_low.npz` | `pt2_stairs/B15_*_low.npz` |
| 速度命令 | `twist`，直接采样 `vx/vy/wz` | `base_velocity`，目标点跟踪，`vx 0–1.0` |
| 速度跟踪 | 3D（z 目标为 0） | 仅水平 x/y |
| 延迟 reset / 奖励 | 启用 | 关闭 |
| 高度终止 | 绝对 `root_z < 0.2` | 按地形 origin 相对高度 |
| reset | x/y ±0.5、yaw ±π | x/y ±0.1、yaw ±0.1 |
| motion reset | 启用 | 删除 |
| 地形 / 相机 / 边缘检测 | 相同 | 相同（含楼梯） |
| 实验名 | `pt2_watch_amp_locomotion` | `pt2_stairs_amp_locomotion` |

## 新增/修改的文件

- `constants.py`：数据集路径、启动复位片段；
- `command.py`：目标点命令 `Pt2PoseVelocityCommand`，保留 PT2 自适应步态相位；
- `env_cfgs.py`：复制 `PT2_watch` 环境、覆盖 motion 路径、切换
  `twist -> base_velocity`（`vx 0–1.0`），并删除延迟 reset 的事件/奖励/指标/
  掩码参数；
- `rl_cfg.py`：复制 `PT2_watch` runner 并覆盖 `amp_motion_files`、实验名；
- `__init__.py`：注册任务 `PT2_stairs`；
- `tests/test_pt2_stairs.py`：验证本任务指向 stairs 数据、使用目标点命令、
  延迟 reset 已关闭，同时验证 `PT2_watch` 仍使用原数据集和 `twist`。
