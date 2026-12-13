# PT2_gait

PT2_gait 使用本包内的 AMP 动作数据集 `src/assets/motions/pt2/pt2_umr/`。
判别器从该目录加载专家动作，启动复位使用其中的
`B15_forward_only_stageii.npz`。路径由 `constants.py` 相对本包位置生成。

任务配置位于本目录。训练和回放入口使用仓库根目录下的脚本：

```bash
python scripts/train.py PT2_gait --env.scene.num-envs=4096 --gpu-ids '[0]'
```

检查三个提取任务的注册、配置隔离、命令行解析和动作数据：

```bash
python -m unittest discover -s tests -v
```

`PT2_gait` is based directly on `PT2`, not `PT2-low`. It keeps the base PT2
command ranges and explicitly enables its existing 10% startup sampling.
It adds phase-conditioned foot-contact
supervision and speed-dependent body-pitch tracking.

`base_pitch_tracking` 根据机身坐标系下的实际基座速度 `vx` 设置 pitch 目标：
`|vx| > 0.15 m/s` 时目标为向前倾 `10°`，`|vx| <= 0.15 m/s` 时目标为
向前倾 `5°`。后退超过阈值时同样使用 `10°` 目标；侧向速度和 yaw 角速度不改变目标。
该项使用 `base_link` 的 pitch，奖励为
`exp(-((pitch - target_pitch) / radians(5))**2)`，当前权重为 `0.0`，暂时关闭。
其函数在目标角度处取得最大值，在摔倒或抱起后的延迟复位窗口内置零。
站立命令下（平面速度命令模长加 yaw 命令绝对值不超过 `0.1`），原有
`stand_base_pitch`（权重 `-20.0`）和 `base_orientation`（权重 `-2.0`）
也改为相对 `5°` 前倾计算误差；在该角度处俯仰误差为零，偏离时受罚。
运动命令下两项惩罚保持原有行为。训练后的实际姿态由各奖励和 AMP 共同决定。

`stand_base_height` 在同样的站立命令条件下跟踪基座离地高度 `0.417 m`，
奖励为 `exp(-((height - 0.417) / 0.05)**2)`，权重为 `3.0`。
平地用基座世界 Z 减环境原点 Z；`PT2_gait_rough` 改用基座当前 XY 下的实际地表高度。
误差为零时原始奖励为 1，偏差 5 cm 时约为 0.368，偏差 10 cm 时约为 0.018。
运动命令下和摔倒／抱起后的延迟复位窗口内置零。修改后需重新启动训练进程并继续训练。

`hip_roll_deviation_l2` 惩罚左右 hip_roll 偏离各自默认关节角度：
`sum((q_hip_roll - q_default_hip_roll)**2)`，权重为 `-2.0`，角度单位为弧度。
默认角度读取机器人的 `default_joint_pos`，当前左右 hip_roll 均为 `0`。
该项在站立、前后行走、侧移和转向时均生效，不依赖速度命令或触地状态；
摔倒或抱起后的延迟复位窗口内置零。原有仅稳定站立时生效的
`stable_stand_hip_roll` 继续保留。

`forward_feet_min_width` 在直线前进命令下惩罚双脚过近或交叉：
`vx > 0.1 m/s`、`|vy| < 0.08 m/s` 且 `|wz| < 0.08 rad/s` 时启用。
将左、右踝位置差投影到 `base_link` 的水平朝向横轴，得到有符号间距
`d = y_left - y_right`，计算 `relu((0.16 - d) / 0.04)**2`，权重为 `-0.5`。
双踝横向间距达到 16 cm 后不再惩罚；交叉步的负间距会受到更大惩罚。
该项不依赖触地状态，在支撑和摆动阶段均生效；仅使用机身 yaw，脚的前后错位、
高度差以及机身 roll/pitch 不计入步宽。摔倒或抱起后的延迟复位窗口内置零。
修改奖励后需要继续训练才能改变策略步态。

`pure_lateral_feet_alignment` 在纯侧移命令下惩罚左右脚一前一后：
`|vy| > 0.1 m/s`、`|vx| < 0.08 m/s` 且 `|wz| < 0.08 rad/s` 时启用。
将左右踝位置差投影到 `base_link` 的水平朝向前轴，得到前后差 `dx`，
计算 `(relu(abs(dx) - 0.02) / 0.04)**2`，权重为 `-0.5`。
前后差 2 cm 内不惩罚，超过后按平方加罚；左右侧移、任意一只脚在前时对称生效。
该项在支撑和摆动阶段均生效，不计入横向步宽、高度差及机身 roll/pitch；
摔倒或抱起后的延迟复位窗口内置零。重新启动训练进程后生效，
可从已有 checkpoint 继续训练以改善侧移时双脚前后错位。

`self_collision` 将全身自碰撞作为失败终止：任意未被模型排除的自碰撞，
接触力超过 `1.0 N` 即在当前策略步结束时 reset，包括手臂与 hip_roll、
左右 knee link 之间的接触。传感器保留最大力接触，并记录完整的 8 个物理子步
（20 ms），以捕获短暂碰撞。固定延迟子集在当前步满足倒地条件，或抱起施力
窗口生效时，自碰撞仅保留原有 `self_collisions` 惩罚，不触发 reset；倒地与
碰撞在同一步发生也适用。倒地持续 250 步和回合超时仍按原规则复位。
恢复窗口之外（包括固定延迟子集尚未倒地、普通跑步腾空）仍按自碰撞失败立即
复位，计入现有 `is_terminated` 惩罚，不作为超时截断。自碰撞惩罚阈值仍为
`10 N`、权重仍为 `-0.1`。`PT2_watch` 继承该设置。
修改代码后需重新启动训练进程，
可从已有 checkpoint 继续训练。

启动参考和 AMP 专家数据都来自本包内的 `pt2_umr` 目录；这些是运动学参考，训练仍使用
本任务原有的自碰撞终止、奖励和复位规则。

The command term maintains a phase only while planar speed or an effective
turn command exceeds `0.06`. The phase is exposed to the actor and critic as
`(sin(2*pi*phase), cos(2*pi*phase))`; it is exactly `(0, 0)` while standing.
The phase is purely command-driven: it starts at `0` when motion begins,
advances with the commanded cadence, and returns to `0` when the motion command
stops. Knee angles and knee velocities do not modify the phase clock.
The phase reward supervises foot-contact timing:

* the left swing is centered at phase `0.25` and the right swing at `0.75`;
* walking uses a `0.60` per-foot contact duty, allowing double support;
* running transitions to `0.30` duty as speed rises, allowing a flight phase;
* window edges are soft and down-weighted so the policy can choose its own
  transition timing.

The reward uses a `0.10` contact-error margin. Contact-schedule error at or
above this value receives zero reward, so a moving command paired with standing
on both feet cannot collect phase reward. It also requires a recent foot swing:
if neither foot has left the ground during the previous `1.0 s`, the phase
reward is zero even during phases where double support is otherwise valid.

Contact sensor primaries are mapped by body name to an explicit
`[left_ankle_roll_link, right_ankle_roll_link]` order before the phase reward
evaluates contact. This avoids relying on MuJoCo's XML body order, which is
right then left for PT2. TensorBoard logs per-foot actual/target contact,
per-foot schedule error, phase, active ratio, and target cadence.

All rewards from the base `PT2` task are retained. This task adds
`gait_phase_contact`, `stand_base_height`, `base_pitch_tracking`, `hip_roll_deviation_l2`,
`forward_feet_min_width`, and `pure_lateral_feet_alignment`;
knee trajectories, foot height,
and swing style keep their base PT2 definitions and AMP motion prior.
The fallen/airborne delayed-reset events are based on `PT2`, with a higher
fall-height threshold. PT2_gait and PT2_gait_rough training apply periodic
multi-directional pushes to the existing fixed 5% fall-delay subset to keep
sampling falls as the gait improves. During either delay window, the policy
receives a joint velocity L2 cost with weight `-0.01`. TensorBoard logs the
fallen and lifted fractions separately. For each state, compute the joint
speed RMS as `sqrt(joint_vel_sq / fraction)` when the fraction is positive.
The default-joint-pose recovery reward stays disabled. Self-collisions only
incur the existing contact penalty during fallen/lifted recovery windows;
outside those windows they still reset immediately.

The phase cadence is calibrated from PT2 joint trajectories:

| Speed | Full-cycle frequency | Full-cycle period |
|---:|---:|---:|
| `0.23 m/s` | `~0.59 Hz` | `~1.70 s` |
| `0.57 m/s` | `~0.74 Hz` | `~1.35 s` |
| `1.56--1.79 m/s` | `~1.31--1.36 Hz` | `~0.73 s` |

The configured cadence increases linearly with commanded speed and is clamped
so the task runs at roughly `1.67 s`, `1.35 s`, and `0.76 s` periods at
`0.30`, `0.57`, and `1.50 m/s` respectively.

Pure lateral and pure in-place turning commands additionally scale their final
clamped cadence by `PURE_LATERAL_CADENCE_SCALE` and
`PURE_TURN_CADENCE_SCALE`, both currently `1.5`. At `vy=0.5 m/s`, the pure
lateral cadence changes from `1.3925` to `2.08875` steps/s; at `wz=1.57 rad/s`,
pure turning changes from `1.2` to `1.8` steps/s.

Pure backward commands scale their final clamped cadence by
`BACKWARD_CADENCE_SCALE`, currently `1.2`, so backward stepping runs 1.2x the
forward cadence at the same speed: `-0.3 m/s` gives `1.44` steps/s instead of
`1.2`, and `-0.6 m/s` gives `1.818` instead of `1.515`.

`FORWARD_CADENCE_SCALE` applies to forward and mixed commands and currently
remains `1.0`; diagonal backward commands are mixed and keep the forward
cadence. All of the per-mode scales are applied after the speed-based clamp, so
a scaled backward or lateral command may exceed `GAIT_CADENCE_RANGE`.
Cadence-comparison recordings can override the scales at runtime without
changing the training configuration.

The full PT2 command range is available from the first training step.

With a zero velocity command, the phase reward terms are inactive and the
standing rewards target a 5-degree forward body pitch. The original `PT2` and
`PT2-low` tasks are unchanged.

Train with:

```bash
conda run -n Instinctmj python scripts/train.py PT2_gait \
  --env.scene.num-envs=4096 --gpu-ids '[0]'
```
