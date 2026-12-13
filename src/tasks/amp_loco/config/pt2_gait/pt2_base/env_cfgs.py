"""PT2 独立的平地 AMP 环境配置。

阅读顺序：观测组 → 随机化与复位事件 → 场景、命令及完整环境。
机器人名称和数据路径见 constants.py，奖励权重见 rewards.py，算法见 rl_cfg.py。
这里只使用 mjlab 基础组件、PT2 资产和共享 MDP，不构造其他机器人配置。
"""

from functools import wraps
import inspect
import math

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from src.assets.robots.pt2 import PT2_ACTION_SCALE, get_pt2_robot_cfg
from src.tasks.amp_loco import mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg

# 保留原有常量的导入位置，兼容仍从 env_cfgs 引用它们的脚本。
from .constants import (
  DECIMATION,
  MOTION_DATASET_DIR,
  OBS_LATENCY_RANGE_S,
  POLICY_DT_S,
  PT2_AMP_BODY_NAMES,
  PT2_ANCHOR_NAME,
  PT2_FOOT_BODY_NAMES,
  PT2_FOOT_GEOM_NAMES,
  PT2_MOTION_SET as PT2_MOTION_SET,
  PT2_PHYSICAL_BODY_NAMES,
  PT2_ROOT_NAME,
  PT2_STARTUP_FORWARD_MOTION_FILES,
  RANDOMIZATION_LENGTH_SCALE,
  RESET_MINIMUM_HEIGHT,
  SIMULATION_DT_S,
  STARTUP_FORWARD_ENV_RATIO,
  STARTUP_FORWARD_SPEED_RANGE,
)
from .rewards import pt2_rewards_cfg


# Match the Mobo-Down-Air delayed-reset robustness setup.  The fixed subset
# delays resets after a fall, while the periodic vertical lift creates runtime
# delayed-reset windows for airborne recovery.
FALLEN_DELAY_ENV_RATIO = 0.05
AIRBORNE_DELAY_ENV_RATIO = 0.05
DELAY_MAX_STEPS = 250
AIRBORNE_FORCE_RANGE_N = (180.0, 260.0)
AIRBORNE_DURATION_S = (0.8, 1.5)
AIRBORNE_COOLDOWN_S = (3.0, 6.0)

DELAY_RECOVERY_REWARD_TERMS = (
  "joint_acc_l2",
  "joint_pos_limits",
  "action_rate_l2",
  "foot_slip",
  "self_collisions",
)


def _zero_reward_during_delay(func):
  """Keep a task reward unchanged normally and zero it during delayed reset."""
  @wraps(func)
  def wrapped(env, **kwargs):
    value = func(env, **kwargs)
    delay_mask = getattr(env, "_delay_reward_mask", None)
    if not isinstance(delay_mask, torch.Tensor):
      return value
    return torch.where(
      delay_mask.to(device=value.device, dtype=torch.bool),
      torch.zeros_like(value),
      value,
    )

  return wrapped


def _configure_delay_recovery_rewards(
  cfg: ManagerBasedRlEnvCfg,
) -> ManagerBasedRlEnvCfg:
  """Leave only negative safety costs active during the recovery window."""
  cfg.rewards["delayed_reset_default_joint_pose"].weight = 0.0
  preserved = set(DELAY_RECOVERY_REWARD_TERMS)
  for name, term in cfg.rewards.items():
    if name not in preserved:
      term.func = _zero_reward_during_delay(term.func)
  return cfg


def _observation_group_cfg(
  terms: dict[str, ObservationTermCfg],
  *,
  history_length: int,
  enable_corruption: bool = False,
) -> ObservationGroupCfg:
  """统一观测拼接与历史长度，并兼容不同 mjlab 版本。"""
  kwargs = {}
  # 新版可显式选择按时间排列；旧版沿用其默认的按观测项排列方式。
  if (
    history_length > 1
    and "history_ordering" in inspect.signature(ObservationGroupCfg).parameters
  ):
    kwargs["history_ordering"] = "time"
  return ObservationGroupCfg(
    terms=terms,
    concatenate_terms=True,
    enable_corruption=enable_corruption,
    history_length=history_length,
    **kwargs,
  )


def _observations_cfg(play: bool) -> dict[str, ObservationGroupCfg]:
  """actor 用可部署观测，critic 额外看特权状态，AMP 判断动作风格。"""
  # 1. actor：IMU、重力方向、速度命令、相对默认姿态的关节角／速度及上一动作。
  # 字典顺序就是拼接顺序；修改时需同步检查 symmetry.py 中的镜像处理。
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.5, n_max=0.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  # 传感延迟只加在 IMU／关节反馈上；命令和上一动作不延迟。
  # 将秒换算为策略步后，当前配置对应 0～1 步；回放时关闭延迟。
  min_lag, max_lag = (
    (0, 0)
    if play
    else (
      max(0, math.floor(OBS_LATENCY_RANGE_S[0] / POLICY_DT_S)),
      max(0, math.ceil(OBS_LATENCY_RANGE_S[1] / POLICY_DT_S)),
    )
  )
  for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
    actor_terms[name].delay_min_lag = min_lag
    actor_terms[name].delay_max_lag = max_lag

  def body_term(func) -> ObservationTermCfg:
    # 所有身体状态统一以腰部为参考，且严格保持 AMP 刚体列表顺序。
    return ObservationTermCfg(
      func=func,
      params={
        "anchor_cfg": SceneEntityCfg("robot", body_names=(PT2_ANCHOR_NAME,)),
        "body_cfg": SceneEntityCfg(
          "robot", body_names=PT2_AMP_BODY_NAMES, preserve_order=True
        ),
      },
    )

  # 2. critic：在 actor 的基础上增加真实线速度、身体位置和朝向。
  # 保留共同观测项的对象共享关系；其延迟设置与 actor 相同。
  critic_terms = {
    **actor_terms,
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "body_pos_b": body_term(mdp.robot_body_pos_b),
    "body_ori_b": body_term(mdp.robot_body_ori_b),
  }

  # 3. AMP：仅使用身体相对位置／朝向／线速度／角速度，不含任务命令。
  amp_terms = {
    "body_pos_b": body_term(mdp.robot_body_pos_b),
    "body_ori_b": body_term(mdp.robot_body_ori_b),
    "body_lin_vel_b": body_term(mdp.robot_body_lin_vel_b),
    "body_ang_vel_b": body_term(mdp.robot_body_ang_vel_b),
  }

  # actor／critic 保留 4 帧历史；AMP 每次提供 1 帧，转移配对由 runner 处理。
  # 训练只对 actor 开启观测噪声，critic／AMP 和回放 actor 均关闭噪声。
  return {
    "actor": _observation_group_cfg(
      actor_terms, history_length=4, enable_corruption=not play
    ),
    "critic": _observation_group_cfg(critic_terms, history_length=4),
    "amp": _observation_group_cfg(amp_terms, history_length=1),
  }


def _events_cfg(play: bool, *, startup_forward: bool) -> dict[str, EventTermCfg]:
  """按执行时机组织事件：startup 一次、reset 每回合、interval 周期触发。"""

  def scaled_range(limit: float) -> tuple[float, float]:
    value = RANDOMIZATION_LENGTH_SCALE * limit
    return (-value, value)

  # 回放关闭训练专用的参数随机化和推扰，保留原有复位与接触脚偏航力矩。
  events = {}
  if play:
    events["randomize_terrain"] = EventTermCfg(
      func=env_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
  else:
    # 训练扰动：周期推扰，以及启动时的摩擦、编码器偏差、质心／惯量变化。
    events.update(
      {
        "push_robot": EventTermCfg(
          func=mdp.push_by_setting_velocity,
          mode="interval",
          interval_range_s=(1.0, 3.0),
          params={
            "velocity_range": {
              "x": (-1.0, 1.0),
              "y": (-0.5, 0.5),
              "z": (-0.4, 0.4),
              "roll": (-0.52, 0.52),
              "pitch": (-0.52, 0.52),
              "yaw": (-0.78, 0.78),
            }
          },
        ),
        "foot_friction": EventTermCfg(
          mode="startup",
          func=dr.geom_friction,
          params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=PT2_FOOT_GEOM_NAMES),
            "operation": "abs",
            "ranges": (0.25, 1.75),
            "shared_random": True,
          },
        ),
        "encoder_bias": EventTermCfg(
          mode="startup",
          func=dr.encoder_bias,
          params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.035, 0.035)},
        ),
        # 基座、腰部和全身各连杆分别叠加质心偏移；长度统一按本地系数缩放。
        "base_com": EventTermCfg(
          mode="startup",
          func=dr.body_com_offset,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
            "operation": "add",
            "ranges": {
              0: scaled_range(0.1),
              1: scaled_range(0.1),
              2: scaled_range(0.15),
            },
          },
        ),
        "torso_com": EventTermCfg(
          mode="startup",
          func=dr.body_com_offset,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ANCHOR_NAME,)),
            "operation": "add",
            "ranges": {
              0: scaled_range(0.15),
              1: scaled_range(0.1),
              2: scaled_range(0.15),
            },
          },
        ),
        "link_com": EventTermCfg(
          mode="startup",
          func=dr.body_com_offset,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=PT2_PHYSICAL_BODY_NAMES),
            "operation": "add",
            "ranges": {axis: scaled_range(0.02) for axis in range(3)},
          },
        ),
        "body_inertia": EventTermCfg(
          mode="startup",
          func=dr.pseudo_inertia,
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=PT2_PHYSICAL_BODY_NAMES),
            "alpha_range": (-0.1783, 0.1312),
          },
        ),
      }
    )

    # 关节物理参数使用乘法随机化；ranges 是相对原模型值的倍率。
    for name, func, ranges in (
      ("joint_damping", dr.joint_damping, (0.3, 1.5)),
      ("joint_friction", dr.joint_friction, (0.0, 1.0)),
      ("joint_armature", dr.joint_armature, (0.5, 1.5)),
    ):
      events[name] = EventTermCfg(
        mode="startup",
        func=func,
        params={
          "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
          "operation": "scale",
          "ranges": ranges,
        },
      )

  # 训练／回放共用的复位流程；启用启动直行时，先普通复位，再覆盖该子集。
  events.update(
    {
      "init_delayed_reset": EventTermCfg(
        func=mdp.init_delayed_reset,
        mode="startup",
        params={
          "delay_reset_env_ratio": FALLEN_DELAY_ENV_RATIO,
          "max_delay_steps": DELAY_MAX_STEPS,
        },
      ),
      "airborne_delay_reset": EventTermCfg(
        func=mdp.apply_vertical_lift,
        mode="step",
        params={
          "env_ratio": AIRBORNE_DELAY_ENV_RATIO,
          "force_range": AIRBORNE_FORCE_RANGE_N,
          "duration_s": AIRBORNE_DURATION_S,
          "cooldown_s": AIRBORNE_COOLDOWN_S,
          "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ANCHOR_NAME,)),
        },
      ),
      "reset_base": EventTermCfg(
        func=env_mdp.reset_root_state_uniform,
        mode="reset",
        params={
          "pose_range": {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "yaw": (-math.pi, math.pi),
          },
          "velocity_range": {
            axis: (-0.5, 0.5) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
          },
        },
      ),
      "reset_robot_joints": EventTermCfg(
        func=env_mdp.reset_joints_by_offset,
        mode="reset",
        params={
          "position_range": (0.0, 0.0),
          "velocity_range": (-0.5, 0.5),
          "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
      ),
      # 启动时缓存运动数据，每次 reset 为约 10% 的环境抽取 low 片段随机帧。
      # 该比例与下方速度命令中的 rel_startup_forward_envs 保持一致。
      "init_startup_forward_motion_loader": EventTermCfg(
        func=mdp.init_motion_file_loader,
        mode="startup",
        params={
          "motion_files": PT2_STARTUP_FORWARD_MOTION_FILES,
          "fallback_motion_dir": MOTION_DATASET_DIR,
        },
      ),
      "reset_startup_forward_from_motion": EventTermCfg(
        func=mdp.reset_startup_forward_from_motion,
        mode="reset",
        params={
          "motion_files": PT2_STARTUP_FORWARD_MOTION_FILES,
          "fallback_motion_dir": MOTION_DATASET_DIR,
          "env_ratio": STARTUP_FORWARD_ENV_RATIO,
          "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
      ),
      # 每 20 ms 对部分接触脚施加偏航力矩，用于训练脚底抗扭转／滑移能力。
      "contact_yaw_torque": EventTermCfg(
        func=mdp.apply_contact_yaw_torque,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        params={
          "sensor_name": "feet_ground_contact",
          "asset_cfg": SceneEntityCfg(
            "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
          ),
          "env_ratio": 0.25,
          "torque_range": (-5.0, 5.0),
          "contact_force_threshold": 1.0,
          "interval_range_s": (0.02, 0.02),
        },
      ),
    }
  )
  if not startup_forward:
    events.pop("init_startup_forward_motion_loader")
    events.pop("reset_startup_forward_from_motion")
  return events


def pt2_env_cfg(
  play: bool = False, *, startup_forward: bool = False
) -> ManagerBasedRlEnvCfg:
  """构造训练／回放环境；派生任务可显式启用启动直行采样。"""
  # 一、接触传感器：脚地接触用于腾空／支撑时间奖励，全身自碰撞单独统计。
  feet_ground = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
    track_air_time=True,
  )
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=PT2_ROOT_NAME, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=PT2_ROOT_NAME, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  # 二、速度命令：x／y 单位 m/s，yaw 单位 rad/s；每 3～8 秒重采样。
  # 默认取消 low 启动直行子集，释放的采样回到普通随机速度池。
  # 站立、纯直行、纯转向和纯侧移仍沿用原有采样参数。
  twist = UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 8.0),
    rel_standing_envs=0.05,
    rel_heading_envs=0.0,  # 当前不分配朝向跟踪环境，直接跟踪采样的 yaw 角速度。
    heading_command=True,
    heading_control_stiffness=0.5,
    debug_vis=True,
    rel_straight_envs=0.1,
    straight_lin_vel_x=(0.1, 1.0),
    rel_pure_turn_envs=0.10,
    rel_pure_lateral_envs=0.10,
    pure_command_min=0.25,
    rel_startup_forward_envs=STARTUP_FORWARD_ENV_RATIO if startup_forward else 0.0,
    startup_forward_lin_vel_x=STARTUP_FORWARD_SPEED_RANGE if startup_forward else None,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.6, 1.5),
      lin_vel_y=(-0.5, 0.5),
      ang_vel_z=(-1.57, 1.57),
      heading=(-math.pi / 2, math.pi / 2),
    ),
  )
  twist.viz.z_offset = 0.60

  # 三、组装完整环境：地形和机器人 → 观测／动作 → 任务目标与终止 → 仿真。
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane", max_init_terrain_level=0),
      entities={"robot": get_pt2_robot_cfg()},
      sensors=(feet_ground, self_collision),
      num_envs=1,  # 工厂默认值；训练时通过 --env.scene.num-envs 覆盖。
      extent=2.0,
    ),
    observations=_observations_cfg(play),
    # 策略输出是默认关节角附近的增量，按 PT2_ACTION_SCALE 缩放后作为位置目标。
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=dict(PT2_ACTION_SCALE),
        use_default_offset=True,
      )
    },
    commands={"twist": twist},
    events=_events_cfg(play, startup_forward=startup_forward),
    rewards=pt2_rewards_cfg(),
    # 超时作为截断；倾倒（70°）或基座过低作为失败终止。
    terminations={
      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
      "bad_orientation": TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(70.0)},
      ),
      "bad_base_height": TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": RESET_MINIMUM_HEIGHT},
      ),
    },
    curriculum={},  # 平地任务当前没有课程调度。
    metrics={
      "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
      "mean_delay_steps": MetricsTermCfg(func=mdp.mean_delay_steps),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name=PT2_ANCHOR_NAME,
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    # 物理求解器与接触容量；策略周期为 timestep × decimation = 20 ms。
    sim=SimulationCfg(
      nconmax=None,
      # Seven capsules per foot increase contact constraints. The full mixed
      # terrain needs at least 680 rows before the first reset; leave headroom.
      njmax=1024,
      contact_sensor_maxmatch=256,
      mujoco=MujocoCfg(
        timestep=SIMULATION_DT_S,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=128,
      ),
    ),
    decimation=DECIMATION,
    episode_length_s=int(1e9) if play else 20.0,  # 训练 20 秒，回放基本不因超时重置。
  )
  return _configure_delay_recovery_rewards(cfg)
