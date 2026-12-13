"""Flat-ground force-compliant threshold-following environment for PT2."""

from __future__ import annotations

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from src.assets.robots.pt2 import PT2_ACTION_SCALE
from src.tasks.amp_loco import mdp as amp_mdp
from src.tasks.amp_loco.config.pt2_gait.pt2_base.constants import (
  OBS_LATENCY_RANGE_S,
  POLICY_DT_S,
  PT2_AMP_BODY_NAMES,
  PT2_ANCHOR_NAME,
  PT2_ROOT_NAME,
)
from src.tasks.amp_loco.config.pt2_gait.pt2_base.env_cfgs import (
  _observation_group_cfg,
  pt2_env_cfg,
)
from src.tasks.settle import mdp
from src.tasks.settle.command import SettleCommandCfg
from src.tasks.settle.gait import (
  GaitReward,
  LowerBodyVariablePosture,
  feet_mode_symmetry,
  foot_distance_penalty,
)


def _settle_observations_cfg(play: bool) -> dict[str, ObservationGroupCfg]:
  """Proprioceptive actor obs (5-frame history) and privileged critic obs (3-frame)."""
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=amp_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=amp_mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(func=mdp.safe_and_heading),
    "joint_pos": ObservationTermCfg(
      func=amp_mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=amp_mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.5, n_max=0.5),
    ),
    "actions": ObservationTermCfg(func=amp_mdp.last_action),
  }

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
    return ObservationTermCfg(
      func=func,
      params={
        "anchor_cfg": SceneEntityCfg("robot", body_names=(PT2_ANCHOR_NAME,)),
        "body_cfg": SceneEntityCfg(
          "robot", body_names=PT2_AMP_BODY_NAMES, preserve_order=True
        ),
      },
    )

  critic_terms = {
    "base_ang_vel": deepcopy(actor_terms["base_ang_vel"]),
    "projected_gravity": deepcopy(actor_terms["projected_gravity"]),
    "command": ObservationTermCfg(func=mdp.privileged_following),
    "joint_pos": deepcopy(actor_terms["joint_pos"]),
    "joint_vel": deepcopy(actor_terms["joint_vel"]),
    "actions": deepcopy(actor_terms["actions"]),
    "base_lin_vel": ObservationTermCfg(
      func=amp_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "body_pos_b": body_term(amp_mdp.robot_body_pos_b),
    "body_ori_b": body_term(amp_mdp.robot_body_ori_b),
  }

  return {
    "actor": _observation_group_cfg(
      actor_terms, history_length=5, enable_corruption=not play
    ),
    "critic": _observation_group_cfg(
      critic_terms, history_length=3, enable_corruption=False
    ),
  }


def _lin_vel_z_l2(env) -> object:
  return env.scene["robot"].data.root_link_lin_vel_w[:, 2].square()


def _body_ang_vel_xy_l2(env) -> object:
  return env.scene["robot"].data.root_link_ang_vel_b[:, :2].square().sum(dim=-1)


def _soft_landing(env, sensor_name: str = "feet_ground_contact") -> object:
  sensor = env.scene[sensor_name]
  first_contact = sensor.compute_first_contact(env.step_dt)
  force_z = sensor.data.force[..., 2].abs()
  return (force_z * first_contact).sum(dim=-1)


def pt2_settle_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Build the PT2 SETTLE force-compliant threshold-following environment."""
  cfg = pt2_env_cfg(play=play, startup_forward=False)
  cfg.episode_length_s = int(1e9) if play else 30.0
  cfg.commands = {"twist": SettleCommandCfg(debug_vis=play)}
  cfg.curriculum.clear()
  cfg.metrics.clear()

  # Remove AMP-loco / delayed-reset / velocity-push events that conflict with SETTLE.
  for name in (
    "push_robot",
    "init_delayed_reset",
    "airborne_delay_reset",
    "contact_yaw_torque",
    "init_startup_forward_motion_loader",
    "reset_startup_forward_from_motion",
  ):
    cfg.events.pop(name, None)

  cfg.events["reset_base"] = EventTermCfg(
    func=env_mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "pose_range": (
        {}
        if play
        else {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.0, 0.02),
          "yaw": (-math.pi, math.pi),
        }
      ),
      "velocity_range": {},
    },
  )
  cfg.events["reset_robot_joints"] = EventTermCfg(
    func=env_mdp.reset_joints_by_offset,
    mode="reset",
    params={
      "position_range": (0.0, 0.0) if play else (-0.025, 0.025),
      "velocity_range": (0.0, 0.0),
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
    },
  )

  # Loosen arm action scale around the standing pose for upper-body compliance,
  # while keeping legs/waist at PT2's 0.25 scale.
  scale = dict(PT2_ACTION_SCALE)
  for expr in (
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_elbow_pitch_joint",
  ):
    scale[expr] = max(scale.get(expr, 0.25), 0.35)
  cfg.actions["joint_pos"] = mdp.SettlePositionActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    scale=scale,
    use_default_offset=True,
  )

  cfg.observations = _settle_observations_cfg(play=play)

  # Keep self-collision sensor responsive to brief contacts.
  for sensor in cfg.scene.sensors:
    if sensor.name == "self_collision":
      sensor.reduce = "maxforce"
      sensor.history_length = cfg.decimation

  cfg.rewards = {
    # Upper-body compliance & spring matching.
    "arm_tracking": RewardTermCfg(func=mdp.arm_tracking, weight=1.0),
    "spring_matching": RewardTermCfg(func=mdp.spring_matching, weight=0.5),
    # Whole-body admittance velocity, balance, uprightness, heading, and survival.
    "velocity": RewardTermCfg(func=mdp.tracking_velocity, weight=1.0),
    "balance": RewardTermCfg(func=mdp.balance_factor, weight=2.5),
    "base_orientation": RewardTermCfg(func=mdp.base_orientation_l2, weight=-3.0),
    "heading": RewardTermCfg(func=mdp.heading_tracking, weight=1.5),
    "survival": RewardTermCfg(func=env_mdp.is_alive, weight=2.0),
    # Per-joint variable posture (waist + 12 leg joints; leaves all 8 arm joints free).
    "lower_body_pose": RewardTermCfg(
      func=LowerBodyVariablePosture,
      weight=1.5,
      params={"walking_threshold": 0.05},
    ),
    # Omnidirectional dt-normalized gait shaping (anti-shuffling + anti-dragging).
    "gait": RewardTermCfg(
      func=GaitReward,
      weight=1.0,
      params={
        "clearance_weight": 20.0,
        "swing_height_weight": 0.8,
        "slip_weight": 4.0,
        "air_time_weight": 2.0,
        "single_support_weight": 1.5,
        "double_stance_weight": 1.5,
        "air_time_min_s": 0.14,
        "target_height_m": 0.06,
        "command_threshold_m_s": 0.05,
      },
    ),
    "mode_symmetry": RewardTermCfg(
      func=feet_mode_symmetry,
      weight=1.0,
      params={
        "sensor_name": "feet_ground_contact",
        "command_threshold": 0.05,
      },
    ),
    "foot_distance": RewardTermCfg(
      func=foot_distance_penalty,
      weight=-2.0,
      params={"min_distance": 0.15},
    ),
    "slip": RewardTermCfg(
      func=mdp.foot_slip,
      weight=-3.0,
      params={
        "sensor_name": "feet_ground_contact",
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
      },
    ),
    "landing": RewardTermCfg(
      func=_soft_landing,
      weight=-9e-4,
      params={"sensor_name": "feet_ground_contact"},
    ),
    # Base regularization & safety.
    "body_ang_vel": RewardTermCfg(func=_body_ang_vel_xy_l2, weight=-0.05),
    "lin_vel_z": RewardTermCfg(func=_lin_vel_z_l2, weight=-0.5),
    "dof_pos_limits": RewardTermCfg(func=amp_mdp.joint_pos_limits, weight=-1.0),
    "action_rate_l2": RewardTermCfg(func=amp_mdp.action_rate_l2, weight=-0.03),
    "joint_velocity": RewardTermCfg(
      func=env_mdp.joint_vel_l2,
      weight=-0.0005,
      params={"asset_cfg": SceneEntityCfg("robot")},
    ),
    "self_collisions": RewardTermCfg(
      func=amp_mdp.self_collision_cost,
      weight=-0.5,
      params={"sensor_name": "self_collision", "force_threshold": 1.0},
    ),
  }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=amp_mdp.time_out, time_out=True),
    "bad_orientation": TerminationTermCfg(
      func=amp_mdp.bad_orientation,
      params={"limit_angle": math.radians(70.0)},
    ),
    "low_height": TerminationTermCfg(
      func=mdp.low_root_height,
      params={"minimum_fraction": 0.62},
    ),
  }
  return deepcopy(cfg)
