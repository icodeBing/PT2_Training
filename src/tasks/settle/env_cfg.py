"""Flat-ground force-compliant threshold-following environment for PT2.

Combines:
- SETTLE upper-body compliance & admittance velocity targets (4 arm contact points),
- PT2_gait's calibrated omnidirectional AdaptiveGaitPhase clock & contact schedule,
- Lower-body-only AMP observations (7 leg/pelvis links, excluding all 4 arm links)
  so human-like stepping style never fights upper-body compliance.
"""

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
  PT2_FOOT_BODY_NAMES,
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
  foot_distance_penalty,
)
from src.tasks.velocity.mdp import AdaptiveGaitPhaseCfg

# Lower-body-only AMP body list (7 links): excludes all 4 arm links so the AMP
# style discriminator guides natural upright stepping without resisting arm compliance.
PT2_LOWER_AMP_BODY_NAMES = (
  "base_link",
  "left_hip_roll_link",
  "left_knee_pitch_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_pitch_link",
  "right_ankle_roll_link",
)


def _pt2_settle_gait_phase_cfg() -> AdaptiveGaitPhaseCfg:
  """PT2_gait's calibrated omnidirectional alternating gait phase oscillator."""
  return AdaptiveGaitPhaseCfg(
    kinematic_joint_names=("left_knee_pitch_joint", "right_knee_pitch_joint"),
    kinematic_joint_signs=(1.0, 1.0),
    cadence_offset=0.78,
    cadence_slope=1.225,
    cadence_range=(1.2, 2.0),
    pure_lateral_cadence_scale=1.5,
    pure_turn_cadence_scale=1.5,
    forward_cadence_scale=1.3,
    backward_cadence_scale=1.2,
    turning_radius=0.12,
    command_threshold=0.05,
    min_joint_amplitude=0.08,
    full_joint_amplitude=0.35,
    correction_gain=0.75,
    max_correction_rate=0.12,
    stop_correction_rate=0.75,
    zero_observation_when_inactive=True,
    use_kinematic_correction=False,
    restart_at_zero_on_activation=True,
  )


def _settle_observations_cfg(play: bool) -> dict[str, ObservationGroupCfg]:
  """Proprioceptive actor (5-frame), privileged critic (3-frame), lower-body AMP (1-frame)."""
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
    "gait_phase": ObservationTermCfg(
      func=amp_mdp.gait_phase,
      params={"command_name": "twist"},
    ),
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

  def body_term(func, body_names: tuple[str, ...]) -> ObservationTermCfg:
    return ObservationTermCfg(
      func=func,
      params={
        "anchor_cfg": SceneEntityCfg("robot", body_names=(PT2_ANCHOR_NAME,)),
        "body_cfg": SceneEntityCfg(
          "robot", body_names=body_names, preserve_order=True
        ),
      },
    )

  critic_terms = {
    "base_ang_vel": deepcopy(actor_terms["base_ang_vel"]),
    "projected_gravity": deepcopy(actor_terms["projected_gravity"]),
    "command": ObservationTermCfg(func=mdp.privileged_following),
    "gait_phase": deepcopy(actor_terms["gait_phase"]),
    "joint_pos": deepcopy(actor_terms["joint_pos"]),
    "joint_vel": deepcopy(actor_terms["joint_vel"]),
    "actions": deepcopy(actor_terms["actions"]),
    "base_lin_vel": ObservationTermCfg(
      func=amp_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "body_pos_b": body_term(amp_mdp.robot_body_pos_b, PT2_AMP_BODY_NAMES),
    "body_ori_b": body_term(amp_mdp.robot_body_ori_b, PT2_AMP_BODY_NAMES),
  }

  amp_terms = {
    "body_pos_b": body_term(amp_mdp.robot_body_pos_b, PT2_LOWER_AMP_BODY_NAMES),
    "body_ori_b": body_term(amp_mdp.robot_body_ori_b, PT2_LOWER_AMP_BODY_NAMES),
    "body_lin_vel_b": body_term(amp_mdp.robot_body_lin_vel_b, PT2_LOWER_AMP_BODY_NAMES),
    "body_ang_vel_b": body_term(amp_mdp.robot_body_ang_vel_b, PT2_LOWER_AMP_BODY_NAMES),
  }

  return {
    "actor": _observation_group_cfg(
      actor_terms, history_length=5, enable_corruption=not play
    ),
    "critic": _observation_group_cfg(
      critic_terms, history_length=3, enable_corruption=False
    ),
    "amp": _observation_group_cfg(
      amp_terms, history_length=1, enable_corruption=False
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
  """Build the PT2 SETTLE environment with PT2_gait phase clock & lower-body AMP."""
  cfg = pt2_env_cfg(play=play, startup_forward=False)
  cfg.episode_length_s = int(1e9) if play else 30.0
  cfg.commands = {
    "twist": SettleCommandCfg(
      debug_vis=play,
      gait_phase=_pt2_settle_gait_phase_cfg(),
    )
  }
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
    # Upper-body compliance, spring matching, and gentle anti-flailing arm regularization.
    "arm_tracking": RewardTermCfg(func=mdp.arm_tracking, weight=1.2),
    "spring_matching": RewardTermCfg(func=mdp.spring_matching, weight=0.5),
    "unloaded_arm_posture": RewardTermCfg(func=mdp.unloaded_arm_posture, weight=-1.5),
    "arm_joint_vel_l2": RewardTermCfg(func=mdp.arm_joint_vel_l2, weight=-0.005),
    # Whole-body admittance velocity, balance, uprightness, heading, and survival.
    "velocity": RewardTermCfg(func=mdp.tracking_velocity, weight=3.0),
    "balance": RewardTermCfg(func=mdp.balance_factor, weight=2.5),
    "base_orientation": RewardTermCfg(func=mdp.base_orientation_l2, weight=-3.0),
    "base_roll": RewardTermCfg(
      func=amp_mdp.torso_roll_l2,
      weight=-3.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,))},
    ),
    "heading": RewardTermCfg(func=mdp.heading_tracking, weight=2.5),
    "survival": RewardTermCfg(func=env_mdp.is_alive, weight=2.0),
    # Per-joint variable posture (waist + 12 leg joints; leaves all 8 arm joints free).
    "lower_body_pose": RewardTermCfg(
      func=LowerBodyVariablePosture,
      weight=1.0,
      params={"walking_threshold": 0.05},
    ),
    "hip_roll_deviation_l2": RewardTermCfg(
      func=amp_mdp.joint_deviation_l2,
      weight=-0.5,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=("left_hip_roll_joint", "right_hip_roll_joint")
        ),
      },
    ),
    # PT2_gait phase-locked omnidirectional contact schedule (prevents both
    # toe-dragging and single-leg freezing by alternating stance/swing every ~0.4s).
    "gait_phase_contact": RewardTermCfg(
      func=amp_mdp.gait_phase_contact_schedule_speed_adaptive,
      weight=12.0,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "walk_duty_factor": 0.60,
        "run_duty_factor": 0.30,
        "run_start_speed": 0.85,
        "run_full_speed": 1.35,
        "transition_width": 0.025,
        "reward_margin": 0.10,
        "activity_timeout": 1.0,
        "foot_names": PT2_FOOT_BODY_NAMES,
      },
    ),
    "flat_touchdown": RewardTermCfg(
      func=amp_mdp.flat_touchdown,
      weight=-1.0,
      params={
        "sensor_name": "feet_ground_contact",
        "std": math.radians(15.0),
        "contact_window_s": 0.08,
        "deadband": math.radians(3.0),
        "foot_names": PT2_FOOT_BODY_NAMES,
        "swing_toe_up_weight": 1.0,
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
      },
    ),
    "walk_air_time_symmetry": RewardTermCfg(
      func=amp_mdp.forward_feet_air_time_symmetry_huber_l1,
      weight=-5.0,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "air_time_soft_range": 0.10,
        "huber_delta": 1.0,
        "minimum_command": 0.06,
        "warmup_seconds": 1.0,
        "min_air_time": 0.08,
      },
    ),
    # Gentle clearance/slip shaping + Gait/* TensorBoard diagnostics (no single-leg cheat).
    "gait": RewardTermCfg(
      func=GaitReward,
      weight=1.0,
      params={
        "clearance_weight": 10.0,
        "swing_height_weight": 0.4,
        "slip_weight": 2.0,
        "air_time_weight": 1.0,
        "single_support_weight": 0.0,
        "double_stance_weight": 0.0,
        "air_time_min_s": 0.14,
        "target_height_m": 0.06,
        "command_threshold_m_s": 0.05,
      },
    ),
    "foot_distance": RewardTermCfg(
      func=foot_distance_penalty,
      weight=-2.0,
      params={"min_distance": 0.15},
    ),
    "slip": RewardTermCfg(
      func=mdp.foot_slip,
      weight=-1.5,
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
