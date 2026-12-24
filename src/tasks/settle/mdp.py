"""Observations, joint targets, and rewards for PT2 threshold following."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from src.assets.robots.pt2.pt2_constants import PT2_JOINT_NAMES
from src.tasks.settle.command import SettleCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


MOVING_SPEED = 0.01


def settle(env: ManagerBasedRlEnv) -> SettleCommand:
  return cast(SettleCommand, env.command_manager.get_term("twist"))


@dataclass(kw_only=True)
class SettlePositionActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> SettlePositionAction:
    return SettlePositionAction(self, env)


class SettlePositionAction(JointPositionAction):
  def __init__(self, cfg: SettlePositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if tuple(self.target_names) != PT2_JOINT_NAMES:
      raise ValueError(f"Expected PT2 policy joints, got {self.target_names}")
    self._load = settle(env)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    data = self._entity.data
    limits = data.soft_joint_pos_limits[:, self._target_ids]
    bias = data.encoder_bias[:, self._target_ids]
    # The base action subtracts encoder bias when writing actuator targets.
    self._processed_actions.clamp_(limits[..., 0] + bias, limits[..., 1] + bias)

  def apply_actions(self) -> None:
    super().apply_actions()
    self._load.apply_load()


def safe_and_heading(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = settle(env)
  heading = term.rc_heading_obs_angle()[:, None]
  safe_scale = float(term.cfg.safe_range[1])
  return torch.cat((term.safe / safe_scale, heading.cos(), heading.sin()), dim=-1)


def privileged_following(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = settle(env)
  yaw = yaw_quat(term.robot.data.root_link_quat_w)
  load_b = quat_apply_inverse(yaw[:, None, :].expand(-1, 4, -1), term.load)
  return torch.cat(
    (
      term.command[:, :2],
      load_b.flatten(1) / 20.0,
      term.offset.flatten(1),
      term.hand_velocity.flatten(1),
      term.mask.float(),
      term.ramp_factor[:, None],
      term.spring[:, None].float(),
    ),
    dim=-1,
  )


def balance_factor(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  height_error = data.root_link_pos_w[:, 2] - data.default_root_state[:, 2]
  tilt = data.projected_gravity_b[:, :2].square().sum(dim=-1)
  # Tight tilt kernel (0.18 rad ~ 10 deg) prevents leaning forward to be dragged.
  return torch.exp(-height_error.square() / 0.07**2 - tilt / 0.18**2)


def base_orientation_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Direct squared tilt penalty to keep PT2 torso upright under external pull."""
  return env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(dim=-1)


def low_root_height(env: ManagerBasedRlEnv, minimum_fraction: float) -> torch.Tensor:
  data = env.scene["robot"].data
  return data.root_link_pos_w[:, 2] < minimum_fraction * data.default_root_state[:, 2]


def arm_tracking(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = settle(env)
  points, velocity = term.point_state()
  actual_disp = points - term.nominal
  desired_disp = term.offset
  pos_err = (actual_disp - desired_disp).norm(dim=-1)
  vel_err = (velocity - term.hand_velocity).norm(dim=-1)
  # Keep recovering points active after load release while reference offset > 5 mm.
  active_mask = term.mask | (desired_disp.norm(dim=-1) > 0.005)
  active = active_mask.float()
  active_count = active.sum(dim=-1).clamp_min(1)
  pos_score = torch.exp(-pos_err / 0.05)
  vel_score = torch.exp(-vel_err / 0.35)
  still = (2.0 * pos_score + vel_score).mean(dim=-1)
  active_score = (
    active * (2.0 * torch.exp(-pos_err / 0.02) + torch.exp(-vel_err / 0.15))
  ).sum(dim=-1)
  # Relative displacement Huber cost prevents freezing under small below-safe loads.
  rel_err = pos_err / desired_disp.norm(dim=-1).clamp_min(0.008)
  rel_huber = torch.where(rel_err < 1.0, 0.5 * rel_err.square(), rel_err - 0.5).clamp(
    max=4.0
  )
  displacement_cost = (active * rel_huber).sum(dim=-1)

  logs = env.extras["log"]
  logs["Settle/active_point_error_m"] = (
    pos_err * active
  ).sum() / active.sum().clamp_min(1)
  planar_load = term.applied_load.sum(dim=1)[:, :2].norm(dim=-1)
  below_safe = (
    active_mask
    & ((planar_load > 0.1) & (planar_load <= term.safe[:, 0]))[:, None]
    & (desired_disp.norm(dim=-1) >= 0.005)
  )
  gain = (actual_disp * desired_disp).sum(dim=-1) / desired_disp.square().sum(
    dim=-1
  ).clamp_min(1e-6)
  logs["Settle/below_safe_displacement_gain"] = (
    gain.clamp(-4.0, 4.0) * below_safe
  ).sum() / below_safe.sum().clamp_min(1)
  logs["Settle/below_safe_reverse_fraction"] = (
    (gain < 0.0) & below_safe
  ).sum() / below_safe.sum().clamp_min(1)
  return still + (active_score - displacement_cost) / active_count


def spring_matching(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = settle(env)
  active = term.mask.float() * term.ramp_factor[:, None]
  applied = term.applied_load
  error = (applied - term.expected_load).norm(dim=-1)
  excess = (applied.norm(dim=-1) - term.safe).clamp_min(0.0)
  return (
    term.spring
    * (
      active * (torch.exp(-error / 3.0) - 0.5 * (excess / 8.0).clamp(max=2.0))
    ).sum(dim=-1)
    / active.sum(dim=-1).clamp_min(1)
  )


def tracking_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = settle(env)
  velocity = term.robot.data.root_link_lin_vel_w[:, :2]
  target = term.body_velocity
  speed = target.norm(dim=-1)
  moving = speed > MOVING_SPEED
  err = (velocity - target).norm(dim=-1)
  progress = (velocity * target).sum(dim=-1) / speed.square().clamp_min(MOVING_SPEED**2)
  balance = balance_factor(env)
  tracking = torch.exp(-err.square() / 0.10**2) * balance
  contin_error = torch.nn.functional.huber_loss(
    err / 0.20, torch.zeros_like(err), reduction="none"
  )
  stall = (1.0 - progress).clamp(0.0, 2.0)
  # Strongly penalize forward velocity lunging (>10% above target speed) to eliminate
  # periodic 0.7-0.9 m/s forward surges followed by braking micro-steps.
  overshoot = (progress - 1.10).clamp(0.0, 2.0)
  # Slightly relax XY rest kernel while turning in place so COM bobbing does not fight stepping.
  turning_in_place = (~moving) & (term.target_yaw_rate.abs() > 0.15)
  rest_sigma = torch.where(turning_in_place, 0.08, 0.05)
  rest = 2.0 * torch.exp(-velocity.square().sum(dim=-1) / rest_sigma.square())
  logs = env.extras["log"]
  logs["Settle/moving_error_m_s"] = (err * moving).sum() / moving.sum().clamp_min(1)
  logs["Settle/rest_speed_m_s"] = (velocity.norm(dim=-1) * ~moving).sum() / (
    ~moving
  ).sum().clamp_min(1)
  yaw_rate = term.robot.data.root_link_ang_vel_w[:, 2]
  heading_ok = (
    ((yaw_rate - term.target_yaw_rate).abs() < 0.35)
    if term.cfg.heading_mode == "follow_pull"
    else (term.heading_error.abs() < 0.25)
  )
  logs["Settle/moving_tracking_fraction"] = (
    moving & (err < 0.05) & (progress >= 0.8) & (balance > 0.8) & heading_ok
  ).sum() / moving.sum().clamp_min(1)
  logs["Settle/over_safe_fraction"] = (
    (term.follow_force.norm(dim=-1) > 0).float().mean()
  )
  logs["Settle/reference_speed_m_s"] = speed.mean()
  logs["Settle/planar_load_N"] = term.applied_load.sum(dim=1)[:, :2].norm(dim=-1).mean()
  return (
    torch.where(moving, 6.0 * tracking - 2.0 * stall - 3.0 * overshoot, rest)
    - contin_error
  )


def heading_tracking(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = settle(env)
  yaw_rate = term.robot.data.root_link_ang_vel_w[:, 2]
  err = term.heading_error.abs()
  wz_err = yaw_rate - term.target_yaw_rate
  logs = env.extras["log"]
  logs["Settle/heading_error_rad"] = err.mean()
  logs["Settle/yaw_rate_error_rad_s"] = wz_err.abs().mean()
  if term.cfg.heading_mode == "fixed":
    return (
      2.0 * torch.exp(-term.heading_error.square() / 0.25**2)
      - 1.0 * term.heading_error.square()
      - yaw_rate.square().clamp(max=9.0)
    )

  # Four-state adaptive heading reward:
  # 1) Yaw-rate tracking with a 0.28 rad/s deadband on the quadratic penalty:
  #    allows natural pelvic counter-yaw during fluid bipedal strides while still
  #    crushing single-arm eccentric yaw spikes (>0.5 rad/s).
  # 2) In auto-turn mode: bonus for aligning body forward to pull velocity.
  # 3) In hold modes (rest / rear backstep): smooth Huber lock to latched hold_heading.
  excess_wz = (wz_err.abs() - 0.28).clamp_min(0.0)
  rate_score = 2.0 * torch.exp(-wz_err.square() / 0.28**2) - 1.5 * excess_wz.square().clamp(
    max=9.0
  )
  align_bonus = torch.exp(-term.pull_angle_error.square() / 0.35**2)
  hold_huber = torch.where(err < 1.0, err.square(), 2.0 * err - 1.0).clamp(max=3.0)
  hold_score = torch.exp(-term.heading_error.square() / 0.25**2) - hold_huber
  holding = (~term.rc_active) & (~term.turn_align_mode)
  logs["Settle/pull_align_error_rad"] = (
    term.pull_angle_error.abs() * term.turn_align_mode
  ).sum() / term.turn_align_mode.sum().clamp_min(1)
  return (
    rate_score
    + term.turn_align_mode.float() * align_bonus
    + holding.float() * hold_score
  )


def foot_slip(
  env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  contact = env.scene[sensor_name].data.found > 0
  speed = (
    env.scene[asset_cfg.name]
    .data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    .norm(dim=-1)
  )
  env.extras["log"]["Settle/foot_slip_m_s"] = (
    speed * contact
  ).sum() / contact.sum().clamp_min(1)
  return (speed.square() * contact).sum(dim=-1)


_LEFT_ARM_JOINTS = (
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_pitch_joint",
)
_RIGHT_ARM_JOINTS = (
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_pitch_joint",
)


_SHOULDER_YAW_JOINTS = (
  "left_shoulder_yaw_joint",
  "right_shoulder_yaw_joint",
)
_SHOULDER_PITCH_ROLL_JOINTS = (
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
)


def unloaded_arm_posture(
  env: ManagerBasedRlEnv,
  std: float = 0.25,
  pos_scale: float = 1.2,
  quad_scale: float = 3.0,
) -> torch.Tensor:
  """Hold unloaded arms near default hanging pose; release strictly when pulled.

  Combines a positive Gaussian reward with a bounded quadratic restoring pull so
  that gradients never saturate at large deviations and the policy cannot use an
  unloaded arm as a stiff counterweight rod.
  """
  term = settle(env)
  robot = env.scene["robot"]
  cache = getattr(env, "_settle_arm_joint_ids", None)
  if cache is None:
    left_ids = torch.tensor(
      [robot.joint_names.index(n) for n in _LEFT_ARM_JOINTS],
      device=env.device,
      dtype=torch.long,
    )
    right_ids = torch.tensor(
      [robot.joint_names.index(n) for n in _RIGHT_ARM_JOINTS],
      device=env.device,
      dtype=torch.long,
    )
    cache = (left_ids, right_ids)
    env._settle_arm_joint_ids = cache
  left_ids, right_ids = cache
  q_err = robot.data.joint_pos - robot.data.default_joint_pos
  left_err = q_err[:, left_ids].square().mean(dim=-1)
  right_err = q_err[:, right_ids].square().mean(dim=-1)
  offset_norm = term.offset.norm(dim=-1)
  left_loaded = (
    term.mask[:, 0] | term.mask[:, 2] | (offset_norm[:, 0] > 0.005) | (offset_norm[:, 2] > 0.005)
  )
  right_loaded = (
    term.mask[:, 1] | term.mask[:, 3] | (offset_norm[:, 1] > 0.005) | (offset_norm[:, 3] > 0.005)
  )
  left_score = pos_scale * torch.exp(-left_err / (std * std)) - quad_scale * left_err.clamp(max=1.0)
  right_score = pos_scale * torch.exp(-right_err / (std * std)) - quad_scale * right_err.clamp(max=1.0)
  return (~left_loaded).float() * left_score + (~right_loaded).float() * right_score


def arm_nullspace_regularization(
  env: ManagerBasedRlEnv,
  yaw_weight: float = 0.8,
  comfort_limit_rad: float = 0.55,
  comfort_weight: float = 1.5,
) -> torch.Tensor:
  """Constrain PT2's 4-DOF arm swivel nullspace & extreme pitch/roll excursion.

  - ``shoulder_yaw`` rotates coaxially along the upper arm and is unconstrained
    by 3D wrist position tracking; a mild zero-position penalty prevents wild
    elbow twisting without impeding 3D wrist compliance.
  - ``shoulder_pitch`` and ``shoulder_roll`` have zero penalty inside the normal
    compliance comfort zone ``|q - q_def| <= comfort_limit_rad`` and a soft
    quadratic restoring cost outside to suppress exaggerated arm raising/flaring.
  """
  robot = env.scene["robot"]
  cache = getattr(env, "_settle_arm_nullspace_ids", None)
  if cache is None:
    yaw_ids = torch.tensor(
      [robot.joint_names.index(n) for n in _SHOULDER_YAW_JOINTS],
      device=env.device,
      dtype=torch.long,
    )
    pr_ids = torch.tensor(
      [robot.joint_names.index(n) for n in _SHOULDER_PITCH_ROLL_JOINTS],
      device=env.device,
      dtype=torch.long,
    )
    cache = (yaw_ids, pr_ids)
    env._settle_arm_nullspace_ids = cache
  yaw_ids, pr_ids = cache
  q_err = robot.data.joint_pos - robot.data.default_joint_pos
  yaw_cost = yaw_weight * q_err[:, yaw_ids].square().clamp(max=4.0).sum(dim=-1)
  pr_excess = (q_err[:, pr_ids].abs() - comfort_limit_rad).clamp_min(0.0)
  comfort_cost = comfort_weight * pr_excess.square().clamp(max=2.0).sum(dim=-1)
  return yaw_cost + comfort_cost


def arm_joint_vel_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Damp rapid arm flailing across all 8 arm joints without blocking slow compliance."""
  robot = env.scene["robot"]
  arm_ids = getattr(env, "_settle_all_arm_joint_ids", None)
  if arm_ids is None:
    arm_ids = torch.tensor(
      [robot.joint_names.index(n) for n in (*_LEFT_ARM_JOINTS, *_RIGHT_ARM_JOINTS)],
      device=env.device,
      dtype=torch.long,
    )
    env._settle_all_arm_joint_ids = arm_ids
  return robot.data.joint_vel[:, arm_ids].square().sum(dim=-1)
