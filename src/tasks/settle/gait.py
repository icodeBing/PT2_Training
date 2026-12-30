"""Lower-body gait and per-joint variable posture shaping for PT2 SETTLE."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import mujoco
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from src.tasks.settle.command import SettleCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
SOLE_GEOMS = tuple(
  tuple(f"{side}_foot_collision_{i}" for i in range(7)) for side in ("left", "right")
)

# PT2 lower-body + waist posture tolerances (13 joints), leaving all 8 arm
# joints unconstrained for upper-body compliance.
PT2_LOWER_JOINT_PATTERN = r".*(waist|hip|knee|ankle).*"
PT2_STD_STANDING = {r".*": 0.05}
# Straight walking keeps hip_yaw (0.12) and waist_yaw (0.22) tight to prevent
# left-right leg whipping, while turning smoothly relaxes them to PT2_STD_TURNING.
PT2_STD_WALKING = {
  r".*hip_pitch.*": 0.40,
  r".*hip_roll.*": 0.15,
  r".*hip_yaw.*": 0.12,
  r".*knee.*": 0.45,
  r".*ankle_pitch.*": 0.20,
  r".*ankle_roll.*": 0.10,
  r".*waist_yaw.*": 0.22,
}
PT2_STD_TURNING = {
  **PT2_STD_WALKING,
  r".*hip_yaw.*": 0.28,
  r".*waist_yaw.*": 0.32,
}


def yaw_turn_progress(
  root_wz: torch.Tensor,
  target_wz: torch.Tensor,
  *,
  min_rate: float = 0.15,
  overspeed_start: float = 1.25,
) -> torch.Tensor:
  """Normalized turning progress in [0, 1] with decay above 1.25x target yaw rate."""
  ratio = (root_wz * target_wz) / target_wz.square().clamp_min(min_rate**2)
  ramp_up = ratio.clamp(0.0, 1.0)
  overspeed = (ratio - overspeed_start).clamp_min(0.0)
  return ramp_up * torch.exp(-2.0 * overspeed.square())


def sole_kinematics(
  centers: torch.Tensor,
  axes: torch.Tensor,
  sizes: torch.Tensor,
  foot_pos: torch.Tensor,
  foot_lin_vel: torch.Tensor,
  foot_ang_vel: torch.Tensor,
  ground_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Find the lowest capsule surface per foot and estimate horizontal velocity near it."""
  radius, half_length = sizes.unbind(-1)
  axis_z = axes[..., 2]
  bottom_z = centers[..., 2] - half_length * axis_z.abs() - radius
  sole_z = bottom_z.amin(-1)
  offset = -half_length * (axis_z / 0.05).clamp(-1.0, 1.0)
  lever = centers - foot_pos.unsqueeze(-2) + axes * offset.unsqueeze(-1)
  lever[..., 2] -= radius
  velocity = foot_lin_vel.unsqueeze(-2) + torch.cross(
    foot_ang_vel.unsqueeze(-2).expand_as(lever), lever, dim=-1
  )
  near_ground = (1.0 - (bottom_z - sole_z.unsqueeze(-1)) / 0.005).clamp(0.0, 1.0)
  speed_sq = velocity[..., :2].square().sum(-1)
  sole_speed = (
    (near_ground * speed_sq).sum(-1) / near_ground.sum(-1).clamp_min(1e-6)
  ).sqrt()
  return sole_z - ground_z, sole_speed


class GaitFeet:
  """Read PT2 foot capsule geometry, link velocity, and ground contact load."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.env = env
    self.robot = env.scene["robot"]
    self.sensor = env.scene["feet_ground_contact"]
    self.body_ids = [self.robot.body_names.index(name) for name in FEET]
    primary_names = getattr(self.sensor, "primary_names", None)
    if primary_names is None:
      primary_names = [
        slot.primary_name for slot in getattr(self.sensor, "_slots", ())
      ]
    primary_names = tuple(dict.fromkeys(primary_names))
    if not primary_names:
      # Fallback to robot body order matching FEET when slots do not expose names.
      primary_names = tuple(
        name for name in self.robot.body_names if name in FEET
      )
    self.sensor_ids = [primary_names.index(name) for name in FEET]
    local_ids = [
      [self.robot.geom_names.index(name) for name in foot] for foot in SOLE_GEOMS
    ]
    self.geom_ids = self.robot.indexing.geom_ids[
      torch.tensor(local_ids, device=env.device)
    ]
    model = env.sim.mj_model
    ids = self.geom_ids.cpu().numpy()
    if not (model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_CAPSULE).all():
      raise ValueError("PT2 gait requires capsule collision geoms for both feet.")
    self.geom_sizes = torch.as_tensor(
      model.geom_size[ids, :2], dtype=torch.float32, device=env.device
    )
    self.body_weight = float(model.body_mass.sum() * abs(model.opt.gravity[2]))

  def sample(
    self,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d, sim = self.robot.data, self.env.sim.data
    foot_velocity = d.body_link_lin_vel_w[:, self.body_ids]
    clearance, sole_speed = sole_kinematics(
      sim.geom_xpos[:, self.geom_ids],
      sim.geom_xmat[:, self.geom_ids][..., 2],
      self.geom_sizes,
      d.body_link_pos_w[:, self.body_ids],
      foot_velocity,
      d.body_link_ang_vel_w[:, self.body_ids],
      self.env.scene.env_origins[:, 2:3],
    )
    sensor = self.sensor.data
    normal_load = sensor.force[:, self.sensor_ids, 2].abs() / self.body_weight
    contact = sensor.current_contact_time[:, self.sensor_ids] > 0.0
    return clearance, sole_speed, normal_load, contact, foot_velocity


def resolve_joint_stds(
  joint_names: tuple[str, ...] | list[str], std_map: dict[str, float]
) -> tuple[list[int], list[float]]:
  ids, stds = [], []
  for i, name in enumerate(joint_names):
    if not re.match(PT2_LOWER_JOINT_PATTERN, name):
      continue
    matched = None
    for pattern, val in std_map.items():
      if re.match(pattern, name):
        matched = float(val)
        break
    if matched is None:
      raise ValueError(f"No posture std matched lower-body joint {name!r}")
    ids.append(i)
    stds.append(matched)
  return ids, stds


def variable_posture_reward(
  joint_pos: torch.Tensor,
  default_pos: torch.Tensor,
  target_speed: torch.Tensor,
  std_standing: torch.Tensor,
  std_walking: torch.Tensor,
  walking_threshold: float = 0.05,
  std_turning: torch.Tensor | None = None,
  target_yaw_rate: torch.Tensor | None = None,
) -> torch.Tensor:
  walking = (target_speed >= walking_threshold).to(joint_pos.dtype).reshape(-1, 1)
  if std_turning is not None and target_yaw_rate is not None:
    turning = ((target_yaw_rate.abs() - 0.10) / 0.10).clamp(0.0, 1.0).to(
      joint_pos.dtype
    ).reshape(-1, 1)
    std_move = std_walking * (1.0 - turning) + std_turning * turning
  else:
    std_move = std_walking
  std = std_standing * (1.0 - walking) + std_move * walking
  err_sq = (joint_pos - default_pos).square()
  return torch.exp(-(err_sq / std.square()).mean(dim=-1))


class LowerBodyVariablePosture:
  """Per-joint variable posture reward scoped to PT2 waist + legs (13 joints)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.term = cast(SettleCommand, env.command_manager.get_term("twist"))
    robot = env.scene["robot"]
    ids, walk_stds = resolve_joint_stds(robot.joint_names, PT2_STD_WALKING)
    _, turn_stds = resolve_joint_stds(robot.joint_names, PT2_STD_TURNING)
    _, stand_stds = resolve_joint_stds(robot.joint_names, PT2_STD_STANDING)
    self.joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
    self.std_standing = torch.tensor(
      stand_stds, device=env.device, dtype=torch.float32
    ).unsqueeze(0)
    self.std_walking = torch.tensor(
      walk_stds, device=env.device, dtype=torch.float32
    ).unsqueeze(0)
    self.std_turning = torch.tensor(
      turn_stds, device=env.device, dtype=torch.float32
    ).unsqueeze(0)

  def __call__(
    self, env: ManagerBasedRlEnv, walking_threshold: float = 0.05
  ) -> torch.Tensor:
    robot = env.scene["robot"]
    target_speed = self.term.effective_stepping_speed()
    return variable_posture_reward(
      robot.data.joint_pos[:, self.joint_ids],
      robot.data.default_joint_pos[:, self.joint_ids],
      target_speed,
      self.std_standing,
      self.std_walking,
      walking_threshold,
      std_turning=self.std_turning,
      target_yaw_rate=self.term.target_yaw_rate,
    )


def gait_terms(
  target: torch.Tensor,
  foot_velocity: torch.Tensor,
  clearance: torch.Tensor,
  sole_speed: torch.Tensor,
  contact: torch.Tensor,
  peak_heights: torch.Tensor,
  first_contact: torch.Tensor,
  command_threshold: float = 0.05,
  target_height: float = 0.06,
  last_air_time: torch.Tensor | None = None,
  air_time_min: float = 0.14,
  root_velocity: torch.Tensor | None = None,
) -> tuple[
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
]:
  """Omnidirectional gait shaping: continuous clearance, peak height, slip, and air-time."""
  target_speed = target.norm(dim=-1)
  active = (target_speed > command_threshold).to(clearance.dtype)
  height = clearance.clamp_min(0.0)

  # Dense per-frame penalty for low-clearance horizontal foot motion (anti-shuffling).
  vel_xy_norm = foot_velocity[..., :2].norm(dim=-1)
  clearance_cost = (
    (torch.abs(height - target_height) * vel_xy_norm).sum(dim=-1) * active
  )

  # Normalized touchdown peak height penalty (penalizes both shuffling and over-lifting).
  in_air = ~contact
  new_peaks = torch.where(in_air, torch.maximum(peak_heights, height), peak_heights)
  swing_err = new_peaks / target_height - 1.0
  swing_height_cost = (
    (swing_err.square().clamp_max(4.0) * first_contact.to(clearance.dtype)).sum(dim=-1)
    * active
  )
  next_peaks = torch.where(first_contact, torch.zeros_like(new_peaks), new_peaks)

  # Bidirectional touchdown air-time gating without a lower flat deadzone,
  # so even tiny steps (0.01s -> 0.05s -> 0.14s) receive a clean positive gradient.
  if root_velocity is not None:
    direction = target / target_speed.clamp_min(1e-6).unsqueeze(-1)
    root_fwd = (root_velocity * direction).sum(dim=-1)
    fwd_progress = (root_fwd / target_speed.clamp_min(command_threshold)).clamp(
      0.0, 1.0
    )
  else:
    fwd_progress = torch.ones_like(active)

  if last_air_time is not None:
    air_delta = (last_air_time - air_time_min).clamp(-air_time_min, 0.15) * first_contact.to(
      clearance.dtype
    )
    air_time = (
      air_delta.clamp_min(0.0).sum(dim=-1) * fwd_progress
      + air_delta.clamp_max(0.0).sum(dim=-1)
    ) * active
  else:
    air_time = torch.zeros_like(active)

  slip_cost = (sole_speed.square() * contact.to(clearance.dtype)).sum(dim=-1) * active
  return (
    -clearance_cost,
    -swing_height_cost,
    -slip_cost,
    air_time,
    new_peaks,
    next_peaks,
    active,
  )


class GaitReward:
  """dt-normalized omnidirectional gait bundle + physical gait diagnostics."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.term = cast(SettleCommand, env.command_manager.get_term("twist"))
    if cfg.params["target_height_m"] <= 0.0:
      raise ValueError("Gait target_height_m must be positive.")
    self.feet = GaitFeet(env)
    self.peak_heights = torch.zeros(
      env.num_envs, 2, device=env.device, dtype=torch.float32
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      self.peak_heights.zero_()
    else:
      self.peak_heights[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    *,
    clearance_weight: float = 20.0,
    swing_height_weight: float = 0.8,
    slip_weight: float = 4.0,
    air_time_weight: float = 2.0,
    single_support_weight: float = 1.5,
    double_stance_weight: float = 1.5,
    air_time_min_s: float = 0.14,
    target_height_m: float = 0.06,
    command_threshold_m_s: float = 0.05,
  ) -> torch.Tensor:
    target = self.term.body_velocity
    clearance, sole_speed, load, contact, foot_velocity = self.feet.sample()
    just_reset = env.episode_length_buf <= 1
    if just_reset.any():
      self.peak_heights[just_reset] = 0.0
    sensor = self.feet.sensor
    first_contact = sensor.compute_first_contact(env.step_dt)[:, self.feet.sensor_ids]
    last_air_time = sensor.data.last_air_time[:, self.feet.sensor_ids]
    root_vel = self.term.robot.data.root_link_lin_vel_w[:, :2]
    (
      clearance_r,
      swing_height_r,
      slip_r,
      air_time_r,
      peaks_at_step,
      next_peaks,
      active_f,
    ) = gait_terms(
      target,
      foot_velocity,
      clearance,
      sole_speed,
      contact,
      self.peak_heights,
      first_contact,
      command_threshold=command_threshold_m_s,
      target_height=target_height_m,
      last_air_time=last_air_time,
      air_time_min=air_time_min_s,
      root_velocity=root_vel,
    )
    self.peak_heights = next_peaks
    # Compensate scale_rewards_by_dt=True so single-frame touchdown events are not shrunk 50x.
    swing_height_rate = swing_height_r / env.step_dt
    air_time_rate = air_time_r / env.step_dt

    # Dense anti-dragging shaping: reward single-leg stance while moving forward,
    # and penalize dragging both feet on the ground when commanded to walk.
    target_speed = target.norm(dim=-1)
    direction = target / target_speed.clamp_min(1e-6).unsqueeze(-1)
    fwd_progress = (
      (root_vel * direction).sum(dim=-1) / target_speed.clamp_min(command_threshold_m_s)
    ).clamp(0.0, 1.0)
    num_contacts = contact.sum(dim=-1)
    single_support_r = (num_contacts == 1).to(clearance.dtype) * active_f * fwd_progress
    double_stance_cost = (
      (num_contacts == 2).to(clearance.dtype)
      * active_f
      * (sole_speed.mean(dim=-1) + 0.1)
    )

    total = (
      clearance_weight * clearance_r
      + swing_height_weight * swing_height_rate
      + slip_weight * slip_r
      + air_time_weight * air_time_rate
      + single_support_weight * single_support_r
      - double_stance_weight * double_stance_cost
    )

    active = active_f > 0.0
    moving_count = active.sum().clamp_min(1)
    support = ((load - 0.10) / 0.25).clamp(0.0, 1.0) * contact
    bearing = (support >= 0.5) & active.unsqueeze(-1)
    swinging = (~contact) & contact.flip(-1) & active.unsqueeze(-1)
    moving_td = first_contact & active.unsqueeze(-1)
    logs = env.extras["log"]
    logs["Gait/moving_loaded_slip_m_s"] = (
      sole_speed * bearing
    ).sum() / bearing.sum().clamp_min(1)
    logs["Gait/moving_swing_clearance_m"] = (
      clearance.clamp_min(0.0) * swinging
    ).sum() / swinging.sum().clamp_min(1)
    logs["Gait/moving_single_support_fraction"] = (
      (contact.sum(-1) == 1) & active
    ).sum() / moving_count
    logs["Gait/moving_touchdown_air_time_s"] = (
      last_air_time * moving_td
    ).sum() / moving_td.sum().clamp_min(1)
    logs["Gait/moving_peak_height_m"] = (
      peaks_at_step * moving_td
    ).sum() / moving_td.sum().clamp_min(1)
    return total


def feet_mode_symmetry(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Reward balanced left/right air-time and contact-time cadence while moving."""
  term = cast(SettleCommand, env.command_manager.get_term("twist"))
  moving = (term.body_velocity.norm(dim=-1) > command_threshold).float()
  sensor = env.scene[sensor_name]
  air = sensor.data.last_air_time
  contact = sensor.data.last_contact_time
  air_diff = (air[:, 0] - air[:, 1]).abs()
  contact_diff = (contact[:, 0] - contact[:, 1]).abs()
  return moving * torch.exp(-2.0 * (air_diff + contact_diff))


def foot_distance_penalty(
  env: ManagerBasedRlEnv,
  min_distance: float = 0.17,
  min_lateral_distance: float = 0.19,
  max_lateral_distance: float = 0.25,
  lateral_quad_scale: float = 0.03,
  quad_weight: float = 0.15,
  moving_threshold: float = 0.05,
) -> torch.Tensor:
  """Keep foot spacing inside a hip-width corridor [min_lateral, max_lateral].

  PT2 hip width is 0.198 m and each foot sole is ~0.10 m wide:
  - Below 0.19 m causes catwalk / scissor stepping and inner-shoe grazing.
    Combining linear L1 with a normalized quadratic term ((deficit / 0.03)^2)
    delivers enough gradient at 15-16 cm to prevent inward hip-roll adduction.
  - Above 0.25 m produces an A-frame straddle ("splayed legs") during pure
    turn-in-place pivoting where no forward stride naturally constrains stance width.
  """
  robot = env.scene["robot"]
  foot_ids = [robot.body_names.index(name) for name in FEET]
  pos_w = robot.data.body_link_pos_w[:, foot_ids]
  rel_w = pos_w[:, 0] - pos_w[:, 1]
  rel_b = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), rel_w)
  euclid_dist = rel_b[:, :2].norm(dim=-1)
  lateral_gap = rel_b[:, 1]
  euclid_deficit = (min_distance - euclid_dist).clamp_min(0.0)
  lateral_deficit = (min_lateral_distance - lateral_gap).clamp_min(0.0)
  lateral_excess = (lateral_gap - max_lateral_distance).clamp_min(0.0)
  quad_scale = max(float(lateral_quad_scale), 1e-3)
  deficit_quad = (lateral_deficit / quad_scale).square().clamp(max=4.0)
  excess_quad = (lateral_excess / quad_scale).square().clamp(max=4.0)
  if hasattr(env, "extras") and isinstance(env.extras.get("log"), dict):
    logs = env.extras["log"]
    logs["Settle/foot_lateral_gap_m"] = lateral_gap.mean()
    cmd_mgr = getattr(env, "command_manager", None)
    if cmd_mgr is not None:
      term = cast(SettleCommand, cmd_mgr.get_term("twist"))
      moving = term.effective_stepping_speed() >= moving_threshold
      if moving.any():
        logs["Settle/moving_foot_lateral_gap_m"] = lateral_gap[moving].mean()
      if (
        hasattr(term, "body_velocity")
        and hasattr(term, "command")
        and hasattr(term, "target_yaw_rate")
      ):
        speed = term.body_velocity.norm(dim=-1)
        forward_straight = (
          (speed > 0.10)
          & (term.command[:, 0] > 0.85 * speed)
          & (term.target_yaw_rate.abs() < 0.20)
        )
        if forward_straight.any():
          logs["Settle/forward_foot_lateral_gap_m"] = lateral_gap[
            forward_straight
          ].mean()
          logs["Settle/forward_foot_narrow_17cm_frac"] = (
            lateral_gap[forward_straight] < 0.17
          ).float().mean()
  return (
    lateral_deficit
    + lateral_excess
    + quad_weight * (deficit_quad + excess_quad)
    + euclid_deficit
  )


class BackwardLanding:
  """Per-foot contact state in left/right order. Force history is newest first."""

  def __init__(self, num_envs: int, device: str, physics_dt: float, decimation: int):
    self.decimation = decimation
    # Count physics ticks to avoid rounding 30/100/220 ms at boundaries.
    self.min_swing = round(0.100 / physics_dt)
    self.min_gap = round(0.030 / physics_dt)
    self.window = round(0.220 / physics_dt)
    self.impact_window = round(0.040 / physics_dt)
    self.air = torch.zeros((num_envs, 2), device=device, dtype=torch.long)
    self.age = torch.full_like(self.air, self.window)
    self.peak = torch.zeros_like(self.air, dtype=torch.float32)
    self.bounced = torch.zeros_like(self.air, dtype=torch.bool)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.air[ids] = 0
    self.age[ids] = self.window
    self.peak[ids] = 0
    self.bounced[ids] = False

  def update(self, force_z, body_weight, height, phase, backward, logs):
    """Return swing weight, rebound cost and once-per-landing impact cost."""
    # Account for all 8 physics samples, including contacts between policy ticks.
    # Require >=10% body weight (~21 N on PT2) so light 1-15 N toe grazes at
    # swing initiation do not falsely trigger the 220 ms backward lift lockout.
    force = force_z.abs()
    loaded = force >= (0.10 * body_weight)
    hit = loaded.any(-1)
    trailing = loaded.int().argmax(-1)
    bw = force.amax(-1) / body_weight
    back = backward[:, None]
    # Ignore contact chatter and do not re-arm on the second strike.
    self.age = self.age + self.decimation
    touchdown = back & (self.age >= self.window) & (self.air >= self.min_swing) & hit
    self.air = torch.where(hit, trailing, self.air + self.decimation)
    self.age = torch.where(touchdown, 0, self.age)
    self.age = torch.where(back, self.age, self.window)
    recent = self.age < self.window

    # Charge only the increase in peak excess over the first 40 ms.
    prev = torch.where(touchdown, 0.0, self.peak)
    self.peak = torch.where(self.age < self.impact_window, torch.maximum(prev, bw), prev)
    impact = ((self.peak - 3.5).clamp(0, 3).square()
              - (prev - 3.5).clamp(0, 3).square())

    # At least 30 ms unloaded and >3 mm clear. Saturate at 15 mm.
    rebound = recent & (self.air >= self.min_gap) & (height > 0.003)
    cost = rebound * ((height - 0.003) / 0.012).clamp(0, 1)
    self.bounced = self.bounced & ~touchdown
    event = rebound & ~self.bounced
    self.bounced = self.bounced | event

    # In clock-free mode (phase is None), suppress swing lift reward during the
    # post-touchdown lockout window (~recent) so backward steps cannot farm
    # clearance by rebounding right after landing.
    if phase is None:
      gate = torch.where(back, (~recent).to(height.dtype), 1.0)
    else:
      # Complement of the 60% stance schedule. Left swing is centered at
      # 0.25 and right swing at 0.75. Fade around each edge over 0.05 cycles.
      left = (phase - 0.25).abs()
      left = torch.minimum(left, 1.0 - left)
      distance = torch.stack((left, 0.5 - left), dim=1)
      gate = ((0.225 - distance) / 0.05).clamp(0, 1)
      gate = torch.where(back, gate * (~recent), 1.0)

    # Sum each event only once. Ratio of summed bounces / touchdowns gives
    # the rebound fraction, including when a landing spans rollout boundaries.
    for k, side in enumerate(("left", "right")):
      logs[f"Backward/touchdowns_{side}"] = touchdown[:, k].float().sum()
      logs[f"Backward/rebounds_{side}"] = event[:, k].float().sum()
    logs["Backward/impact_excess_sq_sum"] = impact.sum()
    logs["Backward/active_fraction"] = backward.float().mean()
    return gate, cost.sum(-1), impact.sum(-1)


def touchdown_rebound(env: ManagerBasedRlEnv) -> torch.Tensor:
  swing = env.reward_manager.get_term_cfg("swing_clearance").func
  return swing.landing_terms(env)[1]


def landing_impact(env: ManagerBasedRlEnv) -> torch.Tensor:
  swing = env.reward_manager.get_term_cfg("swing_clearance").func
  return swing.landing_terms(env)[2]


class SwingClearanceReward:
  """Shared foot sample and touchdown history for all SETTLE gait rewards."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.term = cast(SettleCommand, env.command_manager.get_term("twist"))
    target = cfg.params.get("target_height_m", 0.045)
    if not 0 < target < cfg.params.get("max_height_m", 0.075):
      raise ValueError("Require 0 < target_height_m < max_height_m.")
    self.feet = GaitFeet(env)
    self.landing = BackwardLanding(
      env.num_envs, env.device, env.physics_dt, env.cfg.decimation
    )
    self._landing_step = -1
    self.peak_heights = torch.zeros(env.num_envs, 2, device=env.device, dtype=torch.float32)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.landing.reset(env_ids)
    self._landing_step = -1
    if env_ids is None:
      self.peak_heights.zero_()
    else:
      self.peak_heights[env_ids] = 0.0

  def landing_terms(self, env: ManagerBasedRlEnv):
    # All reward terms share a single update regardless of evaluation order.
    if self._landing_step != env.common_step_counter:
      self._sample = self.feet.sample()
      clearance, _, _, contact, _ = self._sample
      sensor, ids = self.feet.sensor, self.feet.sensor_ids
      self.first_contact = sensor.compute_first_contact(env.step_dt)[:, ids]
      self.last_air_time = sensor.data.last_air_time[:, ids]
      self.peaks_at_step = torch.where(
        contact, self.peak_heights, torch.maximum(self.peak_heights, clearance)
      )
      self.peak_heights.copy_(torch.where(self.first_contact, 0.0, self.peaks_at_step))
      hist = sensor.data.force_history
      if hist is None or hist.shape[2] < self.landing.decimation:
        raise RuntimeError("SETTLE needs one policy step of foot force history")
      phase = self.term.gait_phase if self.term.cfg.gait_phase is not None else None
      self._landing_terms = self.landing.update(
        hist[:, self.feet.sensor_ids, : self.landing.decimation, 2],
        self.feet.body_weight,
        self._sample[0],
        phase,
        self.term.backward_mode,
        env.extras["log"],
      )
      self._landing_step = env.common_step_counter
    return self._landing_terms

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    *,
    target_height_m: float = 0.045,
    max_height_m: float = 0.075,
    command_threshold_m_s: float = 0.05,
  ) -> torch.Tensor:
    target = self.term.body_velocity
    target_speed = target.norm(dim=-1)
    translating = target_speed > command_threshold_m_s
    active = self.term.effective_stepping_speed() > command_threshold_m_s
    swing_gate, _, _ = self.landing_terms(env)
    clearance, sole_speed, load, contact, _ = self._sample
    height = clearance.clamp_min(0.0)
    swinging = (~contact) & contact.flip(-1) & active.unsqueeze(-1)
    lift_score = (height / target_height_m).clamp(0.0, 1.0)
    # Above the soft ceiling, stop rewarding increasingly high kicks.
    lift_score -= ((height - max_height_m) / target_height_m).clamp(0, 2).square()
    # Gate by translational progress when walking, or yaw-rate progress when turning in place.
    root_vel = self.term.robot.data.root_link_lin_vel_w[:, :2]
    direction = target / target_speed.clamp_min(1e-6).unsqueeze(-1)
    fwd_progress = (
      (root_vel * direction).sum(dim=-1) / target_speed.clamp_min(command_threshold_m_s)
    ).clamp(0.0, 1.0)
    target_wz = self.term.target_yaw_rate
    root_wz = self.term.robot.data.root_link_ang_vel_w[:, 2]
    yaw_progress = yaw_turn_progress(root_wz, target_wz)
    progress = torch.where(translating, fwd_progress, yaw_progress)
    reward = (lift_score * swing_gate * swinging.to(height.dtype)).sum(dim=-1) * progress

    # Log physical gait diagnostics to TensorBoard.
    moving_count = active.sum().clamp_min(1)
    support = ((load - 0.10) / 0.25).clamp(0.0, 1.0) * contact
    bearing = (support >= 0.5) & active.unsqueeze(-1)
    moving_td = self.first_contact & active.unsqueeze(-1)
    logs = env.extras["log"]
    logs["Gait/moving_loaded_slip_m_s"] = (
      sole_speed * bearing
    ).sum() / bearing.sum().clamp_min(1)
    logs["Gait/moving_swing_clearance_m"] = (
      height * swinging
    ).sum() / swinging.sum().clamp_min(1)
    logs["Gait/moving_single_support_fraction"] = (
      (contact.sum(-1) == 1) & active
    ).sum() / moving_count
    logs["Gait/moving_touchdown_air_time_s"] = (
      self.last_air_time * moving_td
    ).sum() / moving_td.sum().clamp_min(1)
    logs["Gait/moving_peak_height_m"] = (
      self.peaks_at_step * moving_td
    ).sum() / moving_td.sum().clamp_min(1)
    return reward


class StepQuality:
  """Compare consecutive landings during steady forward & backward pulls, without a clock."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    if cfg.params.get("min_peak_m", 0.030) <= 0:
      raise ValueError("min_peak_m must be positive.")
    self.term = cast(SettleCommand, env.command_manager.get_term("twist"))
    self.dt = env.step_dt
    self.steady_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.last_mask = torch.zeros_like(self.term.mask)
    self.last_backward = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.reference = torch.zeros_like(self.term.body_velocity)
    self.last_side = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=env.device)
    self.last_step = torch.zeros(env.num_envs, 3, device=env.device)
    self.age = torch.zeros_like(self.steady_steps)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.steady_steps[ids] = 0
    self.last_side[ids] = False
    self.age[ids] = 0
    self.last_step[ids] = 0.0
    self.reference[ids] = 0.0
    self.last_mask[ids] = False
    self.last_backward[ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    *,
    min_speed_m_s: float = 0.15,
    max_yaw_rate_rad_s: float = 0.50,
    min_alignment_cos: float = 0.90,
    settle_s: float = 0.3,
    min_peak_m: float = 0.030,
    low_peak_weight: float = 0.40,
    peak_symmetry_weight: float = 0.12,
    length_symmetry_weight: float = 0.16,
    air_symmetry_weight: float = 0.06,
    max_step_length_m: float = 0.30,
    long_step_weight: float = 0.25,
    short_step_weight: float = 0.25,
  ) -> torch.Tensor:
    swing = env.reward_manager.get_term_cfg("swing_clearance").func
    swing.landing_terms(env)
    term = self.term
    target = term.body_velocity
    speed = target.norm(dim=-1)
    # Gate by steady straight forward OR straight backward motion (both need
    # >=30 mm lift, alternating sides, and left-right symmetry). Switching
    # forward <-> backward starts a fresh pair.
    straight = (
      (speed > min_speed_m_s)
      & (term.command[:, 0].abs() > min_alignment_cos * speed)
      & (term.target_yaw_rate.abs() < max_yaw_rate_rad_s)
      & ~term.rc_active
      & (term.follow_force.norm(dim=-1) > 0)
    )
    changed = (
      (term.mask != self.last_mask).any(-1)
      | (term.backward_mode != self.last_backward)
      | ((target - self.reference).norm(dim=-1) > 0.06)
      | (self.steady_steps == 0)
    )
    self.reference.copy_(torch.where(changed[:, None], target, self.reference))
    self.last_mask.copy_(term.mask)
    self.last_backward.copy_(term.backward_mode)
    self.steady_steps.copy_(
      torch.where(straight, torch.where(changed, 1, self.steady_steps + 1), 0)
    )
    steady = self.steady_steps >= max(1, round(settle_s / self.dt))
    # Use the sensor's physics-rate air time. Short contact chatter is still
    # charged by clock_free_gait but cannot overwrite a paired landing.
    landed = swing.first_contact & (swing.last_air_time >= 0.08) & steady[:, None]
    single = landed.sum(-1) == 1
    self.age += 1
    self.last_side &= (steady & ~changed & (self.age <= round(1.0 / self.dt)))[:, None]
    pair = single & (landed & self.last_side.flip(-1)).any(-1)
    repeat = single & (landed & self.last_side).any(-1)

    ankles = term.robot.data.body_link_pos_w[:, swing.feet.body_ids, :2]
    direction = target / speed.clamp_min(1e-6)[:, None]
    distance = ((ankles[:, 0] - ankles[:, 1]) * direction).sum(-1)
    length = torch.where(landed[:, 0], distance, -distance)
    peaks = swing.peaks_at_step
    step = torch.stack(
      ((peaks * landed).sum(-1), length, (swing.last_air_time * landed).sum(-1)), dim=-1
    )
    dh, dl, air_gap = (step - self.last_step).abs().unbind(-1)

    # Capped Huber losses give a tolerance for natural sway and recovery.
    def excess(delta, tolerance, scale):
      x = ((delta - tolerance) / scale).clamp(0.0, 2.5)
      return torch.where(x < 1.0, 0.5 * x.square(), x - 0.5)

    low = (1.0 - peaks / min_peak_m).clamp(0, 1).square()
    cost = low_peak_weight * (low * landed).sum(-1)
    cost += single * long_step_weight * excess(length, max_step_length_m, 0.080)
    # Penalize stuck-phase limping where the landing foot stays strictly behind the
    # stance foot along travel direction (e.g., single-foot backward toe-tapping).
    cost += single * short_step_weight * excess(-length, 0.0, 0.080)
    cost += pair * (
      peak_symmetry_weight * excess(dh, 0.008, 0.020)
      + length_symmetry_weight * excess(dl, 0.030, 0.080)
      + air_symmetry_weight * excess(air_gap, 0.050, 0.120)
    )
    cost += repeat * length_symmetry_weight
    # Simultaneous landings have no well-defined side. Break the chain.
    self.last_side.copy_(
      torch.where(landed.any(-1, keepdim=True), landed & single[:, None], self.last_side)
    )
    self.last_step.copy_(torch.where(single[:, None], step, self.last_step))
    self.age.masked_fill_(single, 0)

    # Keep event counts outside extras["log"], which mjlab clears on any reset.
    # Sum by wrist condition on device, then divide once per training rollout.
    # Forward wrist groups remain comparable across runs; backward wrist steps
    # are tracked separately under Steps/backward_pull/*.
    left, right, upper_l, upper_r = term.mask.unbind(-1)
    wrist_only = ~(upper_l | upper_r)
    fwd = ~term.backward_mode
    groups = torch.stack(
      (
        (left & ~right) & fwd,
        (right & ~left) & fwd,
        (left & right) & fwd,
        (left | right) & term.backward_mode,
      ),
      dim=0,
    )
    counts = torch.stack(
      (
        pair,
        dh * pair,
        dl * pair,
        air_gap * pair,
        repeat,
        ((peaks < 0.020) & landed).sum(-1),
        landed[:, 0],
        landed[:, 1],
        *(peaks * landed).unbind(-1),
      ),
      dim=1,
    )
    env.extras["settle_steps"] = (groups & wrist_only).float() @ counts
    # RewardManager multiplies by dt. Settle these costs once per event.
    return cost / self.dt


def step_metrics(rollout: torch.Tensor) -> dict[str, float]:
  """Event-weighted wrist metrics. Omit undefined means when no step occurred."""
  metrics = {}
  group_names = ("left", "right", "both", "backward")[: len(rollout)]
  for hand, row in zip(group_names, rollout.tolist(), strict=True):
    pairs, dh, dl, air, repeats, low, nl, nr, hl, hr = row
    key = f"Steps/{hand}_pull/"
    metrics[key + "pairs"] = pairs
    metrics[key + "touchdowns"] = nl + nr
    metrics[key + "repeated_side"] = repeats
    if pairs:
      metrics[key + "peak_gap_mm"] = 1000 * dh / pairs
      metrics[key + "length_gap_mm"] = 1000 * dl / pairs
      metrics[key + "air_gap_ms"] = 1000 * air / pairs
    if nl + nr:
      metrics[key + "low_20mm_fraction"] = low / (nl + nr)
    if nl:
      metrics[key + "left_peak_mm"] = 1000 * hl / nl
    if nr:
      metrics[key + "right_peak_mm"] = 1000 * hr / nr
  return metrics


def clock_free_gait_terms(
  contact: torch.Tensor,
  sole_speed: torch.Tensor,
  first_contact: torch.Tensor,
  last_air_time: torch.Tensor,
  last_contact_time: torch.Tensor,
  active: torch.Tensor,
  progress: torch.Tensor,
  step_dt: float,
  *,
  peak_heights: torch.Tensor | None = None,
  min_peak_height_m: float = 0.035,
  single_support_weight: float = 0.7,
  air_time_weight: float = 1.0,
  short_air_weight: float = 1.5,
  long_air_weight: float = 2.5,
  double_stance_weight: float = 0.5,
  symmetry_weight: float = 0.8,
  stand_still_weight: float = 1.0,
  air_time_min_s: float = 0.16,
  air_time_max_s: float = 0.28,
  over_air_start_s: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Clock-free stepping & standing stability shaping without any phase oscillator.

  When active (translating or turning in place):
    - Rewards single-leg stance gated by forward/yaw progress.
    - Applies bidirectional dt-normalized touchdown air-time shaping: penalizes
      choppy micro-steps below ``air_time_min_s``, gates positive reward by actual
      swing peak clearance, and penalizes extreme lunging above ``over_air_start_s``.
    - Penalizes dragging both feet on the ground.
    - Rewards balanced left/right air-time and contact-time cadence.
  When inactive (standing below safe force threshold with no RC turn):
    - Rewards solid two-foot ground contact so PT2 plants cleanly without idle tapping.
  """
  dtype = sole_speed.dtype
  active_f = active.to(dtype)
  num_contacts = contact.sum(dim=-1)

  # 1. Single-leg stance during active stepping/turning.
  single_support = (num_contacts == 1).to(dtype) * progress

  # 2. Lift-gated bidirectional touchdown air-time.
  air_span = max(air_time_max_s - air_time_min_s, 0.05)
  air_delta = (last_air_time - air_time_min_s).clamp(
    -air_time_min_s, air_span
  ) * first_contact.to(dtype)
  if peak_heights is not None:
    lift_gate = (peak_heights / max(min_peak_height_m, 1e-3)).clamp(0.0, 1.0)
  else:
    lift_gate = torch.ones_like(air_delta)
  over_air = (last_air_time - over_air_start_s).clamp(0.0, 0.20) * first_contact.to(
    dtype
  )
  air_time_step = (
    air_time_weight * (air_delta.clamp_min(0.0) * lift_gate).sum(dim=-1) * progress
    + short_air_weight * air_delta.clamp_max(0.0).sum(dim=-1)
    - long_air_weight * over_air.sum(dim=-1)
  ) / max(float(step_dt), 1e-4)

  # 3. Anti-dragging double-stance penalty while commanded to step.
  double_stance_drag = (num_contacts == 2).to(dtype) * (sole_speed.mean(dim=-1) + 0.1)

  # 4. Left/right cadence symmetry while stepping.
  air_diff = (last_air_time[:, 0] - last_air_time[:, 1]).abs()
  contact_diff = (last_contact_time[:, 0] - last_contact_time[:, 1]).abs()
  cadence_sym = torch.exp(-2.5 * (air_diff + contact_diff))

  moving_reward = (
    single_support_weight * single_support
    + air_time_step
    - double_stance_weight * double_stance_drag
    + symmetry_weight * cadence_sym
  )

  # 5. Firm two-foot stance when standing still.
  standing_reward = stand_still_weight * (num_contacts == 2).to(dtype)

  total = active_f * moving_reward + (1.0 - active_f) * standing_reward
  return total, cadence_sym, (num_contacts == 2).to(dtype)


class ClockFreeGaitReward:
  """Spontaneous omnidirectional & turn-in-place gait reward (no gait_phase clock)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.term = cast(SettleCommand, env.command_manager.get_term("twist"))

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    *,
    single_support_weight: float = 0.7,
    air_time_weight: float = 1.0,
    short_air_weight: float = 1.5,
    long_air_weight: float = 2.5,
    double_stance_weight: float = 0.5,
    symmetry_weight: float = 0.8,
    stand_still_weight: float = 1.0,
    air_time_min_s: float = 0.16,
    over_air_start_s: float = 0.30,
    min_peak_height_m: float = 0.035,
    command_threshold_m_s: float = 0.05,
  ) -> torch.Tensor:
    target = self.term.body_velocity
    target_speed = target.norm(dim=-1)
    translating = target_speed > command_threshold_m_s
    active = self.term.effective_stepping_speed() > command_threshold_m_s

    swing = env.reward_manager.get_term_cfg("swing_clearance").func
    swing.landing_terms(env)
    _, sole_speed, _, contact, _ = swing._sample
    sensor = swing.feet.sensor
    last_contact_time = sensor.data.last_contact_time[:, swing.feet.sensor_ids]

    root_vel = self.term.robot.data.root_link_lin_vel_w[:, :2]
    direction = target / target_speed.clamp_min(1e-6).unsqueeze(-1)
    fwd_progress = (
      (root_vel * direction).sum(dim=-1) / target_speed.clamp_min(command_threshold_m_s)
    ).clamp(0.0, 1.0)
    target_wz = self.term.target_yaw_rate
    root_wz = self.term.robot.data.root_link_ang_vel_w[:, 2]
    yaw_progress = yaw_turn_progress(root_wz, target_wz)
    progress = torch.where(translating, fwd_progress, yaw_progress)

    total, cadence_sym, double_support = clock_free_gait_terms(
      contact=contact,
      sole_speed=sole_speed,
      first_contact=swing.first_contact,
      last_air_time=swing.last_air_time,
      last_contact_time=last_contact_time,
      active=active,
      progress=progress,
      step_dt=env.step_dt,
      peak_heights=swing.peaks_at_step,
      min_peak_height_m=min_peak_height_m,
      single_support_weight=single_support_weight,
      air_time_weight=air_time_weight,
      short_air_weight=short_air_weight,
      long_air_weight=long_air_weight,
      double_stance_weight=double_stance_weight,
      symmetry_weight=symmetry_weight,
      stand_still_weight=stand_still_weight,
      air_time_min_s=air_time_min_s,
      over_air_start_s=over_air_start_s,
    )

    logs = env.extras["log"]
    if active.any():
      logs["Gait/moving_double_stance_fraction"] = double_support[active].mean()
      logs["Gait/cadence_symmetry"] = cadence_sym[active].mean()
    standing = ~active
    if standing.any():
      logs["Gait/stand_double_support_fraction"] = double_support[standing].mean()
    return total
