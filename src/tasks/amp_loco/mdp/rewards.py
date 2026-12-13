from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_apply_inverse, 
  yaw_quat, 
  quat_apply,
  wrap_to_pi,
)
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)
from src.tasks.velocity.mdp.velocity_command import commanded_gait_targets

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _reorder_contact_primaries(
  value: torch.Tensor,
  sensor: ContactSensor,
  ordered_names: tuple[str, str],
) -> torch.Tensor:
  """Reorder a contact tensor to an explicit primary-name order."""
  primary_names = getattr(sensor, "primary_names", None)
  if primary_names is None:
    # mjlab releases before the public property expose the same order through
    # the internal sensor slots.
    primary_names = [
      slot.primary_name for slot in getattr(sensor, "_slots", ())
    ]
  primary_names = tuple(dict.fromkeys(primary_names))
  if len(ordered_names) != 2 or len(set(ordered_names)) != 2:
    raise ValueError("Contact ordering requires two distinct primary names.")
  missing = [name for name in ordered_names if name not in primary_names]
  if missing:
    raise ValueError(
      f"Contact sensor is missing ordered primaries {missing}; "
      f"available primaries are {primary_names}."
    )
  if value.ndim < 2:
    raise ValueError("Contact tensor must have a primary/contact dimension.")

  num_primaries = len(primary_names)
  if value.shape[1] % num_primaries != 0:
    raise ValueError(
      f"Contact dimension {value.shape[1]} is not divisible by "
      f"{num_primaries} sensor primaries."
    )
  num_slots = value.shape[1] // num_primaries
  ordered_primary_indices = [
    primary_names.index(name) for name in ordered_names
  ]
  slot_offsets = torch.arange(num_slots, device=value.device)
  indices = torch.cat(
    [
      torch.full_like(slot_offsets, primary_index) * num_slots + slot_offsets
      for primary_index in ordered_primary_indices
    ]
  )
  return value.index_select(1, indices)


def _get_gait_phase_term(env: ManagerBasedRlEnv, command_name: str):
  command_term = env.command_manager.get_term(command_name)
  if getattr(command_term.cfg, "gait_phase", None) is None:
    raise ValueError(
      f"Command '{command_name}' does not have an adaptive gait phase enabled."
    )
  return command_term


def gait_phase_contact_schedule(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  release_weight: float = 0.15,
  foot_names: tuple[str, str] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
  ),
) -> torch.Tensor:
  """Penalize foot contact states that disagree with the adaptive phase."""
  command_term = _get_gait_phase_term(env, command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  swing_weights = command_term.gait_phase_swing_weights
  desired_air = torch.clamp(
    (swing_weights - release_weight) / max(1.0 - release_weight, 1e-6),
    min=0.0,
    max=1.0,
  )
  actual_air = _reorder_contact_primaries(
    (sensor.data.found == 0).float(),
    sensor,
    foot_names,
  )
  error = torch.mean(torch.square(actual_air - desired_air), dim=1)
  return error * command_term.gait_phase_active.float()


def _circular_distance(phase: torch.Tensor, center: float) -> torch.Tensor:
  """Return the shortest absolute distance between phase samples and a center."""
  return torch.abs(torch.remainder(phase - center + 0.5, 1.0) - 0.5)


def gait_phase_contact_schedule_speed_adaptive(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  walk_duty_factor: float,
  run_duty_factor: float,
  run_start_speed: float,
  run_full_speed: float,
  transition_width: float = 0.025,
  reward_margin: float = 0.10,
  activity_timeout: float = 1.0,
  foot_names: tuple[str, str] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
  ),
) -> torch.Tensor:
  """Reward correct foot contact timing without prescribing swing shape.

  Stance windows are centered on phase ``0.75`` for the left foot and ``0.25``
  for the right foot, giving left/right swing centers at ``0.25`` and ``0.75``.
  Contact duty narrows with speed, so walking can have double support while
  running can have a flight phase.  The transition around each window edge is
  soft and down-weighted, leaving the actual knee and foot trajectory to AMP.
  """
  if not 0.0 < walk_duty_factor <= 1.0 or not 0.0 < run_duty_factor <= 1.0:
    raise ValueError("Gait contact duty factors must be in (0, 1].")
  if run_start_speed < 0.0 or run_full_speed <= run_start_speed:
    raise ValueError(
      "run_full_speed must be greater than non-negative run_start_speed."
    )
  if transition_width <= 0.0:
    raise ValueError("Contact schedule transition_width must be positive.")
  if not 0.0 < reward_margin <= 1.0:
    raise ValueError("Contact reward_margin must be in (0, 1].")
  if activity_timeout <= 0.0:
    raise ValueError("Contact activity_timeout must be positive.")

  command_term = _get_gait_phase_term(env, command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  if sensor.data.found.shape[1] != 2:
    raise ValueError("Phase contact schedule requires two ordered feet.")

  phase_cfg = command_term.cfg.gait_phase
  _, gait_speed, _, _ = commanded_gait_targets(
    command_term.command,
    phase_cfg.cadence_offset,
    phase_cfg.cadence_slope,
    phase_cfg.cadence_range,
    phase_cfg.turning_radius,
  )
  run_blend = torch.clamp(
    (gait_speed - run_start_speed) / (run_full_speed - run_start_speed),
    min=0.0,
    max=1.0,
  )
  duty = walk_duty_factor + (run_duty_factor - walk_duty_factor) * run_blend
  half_stance_width = 0.5 * duty
  phase = command_term.gait_phase

  left_stance_distance = _circular_distance(phase, center=0.75)
  right_stance_distance = _circular_distance(phase, center=0.25)
  desired_contact = torch.stack(
    (
      torch.sigmoid(
        (half_stance_width - left_stance_distance) / transition_width
      ),
      torch.sigmoid(
        (half_stance_width - right_stance_distance) / transition_width
      ),
    ),
    dim=1,
  )
  # The target is intentionally ambiguous exactly at a window edge.  Only
  # confident contact/air expectations contribute to the timing cost.
  confidence = torch.clamp(2.0 * torch.abs(desired_contact - 0.5), 0.0, 1.0)
  actual_contact = _reorder_contact_primaries(
    (sensor.data.found > 0).float(),
    sensor,
    foot_names,
  )
  per_foot_cost = torch.square(actual_contact - desired_contact) * confidence
  cost = torch.mean(per_foot_cost, dim=1)
  active = command_term.gait_phase_active.float()

  current_air_time = sensor.data.current_air_time
  if current_air_time is None:
    raise RuntimeError(
      "Phase contact reward requires track_air_time=True on the foot sensor."
    )
  current_air_time = _reorder_contact_primaries(
    current_air_time,
    sensor,
    foot_names,
  )
  activity_timer = getattr(env, "_gait_phase_activity_timer", None)
  if (
    not isinstance(activity_timer, torch.Tensor)
    or activity_timer.shape != active.shape
  ):
    activity_timer = torch.zeros_like(active)
  episode_length = getattr(env, "episode_length_buf", None)
  if isinstance(episode_length, torch.Tensor):
    activity_timer = torch.where(
      episode_length <= 1,
      torch.zeros_like(activity_timer),
      activity_timer,
    )
  swing_now = torch.any(current_air_time > 0.0, dim=1)
  step_dt = float(getattr(env, "step_dt", 0.02))
  activity_timer = torch.where(
    swing_now,
    torch.full_like(activity_timer, activity_timeout),
    torch.relu(activity_timer - step_dt),
  )
  env._gait_phase_activity_timer = activity_timer.detach()
  activity_gate = (activity_timer > 0.0).float()
  active_count = torch.clamp(torch.sum(active), min=1.0)

  def masked_mean(value: torch.Tensor) -> torch.Tensor:
    return torch.sum(value * active) / active_count

  phase_angle = 2.0 * torch.pi * phase
  target_cadence = getattr(
    command_term,
    "gait_phase_target_cadence",
    torch.zeros_like(phase),
  )
  logs = env.extras["log"]
  logs["Metrics/gait/active_ratio"] = active.mean()
  logs["Metrics/gait/swing_activity_gate"] = activity_gate.mean()
  logs["Metrics/gait/contact_schedule_error"] = masked_mean(cost)
  logs["Metrics/gait/contact_schedule_error_left"] = masked_mean(
    per_foot_cost[:, 0]
  )
  logs["Metrics/gait/contact_schedule_error_right"] = masked_mean(
    per_foot_cost[:, 1]
  )
  logs["Metrics/gait/contact_duty_target"] = masked_mean(duty)
  logs["Metrics/gait/contact_actual_left"] = masked_mean(actual_contact[:, 0])
  logs["Metrics/gait/contact_actual_right"] = masked_mean(actual_contact[:, 1])
  logs["Metrics/gait/contact_target_left"] = masked_mean(desired_contact[:, 0])
  logs["Metrics/gait/contact_target_right"] = masked_mean(desired_contact[:, 1])
  logs["Metrics/gait/phase_sin"] = masked_mean(torch.sin(phase_angle))
  logs["Metrics/gait/phase_cos"] = masked_mean(torch.cos(phase_angle))
  logs["Metrics/gait/cadence_target"] = masked_mean(target_cadence)
  reward = torch.relu(reward_margin - cost) / reward_margin
  reward = reward * active * activity_gate
  return reward


def gait_phase_swing_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  height_range: tuple[float, float],
  height_speed_max: float,
  height_scale: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize insufficient swing-foot clearance at the commanded phase."""
  command_term = _get_gait_phase_term(env, command_name)
  command = command_term.command
  _, gait_speed, _, _ = commanded_gait_targets(
    command,
    command_term.cfg.gait_phase.cadence_offset,
    command_term.cfg.gait_phase.cadence_slope,
    command_term.cfg.gait_phase.cadence_range,
    command_term.cfg.gait_phase.turning_radius,
  )
  speed_fraction = torch.clamp(gait_speed / max(height_speed_max, 1e-6), 0.0, 1.0)
  target_height = height_range[0] + (height_range[1] - height_range[0]) * speed_fraction
  asset: Entity = env.scene[asset_cfg.name]
  foot_height = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
  under_error = torch.relu(target_height.unsqueeze(1) - foot_height)
  swing_weights = command_term.gait_phase_swing_weights
  cost = torch.sum(torch.square(under_error / max(height_scale, 1e-6)) * swing_weights, dim=1)
  return cost * command_term.gait_phase_active.float()


def gait_phase_foot_position(
  env: ManagerBasedRlEnv,
  command_name: str,
  position_std: float,
  max_step_length: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize phase-conditioned fore-aft foot placement error."""
  if not isinstance(asset_cfg.site_ids, list) or len(asset_cfg.site_ids) != 2:
    raise ValueError("Phase foot placement requires two ordered foot sites.")
  command_term = _get_gait_phase_term(env, command_name)
  phase_cfg = command_term.cfg.gait_phase
  command = command_term.command
  _, _, cadence, _ = commanded_gait_targets(
    command,
    phase_cfg.cadence_offset,
    phase_cfg.cadence_slope,
    phase_cfg.cadence_range,
    phase_cfg.turning_radius,
  )
  asset: Entity = env.scene[asset_cfg.name]
  foot_offset_w = asset.data.site_pos_w[:, asset_cfg.site_ids] - asset.data.root_link_pos_w.unsqueeze(1)
  root_yaw = yaw_quat(asset.data.root_link_quat_w).unsqueeze(1).expand(-1, 2, -1)
  foot_pos_b = quat_apply_inverse(root_yaw, foot_offset_w)
  actual_difference_x = foot_pos_b[:, 0, 0] - foot_pos_b[:, 1, 0]
  target_step_length = torch.clamp(command[:, 0] / cadence, -max_step_length, max_step_length)
  target_difference_x = -target_step_length * torch.cos(2.0 * torch.pi * command_term.gait_phase)
  error = actual_difference_x - target_difference_x
  cost = 1.0 - torch.exp(-torch.square(error / max(position_std, 1e-6)))
  return cost * command_term.gait_phase_active.float()


def command_gait_period(
  command: torch.Tensor,
  slow_period: float = 1.2,
  fast_period: float = 1.0,
  min_speed: float = 0.3,
  max_speed: float = 1.5,
  backward_period: float = 1.2,
) -> torch.Tensor:
  """Return command-dependent gait period in seconds."""
  speed = torch.linalg.norm(command[:, :2], dim=-1)
  fraction = torch.clamp((speed - min_speed) / (max_speed - min_speed), 0.0, 1.0)
  period = slow_period + (fast_period - slow_period) * fraction
  return torch.where(command[:, 0] < 0.0, torch.full_like(period, backward_period), period)


class command_dependent_feet_gait:
  """Contact reward with an internal phase clock driven by velocity commands."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    del cfg
    self._phase = torch.zeros(env.num_envs, device=env.device)
    self._active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    offset: tuple[float, float] = (0.0, 0.5),
    threshold: float = 0.56,
    command_name: str = "twist",
    sensor_name: str = "feet_ground_contact",
    slow_period: float = 1.2,
    fast_period: float = 1.0,
    min_speed: float = 0.3,
    max_speed: float = 1.5,
    backward_period: float = 1.2,
    in_place_turn_linear_threshold: float = 0.08,
    in_place_turn_yaw_threshold: float = 0.1,
  ) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time
    if contact_time is None:
      raise RuntimeError("command_dependent_feet_gait requires track_air_time=True.")
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    speed = torch.linalg.norm(command[:, :2], dim=-1)
    in_place_turn = (speed <= in_place_turn_linear_threshold) & (
      torch.abs(command[:, 2]) > in_place_turn_yaw_threshold
    )
    active = (speed >= min_speed) & ~in_place_turn
    period = command_gait_period(
      command, slow_period, fast_period, min_speed, max_speed, backward_period
    )
    # On a stand-to-walk transition, choose whichever half-cycle agrees with
    # the measured contacts.  This avoids imposing a fixed first-leg lift.
    starting = active & ~self._active
    if torch.any(starting):
      actual_contact = contact_time > 0.0
      phase_zero = torch.tensor([0.0, 0.5], device=env.device, dtype=self._phase.dtype)
      phase_half = torch.tensor([0.5, 0.0], device=env.device, dtype=self._phase.dtype)
      mismatch_zero = (actual_contact != (phase_zero < threshold)).sum(dim=1)
      mismatch_half = (actual_contact != (phase_half < threshold)).sum(dim=1)
      aligned_phase = torch.where(mismatch_zero <= mismatch_half, 0.0, 0.5)
      self._phase = torch.where(starting, aligned_phase, self._phase)
    self._phase = torch.where(
      active, (self._phase + env.step_dt / period) % 1.0, torch.zeros_like(self._phase)
    ).detach()
    self._active = active.detach()
    offsets = torch.as_tensor(offset, device=env.device, dtype=self._phase.dtype).view(1, -1)
    desired_contact = ((self._phase[:, None] + offsets) % 1.0) < threshold
    reward = (desired_contact == (contact_time > 0.0)).float().mean(dim=1)
    return reward * active.float()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    indices = slice(None) if env_ids is None else env_ids
    self._phase[indices] = 0.0
    self._active[indices] = False


def _huber_l1(value: torch.Tensor, delta: float) -> torch.Tensor:
  """Return a smooth non-negative Huber penalty for non-negative errors."""
  if delta <= 0.0:
    raise ValueError("huber_delta must be positive.")
  quadratic = torch.minimum(value, torch.full_like(value, delta))
  linear = value - quadratic
  return 0.5 * quadratic.square() + delta * linear


def _piecewise_linear(
  x: torch.Tensor,
  x_points: tuple[float, ...],
  y_points: tuple[float, ...],
) -> torch.Tensor:
  """Interpolate a scalar lookup table on the command device."""
  if len(x_points) != len(y_points) or len(x_points) < 2:
    raise ValueError("Interpolation points must have equal length >= 2.")
  xs = torch.as_tensor(x_points, device=x.device, dtype=x.dtype)
  ys = torch.as_tensor(y_points, device=x.device, dtype=x.dtype)
  result = torch.where(x <= xs[0], ys[0], ys[-1])
  for index in range(len(x_points) - 1):
    x0, x1 = xs[index], xs[index + 1]
    ratio = torch.clamp((x - x0) / torch.clamp(x1 - x0, min=1.0e-6), 0.0, 1.0)
    value = ys[index] + (ys[index + 1] - ys[index]) * ratio
    result = torch.where((x >= x0) & (x < x1), value, result)
  return result


def _pure_forward_command_mask(
  env: ManagerBasedRlEnv,
  command_name: str,
  min_forward_speed: float,
  max_abs_lateral_speed: float,
  max_abs_yaw_rate: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Select commands for which a straight forward gait is meaningful."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  active = (
    (command[:, 0] >= min_forward_speed)
    & (torch.abs(command[:, 1]) <= max_abs_lateral_speed)
    & (torch.abs(command[:, 2]) <= max_abs_yaw_rate)
  )
  return command, active


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  mask_value = mask.to(dtype=value.dtype)
  return torch.sum(value * mask_value) / torch.sum(mask_value).clamp_min(1.0)


def _continuous_active_time(
  env: ManagerBasedRlEnv,
  active: torch.Tensor,
  state_name: str,
) -> torch.Tensor:
  """Track uninterrupted time for a command mask, resetting on transitions."""
  elapsed = getattr(env, state_name, None)
  if not isinstance(elapsed, torch.Tensor) or elapsed.shape != active.shape:
    elapsed = torch.zeros_like(active, dtype=torch.float32)
  reset = env.episode_length_buf <= 1
  elapsed = torch.where(
    active & ~reset,
    elapsed + env.step_dt,
    torch.zeros_like(elapsed),
  )
  setattr(env, state_name, elapsed.detach())
  return elapsed


def _forward_gait_inputs(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  min_forward_speed: float,
  max_abs_lateral_speed: float,
  max_abs_yaw_rate: float,
  warmup_seconds: float,
  active_time_state: str,
) -> tuple[ContactSensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  if warmup_seconds < 0.0:
    raise ValueError("warmup_seconds must be non-negative.")
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.last_air_time is None or sensor.data.last_contact_time is None:
    raise RuntimeError(
      f"Sensor '{sensor_name}' must enable track_air_time=True for gait rewards."
    )
  if sensor.data.last_air_time.shape[1] != 2:
    raise ValueError("Forward gait rewards require exactly two ordered feet.")
  _, active = _pure_forward_command_mask(
    env,
    command_name,
    min_forward_speed,
    max_abs_lateral_speed,
    max_abs_yaw_rate,
  )
  active_time = _continuous_active_time(
    env,
    active,
    active_time_state,
  )
  mature = active_time >= warmup_seconds
  return sensor, active, active_time, mature


def forward_gait_cycle_period_target_huber_l1(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  speed_points: tuple[float, ...],
  target_period_points: tuple[float, ...],
  period_soft_range: float,
  huber_delta: float = 1.0,
  min_forward_speed: float = 0.25,
  max_abs_lateral_speed: float = 0.05,
  max_abs_yaw_rate: float = 0.10,
  warmup_seconds: float = 1.0,
  min_segment_time: float = 0.08,
) -> torch.Tensor:
  """Penalize each foot's completed period away from a command target."""
  if period_soft_range <= 0.0 or min_segment_time < 0.0:
    raise ValueError("period_soft_range must be positive and min_segment_time non-negative.")
  sensor, active, _, mature = _forward_gait_inputs(
    env,
    sensor_name,
    command_name,
    min_forward_speed,
    max_abs_lateral_speed,
    max_abs_yaw_rate,
    warmup_seconds,
    f"_amp_forward_gait_period_active_time_{sensor_name}",
  )
  command = env.command_manager.get_command(command_name)
  assert command is not None
  last_air_time = sensor.data.last_air_time
  last_contact_time = sensor.data.last_contact_time
  assert last_air_time is not None and last_contact_time is not None
  cycle_period = last_air_time + last_contact_time
  valid_period = (last_air_time >= min_segment_time) & (last_contact_time >= min_segment_time)
  first_contact = sensor.compute_first_contact(dt=env.step_dt)
  event_mask = first_contact & valid_period & active[:, None] & mature[:, None]
  target_period = _piecewise_linear(command[:, 0], speed_points, target_period_points)
  period_error = torch.abs(cycle_period - target_period[:, None])
  event_cost = _huber_l1(period_error / period_soft_range, huber_delta)
  env.extras["log"]["Metrics/feet/forward_gait_active_ratio"] = torch.mean(
    (active & mature).float()
  )
  env.extras["log"]["Metrics/feet/forward_gait_target_period_s"] = _masked_mean(
    target_period, active & mature
  )
  env.extras["log"]["Metrics/feet/forward_gait_period_error_s"] = _masked_mean(
    torch.mean(period_error, dim=1), active & mature
  )
  for foot_index in range(2):
    foot_mask = event_mask[:, foot_index]
    env.extras["log"][f"Metrics/feet/forward_cycle_period_foot{foot_index}_s"] = _masked_mean(
      cycle_period[:, foot_index], foot_mask
    )
    env.extras["log"][f"Metrics/feet/forward_cycle_frequency_foot{foot_index}_hz"] = _masked_mean(
      torch.reciprocal(cycle_period[:, foot_index].clamp_min(1.0e-6)), foot_mask
    )
  return torch.sum(event_cost * event_mask.float(), dim=1)


def forward_gait_cycle_period_symmetry_huber_l1(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  period_soft_range: float,
  huber_delta: float = 1.0,
  min_forward_speed: float = 0.25,
  max_abs_lateral_speed: float = 0.05,
  max_abs_yaw_rate: float = 0.10,
  warmup_seconds: float = 1.0,
  min_segment_time: float = 0.08,
) -> torch.Tensor:
  """Penalize unequal completed periods for the two feet."""
  if period_soft_range <= 0.0 or min_segment_time < 0.0:
    raise ValueError("period_soft_range must be positive and min_segment_time non-negative.")
  sensor, active, _, mature = _forward_gait_inputs(
    env,
    sensor_name,
    command_name,
    min_forward_speed,
    max_abs_lateral_speed,
    max_abs_yaw_rate,
    warmup_seconds,
    f"_amp_forward_gait_symmetry_active_time_{sensor_name}",
  )
  last_air_time = sensor.data.last_air_time
  last_contact_time = sensor.data.last_contact_time
  assert last_air_time is not None and last_contact_time is not None
  cycle_period = last_air_time + last_contact_time
  valid = torch.all(
    (last_air_time >= min_segment_time) & (last_contact_time >= min_segment_time),
    dim=1,
  )
  landing_event = torch.any(sensor.compute_first_contact(dt=env.step_dt), dim=1)
  event_mask = active & mature & valid & landing_event
  asymmetry = torch.abs(cycle_period[:, 0] - cycle_period[:, 1])
  cost = _huber_l1(asymmetry / period_soft_range, huber_delta) * event_mask.float()
  env.extras["log"]["Metrics/feet/forward_cycle_period_asymmetry_s"] = _masked_mean(
    asymmetry, event_mask
  )
  return cost


def forward_feet_air_time_symmetry_huber_l1(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  air_time_soft_range: float,
  huber_delta: float = 1.0,
  minimum_command: float = 0.08,
  warmup_seconds: float = 1.0,
  min_air_time: float = 0.08,
) -> torch.Tensor:
  """Penalize unequal completed swing durations for every moving command."""
  if air_time_soft_range <= 0.0 or minimum_command < 0.0 or min_air_time < 0.0:
    raise ValueError(
      "air_time_soft_range must be positive, minimum_command non-negative, "
      "and min_air_time non-negative."
    )
  sensor: ContactSensor = env.scene[sensor_name]
  last_air_time = sensor.data.last_air_time
  if last_air_time is None:
    raise RuntimeError(
      f"Sensor '{sensor_name}' must enable track_air_time=True for gait rewards."
    )
  if last_air_time.shape[1] != 2:
    raise ValueError("Air-time symmetry requires exactly two ordered feet.")
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  active = (torch.linalg.vector_norm(command[:, :2], dim=1) > minimum_command) | (
    torch.abs(command[:, 2]) > minimum_command
  )
  active_time = _continuous_active_time(
    env,
    active,
    f"_amp_air_time_symmetry_active_time_{sensor_name}",
  )
  mature = active_time >= warmup_seconds
  first_contact = sensor.compute_first_contact(dt=env.step_dt)
  valid = torch.all(last_air_time >= min_air_time, dim=1)
  landing_event = torch.any(first_contact, dim=1)
  event_mask = active & mature & valid & landing_event
  asymmetry = torch.abs(last_air_time[:, 0] - last_air_time[:, 1])
  cost = _huber_l1(asymmetry / air_time_soft_range, huber_delta) * event_mask.float()
  env.extras["log"]["Metrics/feet/air_time_asymmetry_s"] = _masked_mean(
    asymmetry, event_mask
  )
  return cost


def forward_gait_alternating_phase_huber_l1(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  speed_points: tuple[float, ...],
  target_period_points: tuple[float, ...],
  phase_soft_range: float,
  huber_delta: float = 1.0,
  min_forward_speed: float = 0.25,
  max_abs_lateral_speed: float = 0.05,
  max_abs_yaw_rate: float = 0.10,
  warmup_seconds: float = 1.0,
  min_segment_time: float = 0.08,
) -> torch.Tensor:
  """Penalize non-alternating landings and half-cycle timing errors."""
  if phase_soft_range <= 0.0 or min_segment_time < 0.0:
    raise ValueError("phase_soft_range must be positive and min_segment_time non-negative.")
  sensor, active, _, mature = _forward_gait_inputs(
    env,
    sensor_name,
    command_name,
    min_forward_speed,
    max_abs_lateral_speed,
    max_abs_yaw_rate,
    warmup_seconds,
    f"_amp_forward_gait_phase_active_time_{sensor_name}",
  )
  first_contact = sensor.compute_first_contact(dt=env.step_dt)
  single_contact = first_contact & (
    torch.sum(first_contact, dim=1, keepdim=True) == 1
  )
  step = env.episode_length_buf.to(dtype=torch.float32)
  step_state_name = f"_amp_forward_gait_phase_last_steps_{sensor_name}"
  foot_state_name = f"_amp_forward_gait_phase_last_foot_{sensor_name}"
  last_steps = getattr(env, step_state_name, None)
  last_foot = getattr(env, foot_state_name, None)
  expected_shape = (env.num_envs, 2)
  if not isinstance(last_steps, torch.Tensor) or tuple(last_steps.shape) != expected_shape:
    last_steps = torch.full(expected_shape, -1.0, device=step.device, dtype=step.dtype)
  if not isinstance(last_foot, torch.Tensor) or tuple(last_foot.shape) != (env.num_envs,):
    last_foot = torch.full_like(step, -1.0)
  reset = env.episode_length_buf <= 1
  clear_history = reset | ~active
  last_steps = torch.where(
    clear_history[:, None], torch.full_like(last_steps, -1.0), last_steps
  )
  last_foot = torch.where(clear_history, torch.full_like(last_foot, -1.0), last_foot)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  target_period = _piecewise_linear(command[:, 0], speed_points, target_period_points)
  other_steps = torch.stack((last_steps[:, 1], last_steps[:, 0]), dim=1)
  valid_other = other_steps >= 0.0
  interval = (step[:, None] - other_steps) * env.step_dt
  valid_phase_interval = valid_other & (interval >= min_segment_time)
  phase_error = torch.abs(interval - 0.5 * target_period[:, None])
  phase_event = single_contact & valid_phase_interval & active[:, None] & mature[:, None]
  phase_cost = _huber_l1(phase_error / phase_soft_range, huber_delta)
  foot_ids = torch.arange(2, device=step.device, dtype=step.dtype)[None, :]
  same_foot_event = single_contact & (last_foot[:, None] == foot_ids) & active[:, None] & mature[:, None]
  cost = torch.sum(phase_cost * phase_event.float(), dim=1)
  cost += torch.sum(same_foot_event.float(), dim=1)
  update = single_contact & active[:, None]
  last_steps = torch.where(update, step[:, None], last_steps)
  current_foot = torch.where(single_contact[:, 0], torch.zeros_like(last_foot), last_foot)
  current_foot = torch.where(single_contact[:, 1], torch.ones_like(last_foot), current_foot)
  last_foot = torch.where(torch.any(update, dim=1), current_foot, last_foot)
  setattr(env, step_state_name, last_steps.detach())
  setattr(env, foot_state_name, last_foot.detach())
  phase_event_any = torch.any(phase_event, dim=1)
  env.extras["log"]["Metrics/feet/forward_phase_error_s"] = _masked_mean(
    torch.min(phase_error, dim=1).values, phase_event_any
  )
  env.extras["log"]["Metrics/feet/forward_phase_same_foot_ratio"] = _masked_mean(
    torch.sum(same_foot_event.float(), dim=1),
    torch.any(single_contact, dim=1) & active & mature,
  )
  return cost


def forward_feet_contact_duty_balance_l2(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  window_seconds: float = 1.20,
  min_forward_speed: float = 0.25,
  max_abs_lateral_speed: float = 0.05,
  max_abs_yaw_rate: float = 0.10,
  warmup_seconds: float = 1.0,
) -> torch.Tensor:
  """Penalize unequal exponentially smoothed contact duty between feet."""
  if window_seconds <= 0.0:
    raise ValueError("window_seconds must be positive.")
  sensor: ContactSensor = env.scene[sensor_name]
  is_contact = sensor.data.current_contact_time
  if is_contact is None:
    raise RuntimeError(
      f"Sensor '{sensor_name}' must enable track_air_time for duty balance."
    )
  is_contact = (is_contact > 0.0).to(dtype=torch.float32)
  if is_contact.shape[1] != 2:
    raise ValueError("Forward gait duty balance requires exactly two ordered feet.")
  _, active = _pure_forward_command_mask(
    env,
    command_name,
    min_forward_speed,
    max_abs_lateral_speed,
    max_abs_yaw_rate,
  )
  active_time = _continuous_active_time(
    env,
    active,
    f"_amp_forward_contact_duty_active_time_{sensor_name}",
  )
  reset_or_inactive = (env.episode_length_buf <= 1) | ~active
  alpha = min(env.step_dt / window_seconds, 1.0)
  state_name = f"_amp_forward_contact_duty_{sensor_name}"
  duty = getattr(env, state_name, None)
  if not isinstance(duty, torch.Tensor) or duty.shape != is_contact.shape:
    duty = is_contact.clone()
  else:
    duty = torch.where(
      reset_or_inactive[:, None],
      is_contact,
      (1.0 - alpha) * duty + alpha * is_contact,
    )
  setattr(env, state_name, duty.detach())
  mature = active & (active_time >= warmup_seconds)
  duty_difference = torch.abs(duty[:, 0] - duty[:, 1])
  cost = torch.square(duty_difference) * mature.float()
  env.extras["log"]["Metrics/feet/forward_contact_duty_foot0"] = _masked_mean(
    duty[:, 0], active
  )
  env.extras["log"]["Metrics/feet/forward_contact_duty_foot1"] = _masked_mean(
    duty[:, 1], active
  )
  env.extras["log"]["Metrics/feet/forward_contact_duty_imbalance"] = _masked_mean(
    duty_difference, mature
  )
  return cost


# Keep the shorter name used in the configuration notes as a compatibility alias.
forward_gait_period_target_huber_l1 = forward_gait_cycle_period_target_huber_l1
forward_gait_period_symmetry_huber_l1 = forward_gait_cycle_period_symmetry_huber_l1
forward_contact_duty_balance_l2 = forward_feet_contact_duty_balance_l2


def _get_delay_env_mask(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """Get environments currently in a delayed-reset state.

  The fixed mask covers ordinary delayed terminations.  Runtime masks are used
  by disturbances such as the airborne exercise, where the reward must switch
  before a termination signal is emitted.
  """
  tm = env.termination_manager
  delay_env_mask = getattr(tm, "_delay_env_mask", None)
  delay_counters = getattr(tm, "_delay_counters", None)
  runtime_mask = getattr(tm, "_runtime_delay_env_mask", None)
  if not isinstance(runtime_mask, torch.Tensor):
    runtime_mask = getattr(env, "_delay_reward_mask", None)
  if isinstance(runtime_mask, torch.Tensor):
    runtime_mask = runtime_mask.to(device=env.device, dtype=torch.bool)
  else:
    runtime_mask = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  if isinstance(delay_env_mask, torch.Tensor) and isinstance(delay_counters, torch.Tensor):
    return (delay_env_mask & (delay_counters > 0)) | runtime_mask
  if runtime_mask.any():
    return runtime_mask
  return None


def _apply_delay_env_reward_scaling(
  env: ManagerBasedRlEnv,
  reward: torch.Tensor,
  mask_delay: bool,
  delay_env_rew_ratio: float,
) -> torch.Tensor:
  if not mask_delay:
    return reward

  delay_env_mask = _get_delay_env_mask(env)
  if delay_env_mask is None:
    return reward

  scaled_reward = reward * delay_env_rew_ratio
  return torch.where(delay_env_mask, scaled_reward, reward)


def _apply_delay_env_reward_mask_only(
  env: ManagerBasedRlEnv,
  reward: torch.Tensor,
  mask_delay: bool,
  delay_env_rew_ratio: float,
) -> torch.Tensor:
  if not mask_delay:
    return torch.zeros_like(reward)

  delay_env_mask = _get_delay_env_mask(env)
  if delay_env_mask is None:
    return torch.zeros_like(reward)

  scaled_reward = reward * delay_env_rew_ratio
  masked_reward = torch.where(delay_env_mask, scaled_reward, torch.zeros_like(reward))
  return masked_reward

def track_anchor_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward for tracking the commanded anchor linear velocity.

  The commanded z velocity is assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  command_xyz_b = torch.cat((command[:, :2], torch.zeros_like(command[:, :1])), dim=-1)
  command_xyz_w = quat_apply(
    yaw_quat(asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]),
    command_xyz_b,
  )
  lin_vel_error = torch.sum(torch.square(command_xyz_w[:,:3] - asset.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :3]), dim=1)
  reward = torch.exp(-lin_vel_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)


def track_anchor_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  anchor_ang_vel_w = asset.data.body_link_ang_vel_w[:, anchor_cfg.body_ids[0]]
  anchor_ang_z_vel_w = anchor_ang_vel_w[:, 2]
  command_ang_vel_w = command[:, 2]
  ang_vel_z_error = torch.square(command_ang_vel_w - anchor_ang_z_vel_w)

  anchor_ang_vel_b =  quat_apply_inverse(
    asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]],
    anchor_ang_vel_w,
  )
  ang_vel_xy_error = torch.sum(torch.square(anchor_ang_vel_b[:, :2]), dim=-1)

  total_error = ang_vel_z_error + ang_vel_xy_error

  reward = torch.exp(-total_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)


def track_anchor_linear_velocity_xy(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Track only the anchor's horizontal x/y linear velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  command_xyz_w = quat_apply(
    yaw_quat(asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]),
    torch.cat((command[:, :2], torch.zeros_like(command[:, :1])), dim=-1),
  )
  anchor_xy_w = asset.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :2]
  reward = torch.exp(
    -torch.sum(torch.square(command_xyz_w[:, :2] - anchor_xy_w), dim=1) / std**2
  )
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)


def track_anchor_angular_velocity_z(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Track only the anchor's yaw (z) angular velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  anchor_wz = asset.data.body_link_ang_vel_w[:, anchor_cfg.body_ids[0], 2]
  reward = torch.exp(-torch.square(command[:, 2] - anchor_wz) / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)


def feet_air_time(
  env: ManagerBasedRlEnv,
  command_name: str,
  vel_threshold: float,
  sensor_name: str,
  forward_only: bool = False,
  maximum_forward_speed: float = 0.8,
  pure_command_zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Reward single-support foot air/contact time while locomoting.

  This mirrors the InstinctMJ G1 Parkour reward: the shorter of the two
  single-support mode times is rewarded, while standing or double support is
  ignored and near-zero commands receive no reward.
  """
  contact_sensor: ContactSensor = env.scene[sensor_name]
  air_time = contact_sensor.data.current_air_time
  contact_time = contact_sensor.data.current_contact_time
  in_contact = contact_time > 0.0
  in_mode_time = torch.where(in_contact, contact_time, air_time)
  single_stance = torch.sum(in_contact.int(), dim=1) == 1
  reward = torch.min(
    torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1
  )[0]

  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  active_command = torch.logical_or(
    torch.norm(command[:, :2], dim=1) > vel_threshold,
    torch.abs(command[:, 2]) > vel_threshold,
  )
  if forward_only:
    active_command &= _walk_style_mask(
      env,
      command_name,
      minimum_command=vel_threshold,
      maximum_forward_speed=maximum_forward_speed,
      include_turning=False,
      pure_command_zero_threshold=pure_command_zero_threshold,
    )
  return reward * active_command


def feet_contact_air_time_ratio(
  env: ManagerBasedRlEnv,
  contact_air_ratio: float = 0.5,
  command_name: str = "twist",
  vel_threshold: float = 0.1,
  sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
  """Reward the desired ratio of single-support contact time to swing time.

  During single support, the contact sensor reports the elapsed time of the
  contacting foot and the elapsed air time of the swinging foot.  The default
  ``contact_air_ratio=0.5`` therefore encourages a 1:2 contact-to-air gait.
  """
  if contact_air_ratio <= 0.0:
    raise ValueError("contact_air_ratio must be positive")

  contact_sensor: ContactSensor = env.scene[sensor_name]
  contact_time = contact_sensor.data.current_contact_time
  air_time = contact_sensor.data.current_air_time
  if contact_time is None or air_time is None:
    raise RuntimeError(
      "feet_contact_air_time_ratio requires track_air_time=True."
    )

  in_contact = contact_time > 0.0
  single_support = torch.sum(in_contact.int(), dim=1) == 1
  stance_time = torch.sum(torch.where(in_contact, contact_time, 0.0), dim=1)
  swing_time = torch.sum(torch.where(~in_contact, air_time, 0.0), dim=1)

  # Keep the denominator well-conditioned immediately after touchdown/liftoff.
  denominator = torch.clamp(
    contact_air_ratio * swing_time, min=env.step_dt
  )
  ratio_error = torch.abs(stance_time - contact_air_ratio * swing_time) / denominator
  reward = torch.exp(-ratio_error) * single_support.float()

  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  active_command = torch.logical_or(
    torch.norm(command[:, :2], dim=1) > vel_threshold,
    torch.abs(command[:, 2]) > vel_threshold,
  )
  return reward * active_command.float()


def _walk_style_mask(
  env: ManagerBasedRlEnv,
  command_name: str,
  minimum_command: float,
  maximum_forward_speed: float,
  include_turning: bool,
  pure_command_zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Select moving forward or mixed commands for walking foot shaping.

  The Droid command term exposes an explicit command mode.  The local
  velocity command does not, so pure lateral and pure yaw modes are inferred
  from the command components when that attribute is unavailable.
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  get_term = getattr(env.command_manager, "get_term", None)
  term = get_term(command_name) if callable(get_term) else None
  command_mode = getattr(term, "command_mode", None)
  magnitude = torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(
    command[:, 2]
  )

  if command_mode is not None:
    # Droid's mode values are intentionally not imported: this keeps this
    # reward compatible with both command implementations.
    mixed = (command_mode == 3) & (command[:, 0] <= maximum_forward_speed)
    turning = command_mode == 1
    walk = mixed | (turning if include_turning else torch.zeros_like(turning))
  else:
    pure_turn = (
      (torch.abs(command[:, 2]) > pure_command_zero_threshold)
      & (torch.abs(command[:, 0]) < pure_command_zero_threshold)
      & (torch.abs(command[:, 1]) < pure_command_zero_threshold)
    )
    pure_lateral = (
      (torch.abs(command[:, 1]) > pure_command_zero_threshold)
      & (torch.abs(command[:, 0]) < pure_command_zero_threshold)
      & (torch.abs(command[:, 2]) < pure_command_zero_threshold)
    )
    mixed = ~pure_lateral & ~pure_turn & (command[:, 0] <= maximum_forward_speed)
    walk = mixed | (pure_turn if include_turning else torch.zeros_like(pure_turn))

  return walk & (magnitude > minimum_command)


def walk_swing_foot_clearance(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  feet_cfg: SceneEntityCfg,
  contact_height: float,
  target_clearance: float,
  minimum_air_time: float = 0.16,
  maximum_air_time: float = 0.36,
  minimum_support_time: float = 0.04,
  command_name: str = "twist",
  minimum_command: float = 0.1,
  maximum_forward_speed: float = 0.8,
  include_turning: bool = True,
) -> torch.Tensor:
  """Penalize supported swing feet that remain below the target clearance."""
  if target_clearance <= 0.0:
    raise ValueError("target_clearance must be positive.")
  if maximum_air_time <= minimum_air_time:
    raise ValueError("maximum_air_time must exceed minimum_air_time.")
  asset: Entity = env.scene[feet_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.current_air_time is not None
  assert sensor.data.current_contact_time is not None
  foot_height = asset.data.body_link_pos_w[:, feet_cfg.body_ids, 2]
  clearance_deficit = torch.relu(
    target_clearance - (foot_height - contact_height)
  ) / target_clearance
  clearance_deficit = torch.clamp(clearance_deficit, max=1.0)
  air_time = sensor.data.current_air_time
  contact_time = sensor.data.current_contact_time
  swing = (air_time > minimum_air_time) & (air_time < maximum_air_time)
  support = torch.flip(contact_time, dims=(1,))
  supported_swing = swing & (support > minimum_support_time)
  gait_mask = _walk_style_mask(
    env,
    command_name,
    minimum_command,
    maximum_forward_speed,
    include_turning,
  )
  return (
    torch.mean(torch.square(clearance_deficit) * supported_swing.float(), dim=1)
    * gait_mask.float()
  )


def walk_air_time_tracking(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  target_air_time: float,
  std: float,
  minimum_support_time: float = 0.04,
  command_name: str = "twist",
  minimum_command: float = 0.1,
  maximum_forward_speed: float = 0.8,
  include_turning: bool = True,
) -> torch.Tensor:
  """Penalize walk-style landings outside the target swing duration."""
  if std <= 0.0:
    raise ValueError("std must be positive.")
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.last_air_time is not None
  assert sensor.data.current_contact_time is not None
  first_contact = sensor.compute_first_contact(env.step_dt)
  error = torch.clamp(
    torch.abs(sensor.data.last_air_time - target_air_time) / std,
    max=1.0,
  )
  support = torch.flip(sensor.data.current_contact_time, dims=(1,))
  supported_landing = first_contact & (support > minimum_support_time)
  gait_mask = _walk_style_mask(
    env,
    command_name,
    minimum_command,
    maximum_forward_speed,
    include_turning,
  )
  return (
    torch.sum(torch.square(error) * supported_landing.float(), dim=1)
    * gait_mask.float()
  )


def touchdown_foot_velocity(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  feet_cfg: SceneEntityCfg,
  velocity_deadband: float,
  maximum_velocity: float,
  command_name: str = "twist",
  minimum_command: float = 0.1,
  maximum_forward_speed: float = 0.8,
  include_turning: bool = True,
) -> torch.Tensor:
  """Penalize excessive horizontal foot speed on touchdown."""
  if maximum_velocity <= velocity_deadband:
    raise ValueError("maximum_velocity must exceed velocity_deadband.")
  asset: Entity = env.scene[feet_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  first_contact = sensor.compute_first_contact(env.step_dt).float()
  speed = torch.linalg.vector_norm(
    asset.data.body_link_lin_vel_w[:, feet_cfg.body_ids, :2], dim=-1
  )
  excess = torch.clamp(
    torch.relu(speed - velocity_deadband),
    max=maximum_velocity - velocity_deadband,
  )
  gait_mask = _walk_style_mask(
    env,
    command_name,
    minimum_command,
    maximum_forward_speed,
    include_turning,
  )
  return (
    torch.sum(torch.square(excess) * first_contact, dim=1)
    * gait_mask.float()
  )


def _turn_lateral_command_mask(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  pure_command_zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Select pure yaw and pure lateral commands for turn gait rewards."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  pure_turn = (
    (torch.abs(command[:, 2]) > command_threshold)
    & (torch.abs(command[:, 0]) < pure_command_zero_threshold)
    & (torch.abs(command[:, 1]) < pure_command_zero_threshold)
  )
  pure_lateral = (
    (torch.abs(command[:, 1]) > command_threshold)
    & (torch.abs(command[:, 0]) < pure_command_zero_threshold)
    & (torch.abs(command[:, 2]) < pure_command_zero_threshold)
  )
  return pure_turn | pure_lateral


def turn_lateral_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  minimum_air_time: float,
  full_reward_air_time: float,
  minimum_support_time: float = 0.04,
  command_name: str = "twist",
  command_threshold: float = 0.3,
  pure_command_zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Reward alternating single-support landings during turn/lateral commands."""
  if full_reward_air_time <= minimum_air_time:
    raise ValueError("full_reward_air_time must exceed minimum_air_time.")
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.last_air_time is None or sensor.data.current_contact_time is None:
    raise RuntimeError("turn_lateral_air_time requires track_air_time=True.")
  first_contact = sensor.compute_first_contact(env.step_dt)
  support = torch.flip(sensor.data.current_contact_time, dims=(1,))
  valid_landing = first_contact & (support > minimum_support_time)
  progress = (
    sensor.data.last_air_time - minimum_air_time
  ) / (full_reward_air_time - minimum_air_time)
  progress = torch.clamp(progress, min=0.0, max=1.0)
  reward = torch.sum(progress * valid_landing.float(), dim=1)
  return reward * _turn_lateral_command_mask(
    env, command_name, command_threshold, pure_command_zero_threshold
  ).float()


def turn_lateral_contact_pattern(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  minimum_contact_time: float = 0.02,
  command_name: str = "twist",
  command_threshold: float = 0.3,
  pure_command_zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Reward exactly one supporting foot during turn/lateral commands."""
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.current_contact_time is None:
    raise RuntimeError("turn_lateral_contact_pattern requires track_air_time=True.")
  contact = sensor.data.current_contact_time > minimum_contact_time
  single_support = contact.sum(dim=1) == 1
  return single_support.float() * _turn_lateral_command_mask(
    env, command_name, command_threshold, pure_command_zero_threshold
  ).float()


def turn_lateral_air_time_dense(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  turn_air_time_threshold: float,
  lateral_air_time_threshold: float,
  minimum_contact_time: float = 0.02,
  command_name: str = "twist",
  command_threshold: float = 0.3,
  pure_command_zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Dense swing-foot air-time reward for pure turn/lateral commands."""
  if turn_air_time_threshold <= 0.0 or lateral_air_time_threshold <= 0.0:
    raise ValueError("Air-time thresholds must be positive.")
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.current_contact_time is None or sensor.data.current_air_time is None:
    raise RuntimeError("turn_lateral_air_time_dense requires track_air_time=True.")
  contact = sensor.data.current_contact_time > minimum_contact_time
  single_support = contact.sum(dim=1) == 1
  swing_air_time = torch.where(
    contact,
    torch.zeros_like(sensor.data.current_air_time),
    sensor.data.current_air_time,
  )
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  is_turn = (
    (torch.abs(command[:, 2]) > command_threshold)
    & (torch.abs(command[:, 0]) < pure_command_zero_threshold)
    & (torch.abs(command[:, 1]) < pure_command_zero_threshold)
  )
  threshold = torch.where(
    is_turn,
    torch.full_like(swing_air_time[:, 0], turn_air_time_threshold),
    torch.full_like(swing_air_time[:, 0], lateral_air_time_threshold),
  )
  within_target = swing_air_time <= threshold.unsqueeze(1)
  dense_reward = (
    swing_air_time / threshold.unsqueeze(1) * within_target.float()
  ).sum(dim=1)
  valid = single_support & _turn_lateral_command_mask(
    env, command_name, command_threshold, pure_command_zero_threshold
  )
  return dense_reward * valid.float()


def body_roll_pitch_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize roll and pitch tilt for the selected bodies, without penalizing yaw."""
  asset: Entity = env.scene[asset_cfg.name]
  body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  num_envs, num_bodies = body_quat_w.shape[:2]
  gravity_w = asset.data.gravity_vec_w.repeat_interleave(num_bodies, dim=0)
  projected_gravity_b = quat_apply_inverse(
    body_quat_w.reshape(-1, 4),
    gravity_w,
  ).reshape(num_envs, num_bodies, 3)
  return torch.sum(torch.square(projected_gravity_b[..., :2]), dim=(1, 2))


def body_roll_orientation_penalty(
  env: ManagerBasedRlEnv,
  std: float = 0.12,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded penalty for roll of the selected body, without penalizing yaw.

  The robot convention is x-forward/y-left/z-up.  Therefore the y component
  of gravity expressed in the body frame is the roll error (up to the sign),
  while the z-axis/yaw orientation does not enter this term.  Gravity is
  normalized so ``std`` is in radians rather than m/s^2.
  """
  if std <= 0.0:
    raise ValueError("std must be positive")
  asset: Entity = env.scene[asset_cfg.name]
  quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids[0]]
  gravity_w = asset.data.gravity_vec_w
  gravity_w = gravity_w / torch.linalg.vector_norm(gravity_w).clamp_min(1e-6)
  gravity_b = quat_apply_inverse(quat_w, gravity_w)
  roll_error = gravity_b[:, 1]
  return 1.0 - torch.exp(-torch.square(roll_error) / (std * std))


def body_roll_ang_vel_penalty(
  env: ManagerBasedRlEnv,
  std: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded penalty for angular velocity about the body x (roll) axis."""
  if std <= 0.0:
    raise ValueError("std must be positive")
  asset: Entity = env.scene[asset_cfg.name]
  body_id = asset_cfg.body_ids[0]
  ang_vel_w = asset.data.body_link_ang_vel_w[:, body_id]
  ang_vel_b = quat_apply_inverse(
    asset.data.body_link_quat_w[:, body_id], ang_vel_w
  )
  roll_rate = ang_vel_b[:, 0]
  return 1.0 - torch.exp(-torch.square(roll_rate) / (std * std))


def forward_feet_min_width_penalty(
  env: ManagerBasedRlEnv,
  feet_cfg: SceneEntityCfg,
  torso_cfg: SceneEntityCfg,
  command_name: str = "twist",
  minimum_width: float = 0.16,
  width_scale: float = 0.04,
  minimum_forward_speed: float = 0.1,
  lateral_command_threshold: float = 0.08,
  yaw_command_threshold: float = 0.08,
) -> torch.Tensor:
  """Penalize narrow or crossed feet during commanded straight forward motion.

  Feet must be ordered left then right. Their signed separation is projected
  onto the torso's heading-only lateral axis, so fore-aft steps, swing height,
  and torso roll/pitch do not count as width. Applies in both stance and swing.
  """
  if minimum_width < 0.0 or width_scale <= 0.0:
    raise ValueError("minimum_width must be non-negative and width_scale positive.")

  feet: Entity = env.scene[feet_cfg.name]
  torso: Entity = env.scene[torso_cfg.name]
  foot_pos_w = feet.data.body_link_pos_w[:, feet_cfg.body_ids]
  if foot_pos_w.shape[1] != 2:
    raise ValueError("Minimum foot width requires two feet ordered (left, right).")
  torso_quat_w = torso.data.body_link_quat_w[:, torso_cfg.body_ids[0]]
  separation_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
  width = quat_apply_inverse(yaw_quat(torso_quat_w), separation_w)[:, 1]
  cost = torch.square(torch.relu((minimum_width - width) / width_scale))

  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  pure_forward = (
    (command[:, 0] > minimum_forward_speed)
    & (torch.abs(command[:, 1]) < lateral_command_threshold)
    & (torch.abs(command[:, 2]) < yaw_command_threshold)
  )
  return cost * pure_forward.float()


def straight_yaw_velocity_penalty(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  minimum_forward_speed: float = 0.1,
  lateral_command_threshold: float = 0.05,
  yaw_command_threshold: float = 0.05,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Penalize yaw velocity only while commanding pure forward motion."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  pure_forward = (
    (command[:, 0] > minimum_forward_speed)
    & (torch.abs(command[:, 1]) < lateral_command_threshold)
    & (torch.abs(command[:, 2]) < yaw_command_threshold)
  )
  anchor_yaw_velocity = asset.data.body_link_ang_vel_w[
    :, anchor_cfg.body_ids[0], 2
  ]
  penalty = 1.0 - torch.exp(-torch.square(anchor_yaw_velocity) / std**2)
  penalty = penalty * pure_forward.float()
  return _apply_delay_env_reward_scaling(
    env, penalty, mask_delay, delay_env_rew_ratio
  )


def pure_lateral_feet_alignment_penalty(
  env: ManagerBasedRlEnv,
  feet_cfg: SceneEntityCfg,
  torso_cfg: SceneEntityCfg,
  command_name: str = "twist",
  position_deadband: float = 0.02,
  position_scale: float = 0.04,
  minimum_lateral_speed: float = 0.1,
  forward_command_threshold: float = 0.08,
  yaw_command_threshold: float = 0.08,
) -> torch.Tensor:
  """Penalize fore-aft foot separation during commanded pure lateral motion.

  Project onto the torso's horizontal heading so foot height, step width, and
  torso roll/pitch do not count as misalignment. Applies in stance and swing.
  """
  if position_deadband < 0.0 or position_scale <= 0.0:
    raise ValueError("position_deadband must be non-negative and position_scale positive.")

  feet: Entity = env.scene[feet_cfg.name]
  torso: Entity = env.scene[torso_cfg.name]
  foot_pos_w = feet.data.body_link_pos_w[:, feet_cfg.body_ids]
  if foot_pos_w.shape[1] != 2:
    raise ValueError("Lateral foot alignment requires exactly two feet.")
  torso_quat_w = torso.data.body_link_quat_w[:, torso_cfg.body_ids[0]]
  separation_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
  fore_aft = quat_apply_inverse(yaw_quat(torso_quat_w), separation_w)[:, 0]
  cost = torch.square(
    torch.relu(torch.abs(fore_aft) - position_deadband) / position_scale
  )

  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  pure_lateral = (
    (torch.abs(command[:, 1]) > minimum_lateral_speed)
    & (torch.abs(command[:, 0]) < forward_command_threshold)
    & (torch.abs(command[:, 2]) < yaw_command_threshold)
  )
  return cost * pure_lateral.float()


def pure_lateral_yaw_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  yaw_command_threshold: float = 0.08,
  yaw_deadband: float = 0.03,
  std: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize yaw drift while following a pure lateral command."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  pure_lateral = (
    (torch.abs(command[:, 1]) > command_threshold)
    & (torch.abs(command[:, 0]) < yaw_command_threshold)
    & (torch.abs(command[:, 2]) < yaw_command_threshold)
  )
  yaw_rate = torch.abs(asset.data.root_link_ang_vel_b[:, 2])
  error = torch.relu(yaw_rate - yaw_deadband)
  return pure_lateral.float() * (1.0 - torch.exp(-torch.square(error) / std**2))


def dont_wait(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  velocity_threshold: float = 0.3,
  stopped_velocity_threshold: float = 0.1,
  pure_command_only: bool = False,
  pure_command_zero_threshold: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize failing to move in the commanded x, y, or yaw direction.

  Each active command axis returns 0 when tracked, 1 when moving slowly, and 2
  when nearly stopped or moving opposite to the command direction. When
  ``pure_command_only`` is enabled, only pure yaw (``wz``) and pure lateral
  (``vy``) commands are considered; mixed, forward, and backward commands are
  ignored.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  actual_velocity = torch.stack(
    (
      asset.data.root_link_lin_vel_b[:, 0],
      asset.data.root_link_lin_vel_b[:, 1],
      asset.data.root_link_ang_vel_b[:, 2],
    ),
    dim=-1,
  )
  active = torch.abs(command[:, :3]) > command_threshold
  if pure_command_only:
    pure_turn = (
      (torch.abs(command[:, 2]) > command_threshold)
      & (torch.abs(command[:, 0]) < pure_command_zero_threshold)
      & (torch.abs(command[:, 1]) < pure_command_zero_threshold)
    )
    pure_lateral = (
      (torch.abs(command[:, 1]) > command_threshold)
      & (torch.abs(command[:, 0]) < pure_command_zero_threshold)
      & (torch.abs(command[:, 2]) < pure_command_zero_threshold)
    )
    active = active & (pure_turn | pure_lateral).unsqueeze(-1)
  velocity_in_command_direction = actual_velocity * torch.sign(command[:, :3])

  penalty_per_axis = torch.where(
    velocity_in_command_direction <= stopped_velocity_threshold,
    torch.full_like(velocity_in_command_direction, 2.0),
    torch.where(
      velocity_in_command_direction < velocity_threshold,
      torch.ones_like(velocity_in_command_direction),
      torch.zeros_like(velocity_in_command_direction),
    ),
  )
  return torch.sum(active.float() * penalty_per_axis, dim=-1)


def dont_wait_turn(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  velocity_threshold: float = 0.3,
  stopped_velocity_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize failing to turn when a yaw-rate command is active.

  This is the yaw-only counterpart of :func:`dont_wait`: linear velocity
  commands and linear velocity tracking are intentionally ignored.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  yaw_command = command[:, 2]
  yaw_velocity = asset.data.root_link_ang_vel_b[:, 2]
  active = torch.abs(yaw_command) > command_threshold
  velocity_in_command_direction = yaw_velocity * torch.sign(yaw_command)
  penalty = torch.where(
    velocity_in_command_direction <= stopped_velocity_threshold,
    torch.full_like(velocity_in_command_direction, 2.0),
    torch.where(
      velocity_in_command_direction < velocity_threshold,
      torch.ones_like(velocity_in_command_direction),
      torch.zeros_like(velocity_in_command_direction),
    ),
  )
  return active.float() * penalty


def body_ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  std: float,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[body_cfg.name]
  body_ang_vel_w = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids[0]]
  body_ang_vel_b = quat_apply_inverse(
    asset.data.body_link_quat_w[:, body_cfg.body_ids[0]],
    body_ang_vel_w,
  )
  body_ang_vel_xy_b = body_ang_vel_b[:, :2]
  ang_vel_xy_error = torch.sum(torch.square(body_ang_vel_xy_b), dim=-1)

  reward = torch.exp(-ang_vel_xy_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)


def fixed_joint_pose(
  env: ManagerBasedRlEnv,
  position_std: float,
  velocity_std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward selected joints for staying at their default pose without moving."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  default_joint_pos = asset.data.default_joint_pos[:, asset_cfg.joint_ids]

  position_error = torch.sum(torch.square(joint_pos - default_joint_pos), dim=-1)
  velocity_error = torch.sum(torch.square(joint_vel), dim=-1)
  return torch.exp(
    -position_error / position_std**2 - velocity_error / velocity_std**2
  )


def delayed_reset_default_joint_pose(
  env: ManagerBasedRlEnv,
  position_std: float,
  velocity_std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward holding the default joint pose during delayed-reset states.

  The gate combines the fixed fallen-env subset with the runtime airborne mask,
  so the reward is active both after a delayed fall and while the robot is
  being lifted.  Errors are averaged over joints to keep the scale independent
  of the robot's degree-of-freedom count.
  """
  if position_std <= 0.0 or velocity_std <= 0.0:
    raise ValueError("position_std and velocity_std must be positive")

  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  default_joint_pos = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  default_joint_vel = asset.data.default_joint_vel[:, asset_cfg.joint_ids]

  position_error = torch.mean(
    torch.square(joint_pos - default_joint_pos), dim=-1
  )
  velocity_error = torch.mean(
    torch.square(joint_vel - default_joint_vel), dim=-1
  )
  reward = torch.exp(
    -position_error / position_std**2 - velocity_error / velocity_std**2
  )
  return _apply_delay_env_reward_mask_only(
    env,
    reward,
    mask_delay=True,
    delay_env_rew_ratio=1.0,
  )


def joint_deviation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize selected joints for deviating from their default positions."""
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  error = (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - default_joint_pos[:, asset_cfg.joint_ids]
  )
  return torch.sum(torch.square(error), dim=-1)


def joint_position_zero_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize selected joint positions away from the zero configuration."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(joint_pos), dim=-1)

def base_pitch_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("base_link",)
  ),
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  base_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids[0]]
  _, pitch, _ = euler_xyz_from_quat(base_quat_w)
  return torch.square(pitch)

def track_root_height(
  env: ManagerBasedRlEnv,
  std: float,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded anchor height."""
  asset: Entity = env.scene[asset_cfg.name]

  desired_height = asset.data.default_root_state[:, 2]
  cur_root_height = asset.data.body_link_pos_w[:, 0, 2]
  height_error = torch.square(desired_height - cur_root_height)
  reward = torch.exp(-height_error / std**2)
  return _apply_delay_env_reward_mask_only(env, reward, mask_delay, delay_env_rew_ratio)

def feet_slide(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  feet_cfg: SceneEntityCfg,
  threshold: float = 1.0,
) -> torch.Tensor:
  """Penalize horizontal foot sliding using DroidUpE1's contact rule."""
  asset: Entity = env.scene[feet_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force_history is not None

  force_history = sensor.data.force_history
  force = torch.linalg.vector_norm(force_history, dim=-1).amax(dim=2)
  contact = force > threshold
  speed = torch.linalg.vector_norm(
    asset.data.body_link_lin_vel_w[:, feet_cfg.body_ids, :2], dim=-1
  )
  return torch.sum(speed * contact.float(), dim=1)


def startup_forward_motion(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_threshold: float = 0.25,
  target_velocity: float = 0.3,
  minimum_body_velocity: float = 0.05,
  std: float = 0.15,
) -> torch.Tensor:
  """Reward initiating planar motion for a low-magnitude velocity command.

  The command and measured velocity are compared in the robot yaw frame, so
  positive/negative x and y commands are handled symmetrically. The term is
  active once the commanded planar speed exceeds ``command_threshold``.
  """
  if std <= 0.0:
    raise ValueError(f"std must be positive, got {std}.")

  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  command_xy_b = command[:, :2]
  command_speed = torch.linalg.vector_norm(command_xy_b, dim=1)
  target_speed = torch.as_tensor(target_velocity, device=command.device, dtype=command.dtype)
  target_xy_b = command_xy_b / torch.clamp(command_speed[:, None], min=1e-6) * target_speed
  measured_xy_b = asset.data.root_link_lin_vel_b[:, :2]

  target_error = torch.sum(torch.square(measured_xy_b - target_xy_b), dim=1)
  tracking = torch.exp(-target_error / (std * std))
  has_started = torch.linalg.vector_norm(measured_xy_b, dim=1) > minimum_body_velocity

  return (command_speed > command_threshold).float() * (
    tracking + 0.25 * has_started.float()
  )


def startup_forward_stall(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_threshold: float = 0.15,
  grace_period_s: float = 0.2,
) -> torch.Tensor:
  """Penalize standing still during the first-step window after reset."""
  command_term = env.command_manager.get_term(command_name)
  if command_term is None:
    return torch.zeros(env.num_envs, device=env.device)

  reset_flags = getattr(command_term, "is_startup_forward_reset_env", None)
  success = getattr(command_term, "_startup_success", None)
  failed = getattr(command_term, "_startup_failed", None)
  elapsed = getattr(command_term, "_startup_elapsed_s", None)
  if not all(isinstance(value, torch.Tensor) for value in (reset_flags, success, failed, elapsed)):
    return torch.zeros(env.num_envs, device=env.device)

  command = env.command_manager.get_command(command_name)
  assert command is not None
  active = reset_flags & ~success & ~failed
  active &= elapsed >= grace_period_s
  active &= elapsed < command_term.cfg.startup_forward_success_timeout_s
  active &= command[:, 0] > command_threshold
  if not torch.any(active):
    return torch.zeros(env.num_envs, device=env.device)

  asset: Entity = env.scene[asset_cfg.name]
  required_speed = torch.maximum(
    command[:, 0].clamp_min(0.0)
    * command_term.cfg.startup_forward_success_speed_ratio,
    command.new_tensor(command_term.cfg.startup_forward_success_threshold),
  )
  forward_speed = asset.data.root_link_lin_vel_b[:, 0]
  deficit = torch.relu(required_speed - forward_speed)
  return active.float() * deficit / required_speed.clamp_min(1e-6)


def feet_contact_yaw_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  feet_cfg: SceneEntityCfg,
  contact_force_threshold: float = 1.0,
  velocity_deadband: float = 0.0,
) -> torch.Tensor:
  """Penalize yaw rotation of feet while they are in ground contact.

  The body angular velocity is expressed in world coordinates, so its z
  component measures the sole's yaw rotation relative to the ground.  Contact
  is taken from the force history when available, which keeps the term active
  throughout the policy step instead of only on the landing substep.
  """
  asset: Entity = env.scene[feet_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.force_history is not None:
    force_history = sensor.data.force_history
    contact_force = torch.linalg.vector_norm(
      force_history, dim=-1
    ).amax(dim=2)
  else:
    assert sensor.data.force is not None
    force = sensor.data.force
    contact_force = torch.linalg.vector_norm(force, dim=-1)
  contact = contact_force > contact_force_threshold
  yaw_rate = asset.data.body_link_ang_vel_w[:, feet_cfg.body_ids, 2]
  yaw_rate = torch.relu(torch.abs(yaw_rate) - velocity_deadband)
  penalty = torch.sum(torch.square(yaw_rate) * contact.float(), dim=1)
  env.extras["log"]["Metrics/foot_contact_yaw_rate"] = (
    torch.sum(torch.abs(yaw_rate) * contact.float())
    / torch.clamp(contact.float().sum(), min=1.0)
  )
  return penalty


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  pure_turn_only: bool = False,
  maximum_linear_command: float = 0.08,
  minimum_yaw_command: float = 0.3,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
) -> torch.Tensor:
  """Penalize foot sliding, optionally only during commanded in-place turns."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = total_command > command_threshold
  if pure_turn_only:
    active &= linear_norm <= maximum_linear_command
    active &= angular_norm >= minimum_yaw_command
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active.float()
  finite_contact = (in_contact > 0) & torch.isfinite(in_contact)
  finite_slip = torch.isfinite(vel_xy_norm)
  metric_mask = finite_contact & finite_slip
  metric_values = torch.where(
    metric_mask,
    vel_xy_norm,
    torch.zeros_like(vel_xy_norm),
  )
  mean_slip_vel = metric_values.sum() / torch.clamp(
    metric_mask.sum(), min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return _apply_delay_env_reward_scaling(env, cost, mask_delay, delay_env_rew_ratio)


def _outward_foot_yaw_violation(
  foot_yaw_b: torch.Tensor,
  deadband: float,
) -> torch.Tensor:
  """Return left/right toe-out angles beyond a symmetric deadband."""
  if foot_yaw_b.shape[-1] != 2:
    raise ValueError(
      "Outward foot yaw expects feet ordered as (left, right), got "
      f"shape {tuple(foot_yaw_b.shape)}."
    )
  outward_sign = foot_yaw_b.new_tensor((1.0, -1.0))
  return torch.relu(foot_yaw_b * outward_sign - deadband)


def feet_outward_yaw_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  deadband: float = 0.07,
  std: float = 0.14,
  minimum_speed: float = 0.1,
  lateral_command_threshold: float = 0.08,
  yaw_command_threshold: float = 0.08,
  stance_weight: float = 1.0,
  swing_weight: float = 0.25,
  sensor_name: str | None = None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot",
    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
    preserve_order=True,
  ),
  anchor_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("waist_pitch_link",)
  ),
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
) -> torch.Tensor:
  """Penalize toe-out relative to the torso during straight locomotion.

  The two foot bodies must be ordered left then right.  A small penalty remains
  during swing so the policy cannot hide foot rotation outside contact.
  """
  if std <= 0.0:
    raise ValueError(f"std must be positive, got {std}.")

  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  foot_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
  anchor_quat_w = asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]
  num_envs, num_feet = foot_quat_w.shape[:2]
  if num_feet != 2:
    raise ValueError(f"Expected two foot bodies, resolved {num_feet}.")

  forward_f = torch.zeros_like(foot_quat_w[..., :3])
  forward_f[..., 0] = 1.0
  foot_forward_w = quat_apply(
    foot_quat_w.reshape(-1, 4), forward_f.reshape(-1, 3)
  ).reshape(num_envs, num_feet, 3)

  anchor_yaw_w = yaw_quat(anchor_quat_w)
  anchor_yaw_w = anchor_yaw_w[:, None, :].expand(-1, num_feet, -1)
  foot_forward_b = quat_apply_inverse(
    anchor_yaw_w.reshape(-1, 4), foot_forward_w.reshape(-1, 3)
  ).reshape(num_envs, num_feet, 3)
  foot_yaw_b = torch.atan2(foot_forward_b[..., 1], foot_forward_b[..., 0])

  violation = _outward_foot_yaw_violation(foot_yaw_b, deadband)
  penalty_per_foot = 1.0 - torch.exp(-torch.square(violation) / std**2)

  if sensor_name is not None:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    assert contact_sensor.data.found is not None
    in_contact = (contact_sensor.data.found > 0).float()
    phase_weight = swing_weight + (stance_weight - swing_weight) * in_contact
    penalty_per_foot = penalty_per_foot * phase_weight

  straight_motion = (
    (torch.norm(command[:, :2], dim=-1) > minimum_speed)
    & (torch.abs(command[:, 1]) < lateral_command_threshold)
    & (torch.abs(command[:, 2]) < yaw_command_threshold)
  )
  penalty = torch.sum(penalty_per_foot, dim=-1) * straight_motion.float()

  radians_to_degrees = 180.0 / torch.pi
  outward_yaw = foot_yaw_b * foot_yaw_b.new_tensor((1.0, -1.0))
  env.extras["log"]["Metrics/foot_outward_yaw_deg"] = (
    torch.relu(outward_yaw).mean() * radians_to_degrees
  )
  env.extras["log"]["Metrics/foot_outward_yaw_violation_deg"] = (
    violation.mean() * radians_to_degrees
  )
  return _apply_delay_env_reward_scaling(env, penalty, mask_delay, delay_env_rew_ratio)


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


def flat_touchdown(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("left_ankle_roll_Link", "right_ankle_roll_Link"), preserve_order=True
  ),
  std: float = 0.25,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  contact_window_s: float = 0.0,
  deadband: float = 0.0,
  foot_names: tuple[str, str] | None = None,
  swing_toe_up_weight: float = 0.0,
  ground_normal_fn: Callable | None = None,
) -> torch.Tensor:
  """Penalize sole tilt relative to the support surface during landing.

  By default, only the first contact step is scored. ``contact_window_s``
  extends scoring through the initial contact interval, allowing a foot that
  landed on an edge time to settle flat. ``std`` and ``deadband`` are radians.
  Only roll/pitch affect the sole normal; foot heading is unrestricted.
  ``foot_names`` must match the order of the bodies selected by ``asset_cfg``
  and reorders the sensor's primaries into that order.

  ``swing_toe_up_weight`` optionally adds preparation feedback before contact:
  airborne feet are penalized only when their local +X (toe) axis points above
  the reference support plane.
  Toe-down push-off/lift is unrestricted. No vertical-velocity gate is used,
  so a rising front foot also receives feedback before it starts descending.
  The default zero weight preserves contact-only behavior for other robots.

  ``ground_normal_fn(env, foot_positions_w)`` optionally supplies local ground
  normals in foot-body order. Both landing tilt and swing toe elevation then
  use that surface as reference. Invalid normals exclude the affected feet.
  Without the callback the original horizontal-floor reference is preserved.
  """
  if std <= 0.0 or deadband < 0.0 or contact_window_s < 0.0:
    raise ValueError("std must be positive; deadband and contact_window_s must be non-negative.")
  if swing_toe_up_weight < 0.0:
    raise ValueError("swing_toe_up_weight must be non-negative.")

  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  landing = sensor.compute_first_contact(
    dt=max(env.step_dt, contact_window_s)
  )
  if foot_names is not None:
    landing = _reorder_contact_primaries(landing, sensor, foot_names)
  foot_quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
  # Foot local z-axis in world coordinates; level soles point their z-axis up.
  local_z = torch.zeros_like(foot_quat[..., :3])
  local_z[..., 2] = 1.0
  foot_z_w = quat_apply(foot_quat.reshape(-1, 4), local_z.reshape(-1, 3)).reshape_as(local_z)
  ground_normal = None
  valid_ground = torch.ones_like(landing, dtype=torch.bool)
  if ground_normal_fn is None:
    tilt = torch.atan2(
      torch.linalg.vector_norm(foot_z_w[..., :2], dim=-1), foot_z_w[..., 2]
    )
  else:
    foot_position = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
    ground_normal = ground_normal_fn(env, foot_position)
    valid_ground = torch.isfinite(ground_normal).all(dim=-1)
    ground_normal = torch.nan_to_num(ground_normal, nan=0.0, posinf=0.0, neginf=0.0)
    normal_length = torch.linalg.vector_norm(ground_normal, dim=-1, keepdim=True)
    ground_normal = ground_normal / normal_length.clamp_min(1e-8)
    ground_normal = torch.where(ground_normal[..., 2:3] < 0, -ground_normal, ground_normal)
    valid_ground &= (normal_length.squeeze(-1) > 1e-8) & (ground_normal[..., 2] > 1e-6)
    tilt = torch.atan2(
      torch.linalg.vector_norm(torch.linalg.cross(foot_z_w, ground_normal), dim=-1),
      torch.sum(foot_z_w * ground_normal, dim=-1),
    )
    landing = landing & valid_ground
  tilt_sq = torch.square(torch.clamp(tilt - deadband, min=0.0))
  # Return a non-negative cost: a level foot has zero cost, while a tilted
  # foot is penalized increasingly.  The reward term uses a negative weight.
  per_foot = 1.0 - torch.exp(-tilt_sq / (std * std))
  penalty = torch.sum(per_foot * landing, dim=-1)
  if swing_toe_up_weight > 0.0:
    air_time = sensor.data.current_air_time
    if air_time is None:
      raise ValueError("Swing toe-up scoring requires contact-sensor air-time tracking.")
    swing = air_time > 0.0
    if foot_names is not None:
      swing = _reorder_contact_primaries(swing, sensor, foot_names)
    swing &= valid_ground
    local_x = torch.zeros_like(local_z)
    local_x[..., 0] = 1.0
    foot_x_w = quat_apply(
      foot_quat.reshape(-1, 4), local_x.reshape(-1, 3)
    ).reshape_as(local_x)
    # Geometric toe elevation is positive for heel-first landing, regardless
    # of foot heading or the ankle joint / Euler-pitch sign convention.
    if ground_normal is None:
      toe_up = torch.atan2(
        foot_x_w[..., 2], torch.linalg.vector_norm(foot_x_w[..., :2], dim=-1)
      )
    else:
      normal_component = torch.sum(foot_x_w * ground_normal, dim=-1)
      tangent = foot_x_w - normal_component.unsqueeze(-1) * ground_normal
      toe_up = torch.atan2(normal_component, torch.linalg.vector_norm(tangent, dim=-1))
    toe_up_sq = torch.square(torch.clamp(toe_up - deadband, min=0.0))
    swing_cost = torch.sum(
      (1.0 - torch.exp(-toe_up_sq / (std * std))) * swing, dim=-1
    )
    penalty = penalty + swing_toe_up_weight * swing_cost
    env.extras["log"]["Metrics/swing_toe_up_penalty"] = swing_cost.mean()
    env.extras["log"]["Metrics/swing_toe_up_deg"] = (
      torch.sum(torch.clamp(toe_up, min=0.0) * swing)
      / swing.sum().clamp_min(1) * (180.0 / torch.pi)
    )
  env.extras["log"]["Metrics/flat_touchdown_penalty"] = penalty.mean()
  env.extras["log"]["Metrics/touchdown_tilt_deg"] = (
    torch.sum(tilt * landing) / landing.sum().clamp_min(1) * (180.0 / torch.pi)
  )
  return _apply_delay_env_reward_scaling(env, penalty, mask_delay, delay_env_rew_ratio)

def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)


def _parallel_ankle_motor_stable(
  point_x: torch.Tensor,
  point_y: torch.Tensor,
  point_z: torch.Tensor,
  h: float,
  l1: float,
  d1: float,
  stability_margin: float,
) -> torch.Tensor:
  ux = point_x + l1
  uy = point_y
  uz = point_z - h

  radius = 2.0 * d1 * torch.sqrt(torch.square(uy) + torch.square(uz))
  constraint = h * h - d1 * d1 - (
    torch.square(ux) + torch.square(uy) + torch.square(uz)
  )
  return (radius > 1e-12) & (torch.abs(constraint / radius) <= 1.0 - stability_margin)


def _parallel_ankle_stable(
  pitch: torch.Tensor,
  roll: torch.Tensor,
  pitch_axis_sign: float,
  roll_axis_sign: float,
  d_link_height: float,
  c_link_height: float,
  l1: float,
  d1: float,
  stability_margin: float,
) -> torch.Tensor:
  pitch = pitch * pitch_axis_sign
  roll = roll * roll_axis_sign

  d_x = -l1 * torch.cos(pitch)
  d_y = -d1 * torch.cos(roll)
  d_z = l1 * torch.sin(pitch) - d1 * torch.sin(roll)

  c_x = d_x
  c_y = d1 * torch.cos(roll)
  c_z = l1 * torch.sin(pitch) + d1 * torch.sin(roll)

  return _parallel_ankle_motor_stable(
    d_x, d_y, d_z, d_link_height, l1, d1, stability_margin
  ) & _parallel_ankle_motor_stable(
    c_x, c_y, c_z, c_link_height, l1, d1, stability_margin
  )


def parallel_ankle_ik_violation(
  env: ManagerBasedRlEnv,
  stability_margin: float = 1e-6,
  l1: float = 0.038,
  d1: float = 0.022,
  h1: float = 0.18,
  h2: float = 0.15,
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot",
    joint_names=(
      "left_ankle_pitch_joint",
      "left_ankle_roll_joint",
      "right_ankle_pitch_joint",
      "right_ankle_roll_joint",
    ),
    preserve_order=True,
  ),
) -> torch.Tensor:
  """Penalize ankle pitch/roll pairs that cannot be solved by the parallel linkage."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]

  left_stable = _parallel_ankle_stable(
    joint_pos[:, 0],
    joint_pos[:, 1],
    pitch_axis_sign=1.0,
    roll_axis_sign=1.0,
    d_link_height=h2,
    c_link_height=h1,
    l1=l1,
    d1=d1,
    stability_margin=stability_margin,
  )
  right_stable = _parallel_ankle_stable(
    joint_pos[:, 2],
    joint_pos[:, 3],
    pitch_axis_sign=-1.0,
    roll_axis_sign=1.0,
    d_link_height=h1,
    c_link_height=h2,
    l1=l1,
    d1=d1,
    stability_margin=stability_margin,
  )

  violation = (~left_stable).float() + (~right_stable).float()
  env.extras["log"]["Metrics/parallel_ankle_ik_violation"] = violation.mean()
  return violation
