from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  wrap_to_pi,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


def commanded_gait_targets(
  command: torch.Tensor,
  cadence_offset: float,
  cadence_slope: float,
  cadence_range: tuple[float, float],
  turning_radius: float,
  pure_lateral_cadence_scale: float = 1.0,
  pure_turn_cadence_scale: float = 1.0,
  pure_command_threshold: float = 0.06,
  forward_cadence_scale: float = 1.0,
  backward_cadence_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Map a planar velocity command to gait speed, cadence, and cycle time.

  The speed-based cadence is clamped before the per-mode scale is applied, so
  ``backward_cadence_scale`` scales a pure backward command relative to the
  forward cadence at the same ``|vx|``.  Mixed commands keep
  ``forward_cadence_scale``.
  """
  linear_speed = torch.linalg.norm(command[:, :2], dim=1)
  gait_speed = linear_speed + turning_radius * torch.abs(command[:, 2])
  cadence = cadence_offset + cadence_slope * gait_speed
  cadence = torch.clamp(cadence, min=cadence_range[0], max=cadence_range[1])
  pure_lateral = (
    (torch.abs(command[:, 1]) >= pure_command_threshold)
    & (torch.abs(command[:, 0]) <= pure_command_threshold)
    & (torch.abs(command[:, 2]) <= pure_command_threshold)
  )
  pure_backward = (
    (command[:, 0] <= -pure_command_threshold)
    & (torch.abs(command[:, 1]) <= pure_command_threshold)
    & (torch.abs(command[:, 2]) <= pure_command_threshold)
  )
  pure_turn = (
    (linear_speed <= pure_command_threshold)
    & (torch.abs(command[:, 2]) > pure_command_threshold)
  )
  cadence_scale = torch.where(
    pure_turn,
    cadence.new_tensor(pure_turn_cadence_scale),
    torch.where(
      pure_lateral,
      cadence.new_tensor(pure_lateral_cadence_scale),
      torch.where(
        pure_backward,
        cadence.new_tensor(backward_cadence_scale),
        cadence.new_tensor(forward_cadence_scale),
      ),
    ),
  )
  cadence = cadence * cadence_scale
  cycle_time = 2.0 / cadence
  return linear_speed, gait_speed, cadence, cycle_time


def _circular_phase_error(
  target_phase: torch.Tensor, current_phase: torch.Tensor
) -> torch.Tensor:
  return torch.remainder(target_phase - current_phase + 0.5, 1.0) - 0.5


@dataclass(kw_only=True)
class AdaptiveGaitPhaseCfg:
  """Command-driven gait oscillator with optional joint-kinematic correction."""

  kinematic_joint_names: tuple[str, str]
  kinematic_joint_signs: tuple[float, float]
  cadence_offset: float = 1.8
  cadence_slope: float = 1.5
  cadence_range: tuple[float, float] = (1.8, 3.0)
  pure_lateral_cadence_scale: float = 1.0
  pure_turn_cadence_scale: float = 1.0
  forward_cadence_scale: float = 1.0
  backward_cadence_scale: float = 1.0
  turning_radius: float = 0.12
  command_threshold: float = 0.06
  min_joint_amplitude: float = 0.08
  full_joint_amplitude: float = 0.25
  correction_gain: float = 0.75
  max_correction_rate: float = 0.12
  stop_correction_rate: float = 0.75
  zero_observation_when_inactive: bool = False
  use_kinematic_correction: bool = True
  restart_at_zero_on_activation: bool = False

  def __post_init__(self) -> None:
    if len(self.kinematic_joint_names) != 2:
      raise ValueError("gait phase requires two kinematic joint names.")
    if len(self.kinematic_joint_signs) != 2:
      raise ValueError("gait phase requires two kinematic joint signs.")
    if self.cadence_range[0] <= 0.0 or self.cadence_range[0] > self.cadence_range[1]:
      raise ValueError("gait phase cadence_range must be positive and increasing.")
    if self.pure_lateral_cadence_scale <= 0.0:
      raise ValueError("pure lateral cadence scale must be positive.")
    if self.pure_turn_cadence_scale <= 0.0:
      raise ValueError("pure turn cadence scale must be positive.")
    if self.forward_cadence_scale <= 0.0:
      raise ValueError("forward cadence scale must be positive.")
    if self.backward_cadence_scale <= 0.0:
      raise ValueError("backward cadence scale must be positive.")
    if self.min_joint_amplitude < 0.0 or self.full_joint_amplitude <= self.min_joint_amplitude:
      raise ValueError("gait phase joint amplitude range is invalid.")
    if self.correction_gain < 0.0 or self.max_correction_rate < 0.0:
      raise ValueError("gait phase correction parameters must be non-negative.")
    if self.stop_correction_rate < 0.0:
      raise ValueError("gait phase stop correction rate must be non-negative.")


def _standing_command_mask(
  command: torch.Tensor,
  standing_speed_threshold: float,
  in_place_turn_linear_threshold: float,
  in_place_turn_yaw_threshold: float,
) -> torch.Tensor:
  """Select low-speed commands, excluding active in-place turns."""
  speed = torch.linalg.norm(command[:, :2], dim=-1)
  in_place_turn = (speed <= in_place_turn_linear_threshold) & (
    torch.abs(command[:, 2]) > in_place_turn_yaw_threshold
  )
  return (speed < standing_speed_threshold) & ~in_place_turn


def sample_exclusive_command_mode_masks(
  draw: torch.Tensor,
  *,
  rel_pure_turn_envs: float,
  rel_pure_lateral_envs: float,
  rel_startup_forward_envs: float,
  rel_straight_envs: float,
  rel_standing_envs: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Split one uniform draw into mutually exclusive command-mode masks.

  The returned masks are ``(standing, straight, pure_turn, pure_lateral,
  startup_forward)``.  The remainder is mixed locomotion.
  """
  ratios = (
    rel_pure_turn_envs,
    rel_pure_lateral_envs,
    rel_startup_forward_envs,
    rel_straight_envs,
    rel_standing_envs,
  )
  if any(ratio < 0.0 for ratio in ratios):
    raise ValueError("Command-mode ratios must be non-negative.")
  if sum(ratios) > 1.0 + 1e-6:
    raise ValueError("Command-mode ratios must sum to at most 1.0.")

  cursor = 0.0
  lower = torch.zeros_like(draw)

  def _take(ratio: float) -> torch.Tensor:
    nonlocal cursor, lower
    upper = draw.new_tensor(cursor + ratio)
    mask = (draw >= lower) & (draw < upper)
    lower = upper
    cursor += ratio
    return mask

  pure_turn = _take(rel_pure_turn_envs)
  pure_lateral = _take(rel_pure_lateral_envs)
  startup_forward = _take(rel_startup_forward_envs)
  straight = _take(rel_straight_envs)
  standing = _take(rel_standing_envs)
  return standing, straight, pure_turn, pure_lateral, startup_forward


class UniformVelocityCommand(CommandTerm):
  cfg: UniformVelocityCommandCfg

  def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    if self.cfg.heading_command and self.cfg.ranges.heading is None:
      raise ValueError("heading_command=True but ranges.heading is set to None.")
    if self.cfg.ranges.heading and not self.cfg.heading_command:
      raise ValueError("ranges.heading is set but heading_command=False.")

    self.robot: Entity = env.scene[cfg.entity_name]

    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)
    self.is_straight_env = torch.zeros_like(self.is_heading_env)
    self.is_startup_forward_env = torch.zeros_like(self.is_heading_env)
    self.is_startup_forward_reset_env = torch.zeros_like(self.is_heading_env)
    self._in_command_reset = False

    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["startup_forward_success"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["startup_forward_failed"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["startup_forward_latency"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self._startup_elapsed_s = torch.zeros(self.num_envs, device=self.device)
    self._startup_speed_hold_s = torch.zeros(self.num_envs, device=self.device)
    self._startup_success = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._startup_failed = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._startup_start_pos_xy = torch.zeros(self.num_envs, 2, device=self.device)
    self._metric_dt = self._env.step_dt
    # Keep episode-normalized exponential tracking metrics in the same form as
    # PoseVelocityCommand.  Terrain curricula consume these values at reset;
    # instantaneous command errors are too noisy for promotion decisions.
    self.metrics["tracking_exp_vel_xy"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["tracking_exp_vel_yaw"] = torch.zeros(
      self.num_envs, device=self.device
    )

    self.gait_phase = torch.zeros(self.num_envs, device=self.device)
    self.gait_phase_active = torch.zeros_like(self.is_heading_env)
    self.gait_phase_target_cadence = torch.zeros_like(self.gait_phase)
    self.gait_phase_correction_rate = torch.zeros_like(self.gait_phase)
    self._gait_phase_joint_ids: list[int] = []
    self._gait_phase_joint_signs = torch.empty(0, device=self.device)
    if (
      self.cfg.gait_phase is not None
      and self.cfg.gait_phase.use_kinematic_correction
    ):
      joint_ids, _ = self.robot.find_joints(
        self.cfg.gait_phase.kinematic_joint_names,
        preserve_order=True,
      )
      if len(joint_ids) != 2:
        raise ValueError("Adaptive gait phase requires two kinematic joints.")
      self._gait_phase_joint_ids = joint_ids
      self._gait_phase_joint_signs = torch.tensor(
        self.cfg.gait_phase.kinematic_joint_signs,
        device=self.device,
        dtype=torch.float32,
      )

    # Set by create_gui() when the viewer is active.
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._joystick_get_env_idx: Callable[[], int] | None = None
    self._manual_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self._manual_control_enabled = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b

  @property
  def gait_phase_observation(self) -> torch.Tensor:
    angle = 2.0 * torch.pi * self.gait_phase
    observation = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
    phase_cfg = self.cfg.gait_phase
    if phase_cfg is not None and phase_cfg.zero_observation_when_inactive:
      observation = observation * self.gait_phase_active.unsqueeze(1).to(
        observation.dtype
      )
    return observation

  @property
  def gait_phase_swing_weights(self) -> torch.Tensor:
    wave = torch.sin(2.0 * torch.pi * self.gait_phase)
    return torch.stack((torch.relu(wave), torch.relu(-wave)), dim=1)

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    self._in_command_reset = True
    try:
      extras = super().reset(env_ids)
    finally:
      self._in_command_reset = False
    assert isinstance(env_ids, torch.Tensor)
    if self.cfg.gait_phase is not None:
      if self.cfg.gait_phase.restart_at_zero_on_activation:
        self.gait_phase[env_ids] = 0.0
      else:
        support_boundary = torch.randint(
          0, 2, (len(env_ids),), device=self.device
        )
        self.gait_phase[env_ids] = 0.5 * support_boundary.to(
          self.gait_phase.dtype
        )
    else:
      self.gait_phase[env_ids] = 0.0
    self.gait_phase_active[env_ids] = False
    self.gait_phase_target_cadence[env_ids] = 0.0
    self.gait_phase_correction_rate[env_ids] = 0.0
    self._startup_elapsed_s[env_ids] = 0.0
    self._startup_speed_hold_s[env_ids] = 0.0
    self._startup_success[env_ids] = False
    self._startup_failed[env_ids] = False
    self._startup_start_pos_xy[env_ids] = 0.0
    if self.cfg.reset_startup_forward_to_default:
      self._reset_startup_forward_to_default(env_ids)
    return extras

  def _reset_startup_forward_to_default(self, env_ids: torch.Tensor) -> None:
    """Place reset-selected startup envs in a zero-velocity standing pose."""
    startup_ids = env_ids[self.is_startup_forward_reset_env[env_ids]]
    if len(startup_ids) == 0:
      return

    default_root_state = self.robot.data.default_root_state[startup_ids].clone()
    default_root_state[:, :3] += self._env.scene.env_origins[startup_ids]
    default_root_state[:, 7:13] = 0.0
    self.robot.write_root_state_to_sim(default_root_state, env_ids=startup_ids)
    self._startup_start_pos_xy[startup_ids] = default_root_state[:, :2]

    default_joint_pos = self.robot.data.default_joint_pos[startup_ids].clone()
    default_joint_vel = torch.zeros_like(default_joint_pos)
    self.robot.write_joint_state_to_sim(
      default_joint_pos,
      default_joint_vel,
      env_ids=startup_ids,
    )

  def _update_metrics(self) -> None:
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    episode_length = max(float(self._env.max_episode_length), 1.0)
    lin_error = self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2]
    yaw_error = self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]
    self.metrics["error_vel_xy"] += (
      torch.linalg.vector_norm(lin_error, dim=-1)
      / max_command_step
    )
    self.metrics["error_vel_yaw"] += (
      torch.abs(yaw_error)
      / max_command_step
    )
    self.metrics["tracking_exp_vel_xy"] += torch.exp(
      -torch.sum(torch.square(lin_error), dim=-1)
      / self.cfg.lin_vel_metrics_std**2
    ) / episode_length
    self.metrics["tracking_exp_vel_yaw"] += torch.exp(
      -torch.square(yaw_error) / self.cfg.ang_vel_metrics_std**2
    ) / episode_length
    self._update_startup_metrics(self._metric_dt)

  def _update_startup_metrics(self, dt: float) -> None:
    active = self.is_startup_forward_reset_env & ~self._startup_success
    active &= ~self._startup_failed
    active &= self._startup_elapsed_s < self.cfg.startup_forward_success_timeout_s
    if not torch.any(active):
      return

    required_speed = torch.maximum(
      self.vel_command_b[:, 0].clamp_min(0.0)
      * self.cfg.startup_forward_success_speed_ratio,
      self.vel_command_b.new_tensor(self.cfg.startup_forward_success_threshold),
    )
    forward_speed = self.robot.data.root_link_lin_vel_b[:, 0]
    speed_condition = forward_speed >= required_speed
    self._startup_speed_hold_s = torch.where(
      active & speed_condition,
      self._startup_speed_hold_s + dt,
      torch.where(active, torch.zeros_like(self._startup_speed_hold_s), self._startup_speed_hold_s),
    )

    displacement = torch.linalg.vector_norm(
      self.robot.data.root_link_pos_w[:, :2] - self._startup_start_pos_xy,
      dim=-1,
    )
    reached_speed = (
      self._startup_speed_hold_s
      >= self.cfg.startup_forward_success_hold_time_s
    )
    reached_displacement = (
      displacement >= self.cfg.startup_forward_success_min_displacement
    )
    completed = active & reached_speed & reached_displacement
    self._startup_success |= completed
    self.metrics["startup_forward_success"][completed] = 1.0
    self.metrics["startup_forward_latency"][completed] = (
      self._startup_elapsed_s[completed] + dt
    )

    timed_out = active & ~completed
    timed_out &= (
      self._startup_elapsed_s + dt
      >= self.cfg.startup_forward_success_timeout_s
    )
    self._startup_failed |= timed_out
    self.metrics["startup_forward_failed"][timed_out] = 1.0
    self._startup_elapsed_s[active] += dt

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    manual_mask = self._manual_control_enabled[env_ids]
    if torch.any(manual_mask):
      manual_env_ids = env_ids[manual_mask]
      self.vel_command_b[manual_env_ids] = self._manual_command_b[manual_env_ids]
      self.is_heading_env[manual_env_ids] = False
      self.is_standing_env[manual_env_ids] = False
      self.is_straight_env[manual_env_ids] = False
      self.is_startup_forward_env[manual_env_ids] = False
      self.is_startup_forward_reset_env[manual_env_ids] = False
      env_ids = env_ids[~manual_mask]
      if len(env_ids) == 0:
        return

    force_straight_mask_all = getattr(
      self._env, "_force_straight_command_env_mask", None
    )
    if isinstance(force_straight_mask_all, torch.Tensor):
      force_straight_mask = force_straight_mask_all[env_ids]
    else:
      force_straight_mask = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)

    force_turn_all = getattr(self._env, "_force_pure_turn_command_env_mask", None)
    force_lateral_all = getattr(self._env, "_force_pure_lateral_command_env_mask", None)
    force_turn_mask = (
      force_turn_all[env_ids]
      if isinstance(force_turn_all, torch.Tensor)
      else torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    )
    force_lateral_mask = (
      force_lateral_all[env_ids]
      if isinstance(force_lateral_all, torch.Tensor)
      else torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    )
    force_standing_all = getattr(
      self._env, "_force_standing_command_env_mask", None
    )
    force_standing_mask = (
      force_standing_all[env_ids]
      if isinstance(force_standing_all, torch.Tensor)
      else torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    )
    force_startup_forward_all = getattr(
      self._env, "_force_startup_forward_command_env_mask", None
    )
    force_startup_forward_mask = (
      force_startup_forward_all[env_ids]
      if isinstance(force_startup_forward_all, torch.Tensor)
      else torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    )

    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
    self.vel_command_b[env_ids, :] *= (torch.norm(self.vel_command_b[env_ids, :], dim=1) > 0.1).unsqueeze(1)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self.is_straight_env[env_ids] = False
    self.is_startup_forward_env[env_ids] = False
    self.is_startup_forward_reset_env[env_ids] = False

    startup_ratio = (
      self.cfg.rel_startup_forward_envs
      if self.cfg.sample_startup_forward_envs
      else 0.0
    )
    if self.cfg.exclusive_command_modes:
      auto_standing_mask, auto_straight_mask, auto_turn_mask, auto_lateral_mask, (
        auto_startup_forward_mask
      ) = sample_exclusive_command_mode_masks(
        r.uniform_(0.0, 1.0),
        rel_pure_turn_envs=self.cfg.rel_pure_turn_envs,
        rel_pure_lateral_envs=self.cfg.rel_pure_lateral_envs,
        rel_startup_forward_envs=startup_ratio,
        rel_straight_envs=self.cfg.rel_straight_envs,
        rel_standing_envs=self.cfg.rel_standing_envs,
      )
    else:
      auto_standing_mask = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
      pure_mode_draw = r.uniform_(0.0, 1.0)
      auto_turn_mask = pure_mode_draw < self.cfg.rel_pure_turn_envs
      auto_lateral_mask = (
        (pure_mode_draw >= self.cfg.rel_pure_turn_envs)
        & (
          pure_mode_draw
          < self.cfg.rel_pure_turn_envs + self.cfg.rel_pure_lateral_envs
        )
      )
      auto_startup_forward_mask = (
        r.uniform_(0.0, 1.0) < startup_ratio
        if startup_ratio > 0.0
        else torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
      )
      auto_straight_mask = r.uniform_(0.0, 1.0) <= self.cfg.rel_straight_envs

    standing_mask = auto_standing_mask | force_standing_mask
    startup_forward_mask = auto_startup_forward_mask | force_startup_forward_mask
    startup_forward_mask &= ~standing_mask
    pure_turn_mask = auto_turn_mask | force_turn_mask
    pure_turn_mask &= ~standing_mask & ~startup_forward_mask
    pure_lateral_mask = auto_lateral_mask | force_lateral_mask
    pure_lateral_mask &= ~standing_mask & ~startup_forward_mask
    pure_lateral_mask &= ~pure_turn_mask
    straight_mask = auto_straight_mask | force_straight_mask
    straight_mask &= ~standing_mask & ~startup_forward_mask
    straight_mask &= ~pure_turn_mask & ~pure_lateral_mask

    self.is_standing_env[env_ids] = standing_mask
    self.is_heading_env[env_ids] &= ~(
      standing_mask
      | startup_forward_mask
      | pure_turn_mask
      | pure_lateral_mask
      | straight_mask
    )

    pure_turn_ids = env_ids[pure_turn_mask]
    if len(pure_turn_ids) > 0:
      turn = torch.empty(len(pure_turn_ids), device=self.device).uniform_(
        *self.cfg.ranges.ang_vel_z
      )
      turn = torch.where(
        torch.abs(turn) < self.cfg.pure_command_min,
        torch.where(turn >= 0.0, self.cfg.pure_command_min, -self.cfg.pure_command_min),
        turn,
      )
      self.vel_command_b[pure_turn_ids, :] = 0.0
      self.vel_command_b[pure_turn_ids, 2] = turn
      self.is_heading_env[pure_turn_ids] = False
      self.is_standing_env[pure_turn_ids] = False

    pure_lateral_ids = env_ids[pure_lateral_mask]
    if len(pure_lateral_ids) > 0:
      lateral = torch.empty(len(pure_lateral_ids), device=self.device).uniform_(
        *self.cfg.ranges.lin_vel_y
      )
      lateral = torch.where(
        torch.abs(lateral) < self.cfg.pure_command_min,
        torch.where(lateral >= 0.0, self.cfg.pure_command_min, -self.cfg.pure_command_min),
        lateral,
      )
      self.vel_command_b[pure_lateral_ids, :] = 0.0
      self.vel_command_b[pure_lateral_ids, 1] = lateral
      self.is_heading_env[pure_lateral_ids] = False
      self.is_standing_env[pure_lateral_ids] = False

    standing_ids = env_ids[standing_mask]
    if len(standing_ids) > 0:
      self.vel_command_b[standing_ids, :] = 0.0
      self.is_heading_env[standing_ids] = False
      self.is_standing_env[standing_ids] = True
      forced_standing_ids = env_ids[force_standing_mask]
      self.time_left[forced_standing_ids] = self._env.max_episode_length_s

    startup_forward_ids = env_ids[startup_forward_mask]
    if len(startup_forward_ids) > 0:
      speed_range = self.cfg.startup_forward_lin_vel_x
      if speed_range is None:
        speed_range = (
          max(self.cfg.ranges.lin_vel_x[0], 0.0),
          max(self.cfg.ranges.lin_vel_x[1], 0.0),
        )
      startup_speed = torch.empty(len(startup_forward_ids), device=self.device)
      if speed_range[1] > speed_range[0]:
        startup_speed.uniform_(*speed_range)
      else:
        startup_speed.fill_(speed_range[0])
      self.vel_command_b[startup_forward_ids, :] = 0.0
      self.vel_command_b[startup_forward_ids, 0] = startup_speed
      self.is_heading_env[startup_forward_ids] = False
      self.is_standing_env[startup_forward_ids] = False
      self.is_straight_env[startup_forward_ids] = True
      self.is_startup_forward_env[startup_forward_ids] = True
      if self._in_command_reset:
        self.is_startup_forward_reset_env[startup_forward_ids] = True
      self.time_left[startup_forward_ids] = self._env.max_episode_length_s

    straight_env_ids = env_ids[straight_mask]
    if len(straight_env_ids) > 0:
      speed_range = self.cfg.straight_lin_vel_x
      if speed_range is None:
        speed_range = (
          max(self.cfg.ranges.lin_vel_x[0], 0.0),
          max(self.cfg.ranges.lin_vel_x[1], 0.0),
        )
      if speed_range[1] > speed_range[0]:
        straight_speed = torch.empty(len(straight_env_ids), device=self.device)
        self.vel_command_b[straight_env_ids, 0] = straight_speed.uniform_(
          *speed_range
        )
      else:
        self.vel_command_b[straight_env_ids, 0] = speed_range[0]
      self.vel_command_b[straight_env_ids, 1:] = 0.0
      self.is_heading_env[straight_env_ids] = False
      self.is_standing_env[straight_env_ids] = False
      self.is_straight_env[straight_env_ids] = True
      if torch.any(force_straight_mask):
        forced_env_ids = env_ids[force_straight_mask]
        self.time_left[forced_env_ids] = self._env.max_episode_length_s

    self._apply_standing_speed_threshold(env_ids)

    init_vel_mask = r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob
    init_vel_env_ids = env_ids[init_vel_mask]
    if len(init_vel_env_ids) > 0:
      root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
      root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
      lin_vel_b = self.robot.data.root_link_lin_vel_b[init_vel_env_ids]
      lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
      root_lin_vel_w = quat_apply(root_quat, lin_vel_b)
      root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids]
      root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
      root_state = torch.cat(
        [root_pos, root_quat, root_lin_vel_w, root_ang_vel_b], dim=-1
      )
      self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)

  def _update_command(self) -> None:
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      return
    if self.cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      env_ids = (self.is_heading_env & ~self._manual_control_enabled).nonzero(
        as_tuple=False
      ).flatten()
      self.vel_command_b[env_ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error[env_ids],
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
    standing_env_ids = (self.is_standing_env & ~self._manual_control_enabled).nonzero(
      as_tuple=False
    ).flatten()
    self.vel_command_b[standing_env_ids, :] = 0.0
    self._apply_standing_speed_threshold()
    self._update_gait_phase(self._env.step_dt)

  def _apply_standing_speed_threshold(
    self, env_ids: torch.Tensor | None = None
  ) -> None:
    if self.cfg.standing_speed_threshold <= 0.0:
      return
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    if len(env_ids) == 0:
      return
    standing = _standing_command_mask(
      self.vel_command_b[env_ids],
      self.cfg.standing_speed_threshold,
      self.cfg.in_place_turn_linear_threshold,
      self.cfg.in_place_turn_yaw_threshold,
    )
    standing &= ~self.is_startup_forward_env[env_ids]
    standing_ids = env_ids[standing]
    self.vel_command_b[standing_ids] = 0.0
    self.is_standing_env[standing_ids] = True
    self.is_heading_env[standing_ids] = False
    self.is_straight_env[standing_ids] = False

  def _update_gait_phase(self, dt: float) -> None:
    phase_cfg = self.cfg.gait_phase
    if phase_cfg is None:
      return

    _, gait_speed, cadence, _ = commanded_gait_targets(
      self.vel_command_b,
      phase_cfg.cadence_offset,
      phase_cfg.cadence_slope,
      phase_cfg.cadence_range,
      phase_cfg.turning_radius,
      getattr(phase_cfg, "pure_lateral_cadence_scale", 1.0),
      getattr(phase_cfg, "pure_turn_cadence_scale", 1.0),
      getattr(phase_cfg, "command_threshold", 0.06),
      getattr(phase_cfg, "forward_cadence_scale", 1.0),
      getattr(phase_cfg, "backward_cadence_scale", 1.0),
    )
    active = gait_speed >= phase_cfg.command_threshold
    if not phase_cfg.use_kinematic_correction:
      if phase_cfg.restart_at_zero_on_activation:
        newly_active = active & ~self.gait_phase_active
        self.gait_phase = torch.where(
          ~active,
          torch.zeros_like(self.gait_phase),
          torch.where(
            newly_active,
            torch.zeros_like(self.gait_phase),
            torch.remainder(
              self.gait_phase + 0.5 * cadence * dt,
              1.0,
            ),
          ),
        )
      else:
        self.gait_phase = torch.where(
          active,
          torch.remainder(
            self.gait_phase + 0.5 * cadence * dt,
            1.0,
          ),
          torch.zeros_like(self.gait_phase),
        )
      self.gait_phase_active = active
      self.gait_phase_target_cadence = torch.where(
        active, cadence, torch.zeros_like(cadence)
      )
      self.gait_phase_correction_rate = torch.zeros_like(self.gait_phase)
      return

    predicted_phase = torch.remainder(
      self.gait_phase + 0.5 * cadence * dt * active.float(), 1.0
    )

    joint_pos = self.robot.data.joint_pos[:, self._gait_phase_joint_ids]
    default_joint_pos = self.robot.data.default_joint_pos[:, self._gait_phase_joint_ids]
    joint_vel = self.robot.data.joint_vel[:, self._gait_phase_joint_ids]
    physical_pos = (joint_pos - default_joint_pos) * self._gait_phase_joint_signs
    physical_vel = joint_vel * self._gait_phase_joint_signs
    flexion_difference = physical_pos[:, 0] - physical_pos[:, 1]
    flexion_velocity = physical_vel[:, 0] - physical_vel[:, 1]

    normalized_velocity = flexion_velocity / (torch.pi * cadence).clamp_min(1e-6)
    motion_amplitude = torch.sqrt(
      torch.square(flexion_difference) + torch.square(normalized_velocity)
    )
    measured_phase = torch.remainder(
      torch.atan2(flexion_difference, normalized_velocity) / (2.0 * torch.pi), 1.0
    )
    confidence = torch.clamp(
      (motion_amplitude - phase_cfg.min_joint_amplitude)
      / (phase_cfg.full_joint_amplitude - phase_cfg.min_joint_amplitude),
      min=0.0,
      max=1.0,
    )
    phase_error = _circular_phase_error(measured_phase, predicted_phase)
    correction_rate = torch.clamp(
      phase_cfg.correction_gain * confidence * phase_error,
      min=-phase_cfg.max_correction_rate,
      max=phase_cfg.max_correction_rate,
    )
    corrected_phase = torch.remainder(
      predicted_phase + correction_rate * dt * active.float(), 1.0
    )

    stop_boundary = torch.remainder(torch.round(2.0 * corrected_phase) / 2.0, 1.0)
    stop_error = _circular_phase_error(stop_boundary, corrected_phase)
    stop_step = torch.clamp(
      stop_error,
      min=-phase_cfg.stop_correction_rate * dt,
      max=phase_cfg.stop_correction_rate * dt,
    )
    self.gait_phase = torch.where(
      active,
      corrected_phase,
      torch.remainder(corrected_phase + stop_step, 1.0),
    )
    self.gait_phase_active = active
    self.gait_phase_target_cadence = torch.where(
      active, cadence, torch.zeros_like(cadence)
    )
    self.gait_phase_correction_rate = torch.where(
      active, correction_rate, stop_step / max(dt, 1e-6)
    )

  def set_manual_command(
    self,
    command: torch.Tensor | tuple[float, float, float] | list[float],
    env_ids: torch.Tensor | list[int] | None = None,
  ) -> torch.Tensor:
    """Set a manual velocity command in base frame and return the clamped command."""
    target_env_ids = slice(None) if env_ids is None else env_ids
    target_count = self.num_envs if env_ids is None else len(env_ids)
    command_tensor = torch.as_tensor(
      command, device=self.device, dtype=self.vel_command_b.dtype
    )
    if command_tensor.ndim == 1:
      command_tensor = command_tensor.reshape(1, 3).expand(target_count, 3)
    elif command_tensor.shape != (target_count, 3):
      command_tensor = command_tensor.reshape(target_count, 3)
    lower = torch.tensor(
      [
        self.cfg.ranges.lin_vel_x[0],
        self.cfg.ranges.lin_vel_y[0],
        self.cfg.ranges.ang_vel_z[0],
      ],
      device=self.device,
      dtype=self.vel_command_b.dtype,
    )
    upper = torch.tensor(
      [
        self.cfg.ranges.lin_vel_x[1],
        self.cfg.ranges.lin_vel_y[1],
        self.cfg.ranges.ang_vel_z[1],
      ],
      device=self.device,
      dtype=self.vel_command_b.dtype,
    )
    command_tensor = torch.clamp(command_tensor, lower, upper)
    self._manual_command_b[target_env_ids] = command_tensor
    self._manual_control_enabled[target_env_ids] = True
    self.vel_command_b[target_env_ids] = command_tensor
    self.is_standing_env[target_env_ids] = False
    self.is_heading_env[target_env_ids] = False
    self.is_startup_forward_env[target_env_ids] = False
    self.is_startup_forward_reset_env[target_env_ids] = False
    target_ids = (
      torch.arange(self.num_envs, device=self.device)
      if env_ids is None
      else torch.as_tensor(env_ids, device=self.device)
    )
    self._apply_standing_speed_threshold(target_ids)
    return self.vel_command_b[target_env_ids].clone()

  def adjust_manual_command(
    self,
    delta: tuple[float, float, float] | list[float],
    env_ids: torch.Tensor | list[int] | None = None,
  ) -> torch.Tensor:
    """Increment the manual command, clamped to configured command ranges."""
    delta_tensor = torch.as_tensor(
      delta, device=self.device, dtype=self.vel_command_b.dtype
    ).reshape(3)
    target_env_ids = slice(None) if env_ids is None else env_ids
    return self.set_manual_command(
      self._manual_command_b[target_env_ids] + delta_tensor, env_ids
    )

  def zero_manual_command(self, env_ids: torch.Tensor | list[int] | None = None) -> None:
    self.set_manual_command((0.0, 0.0, 0.0), env_ids)

  def _update_manual_command(self) -> None:
    self.vel_command_b[:] = self._manual_command_b
    self._update_gait_phase(self._env.step_dt)

  # GUI.

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str], None] | None = None,
  ) -> None:
    """Create velocity joystick sliders in the Viser viewer."""
    from viser import Icon

    del request_action
    def notify() -> None:
      if on_change is not None:
        on_change()

    ranges = self.cfg.ranges

    axes = [
      ("lin_vel_x", ranges.lin_vel_x[1]),
      ("lin_vel_y", ranges.lin_vel_y[1]),
      ("ang_vel_z", ranges.ang_vel_z[1]),
    ]
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      @enabled.on_update
      def _(_ev) -> None:
        notify()

      for label, max_val in axes:
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=max_val,
          step=0.1,
          min=0.1,
          max=10.0,
        )
        slider = server.gui.add_slider(
          label,
          min=-max_val,
          max=max_val,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value
          notify()

        sliders.append(slider)

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders:
          s.value = 0.0
        notify()

    with server.gui.add_folder("Keyboard"):
      step_lin_x = server.gui.add_slider(
        "Step lin_vel_x",
        initial_value=0.2,
        step=0.05,
        min=0.05,
        max=2.0,
      )
      step_lin_y = server.gui.add_slider(
        "Step lin_vel_y",
        initial_value=0.1,
        step=0.05,
        min=0.05,
        max=2.0,
      )
      step_ang_z = server.gui.add_slider(
        "Step ang_vel_z",
        initial_value=0.2,
        step=0.05,
        min=0.05,
        max=3.14,
      )

      def _apply_delta(delta: tuple[float, float, float]) -> None:
        idx = get_env_idx()
        self.adjust_manual_command(delta, [idx])
        for i, slider in enumerate(sliders):
          slider.value = float(self._manual_command_b[idx, i].item())
        notify()

      key_bindings = [
        ("Forward", "W", lambda: (step_lin_x.value, 0.0, 0.0)),
        ("Backward", "S", lambda: (-step_lin_x.value, 0.0, 0.0)),
        ("Left", "A", lambda: (0.0, step_lin_y.value, 0.0)),
        ("Right", "D", lambda: (0.0, -step_lin_y.value, 0.0)),
        ("Turn left", "Q", lambda: (0.0, 0.0, step_ang_z.value)),
        ("Turn right", "E", lambda: (0.0, 0.0, -step_ang_z.value)),
      ]
      for label, hotkey, make_delta in key_bindings:
        command = server.gui.add_command(
          f"{name.capitalize()} {label}",
          hotkey=hotkey,
          icon=Icon.KEYBOARD,
        )

        @command.on_trigger
        def _(_, _make_delta=make_delta) -> None:
          _apply_delta(_make_delta())

    # Store GUI state for compute() override.
    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx

  def compute(self, dt: float) -> None:
    self._metric_dt = dt
    super().compute(dt)
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, s in enumerate(self._joystick_sliders):
        self.vel_command_b[idx, i] = s.value
      self._apply_standing_speed_threshold(
        torch.tensor([idx], device=self.device, dtype=torch.long)
      )

  # Visualization.

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Draw velocity command and actual velocity arrows."""
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    cmds = self.command.cpu().numpy()
    base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
    base_quat_w = self.robot.data.root_link_quat_w
    base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()
    lin_vel_bs = self.robot.data.root_link_lin_vel_b.cpu().numpy()
    ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

    scale = self.cfg.viz.scale
    z_offset = self.cfg.viz.z_offset

    for batch in env_indices:
      base_pos_w = base_pos_ws[batch]
      base_mat_w = base_mat_ws[batch]
      cmd = cmds[batch]
      lin_vel_b = lin_vel_bs[batch]
      ang_vel_b = ang_vel_bs[batch]

      # Skip if robot appears uninitialized (at origin).
      if np.linalg.norm(base_pos_w) < 1e-6:
        continue

      # Helper to transform local to world coordinates.
      def local_to_world(
        vec: np.ndarray, pos: np.ndarray = base_pos_w, mat: np.ndarray = base_mat_w
      ) -> np.ndarray:
        return pos + mat @ vec

      # Command linear velocity arrow (blue).
      cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      cmd_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
      )
      visualizer.add_arrow(
        cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015
      )

      # Command angular velocity arrow (green).
      cmd_ang_from = cmd_lin_from
      cmd_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, cmd[2]])) * scale
      )
      visualizer.add_arrow(
        cmd_ang_from, cmd_ang_to, color=(0.2, 0.6, 0.2, 0.6), width=0.015
      )

      # Actual linear velocity arrow (cyan).
      act_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      act_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([lin_vel_b[0], lin_vel_b[1], 0])) * scale
      )
      visualizer.add_arrow(
        act_lin_from, act_lin_to, color=(0.0, 0.6, 1.0, 0.7), width=0.015
      )

      # Actual angular velocity arrow (light green).
      act_ang_from = act_lin_from
      act_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, ang_vel_b[2]])) * scale
      )
      visualizer.add_arrow(
        act_ang_from, act_ang_to, color=(0.0, 1.0, 0.4, 0.7), width=0.015
      )


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
  entity_name: str
  heading_command: bool = False
  heading_control_stiffness: float = 1.0
  rel_standing_envs: float = 0.0
  rel_heading_envs: float = 1.0
  rel_straight_envs: float = 0.0
  rel_pure_turn_envs: float = 0.0
  rel_pure_lateral_envs: float = 0.0
  pure_command_min: float = 0.3
  straight_lin_vel_x: tuple[float, float] | None = None
  rel_startup_forward_envs: float = 0.0
  startup_forward_lin_vel_x: tuple[float, float] | None = None
  sample_startup_forward_envs: bool = False
  exclusive_command_modes: bool = False
  startup_forward_success_threshold: float = 0.1
  startup_forward_success_speed_ratio: float = 0.5
  startup_forward_success_hold_time_s: float = 0.2
  startup_forward_success_timeout_s: float = 2.0
  startup_forward_success_min_displacement: float = 0.15
  reset_startup_forward_to_default: bool = False
  init_velocity_prob: float = 0.0
  standing_speed_threshold: float = 0.0
  in_place_turn_linear_threshold: float = 0.08
  in_place_turn_yaw_threshold: float = 0.1
  lin_vel_metrics_std: float = 0.5
  ang_vel_metrics_std: float = 0.5
  gait_phase: AdaptiveGaitPhaseCfg | None = None

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    heading: tuple[float, float] | None = None

  ranges: Ranges

  @dataclass
  class VizCfg:
    z_offset: float = 0.2
    scale: float = 0.5

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)

  def __post_init__(self):
    if not 0.0 <= self.rel_pure_turn_envs <= 1.0:
      raise ValueError("rel_pure_turn_envs must be in [0, 1].")
    if not 0.0 <= self.rel_pure_lateral_envs <= 1.0:
      raise ValueError("rel_pure_lateral_envs must be in [0, 1].")
    if self.rel_pure_turn_envs + self.rel_pure_lateral_envs > 1.0:
      raise ValueError("Pure turn and pure lateral ratios must sum to <= 1.0.")
    if self.pure_command_min < 0.0:
      raise ValueError("pure_command_min must be non-negative.")
    if not 0.0 <= self.rel_startup_forward_envs <= 1.0:
      raise ValueError("rel_startup_forward_envs must be in [0, 1].")
    if self.exclusive_command_modes:
      startup_ratio = (
        self.rel_startup_forward_envs if self.sample_startup_forward_envs else 0.0
      )
      total_ratio = (
        self.rel_standing_envs
        + self.rel_straight_envs
        + self.rel_pure_turn_envs
        + self.rel_pure_lateral_envs
        + startup_ratio
      )
      if total_ratio > 1.0 + 1e-6:
        raise ValueError(
          "Exclusive command-mode ratios must sum to at most 1.0, "
          f"got {total_ratio}."
        )
    if self.startup_forward_success_threshold < 0.0:
      raise ValueError("startup_forward_success_threshold must be non-negative.")
    if not 0.0 <= self.startup_forward_success_speed_ratio <= 1.0:
      raise ValueError(
        "startup_forward_success_speed_ratio must be in [0, 1]."
      )
    if self.startup_forward_success_hold_time_s < 0.0:
      raise ValueError(
        "startup_forward_success_hold_time_s must be non-negative."
      )
    if self.startup_forward_success_timeout_s <= 0.0:
      raise ValueError("startup_forward_success_timeout_s must be positive.")
    if self.startup_forward_success_min_displacement < 0.0:
      raise ValueError(
        "startup_forward_success_min_displacement must be non-negative."
      )
    if self.standing_speed_threshold < 0.0:
      raise ValueError("standing_speed_threshold must be non-negative.")
    if self.in_place_turn_linear_threshold < 0.0:
      raise ValueError("in_place_turn_linear_threshold must be non-negative.")
    if self.in_place_turn_yaw_threshold < 0.0:
      raise ValueError("in_place_turn_yaw_threshold must be non-negative.")
    if self.heading_command and self.ranges.heading is None:
      raise ValueError(
        "The velocity command has heading commands active (heading_command=True) but "
        "the `ranges.heading` parameter is set to None."
      )
    if (
      self.straight_lin_vel_x is not None
      and self.straight_lin_vel_x[0] > self.straight_lin_vel_x[1]
    ):
      raise ValueError("straight_lin_vel_x lower bound must be <= upper bound.")
    if (
      self.startup_forward_lin_vel_x is not None
      and self.startup_forward_lin_vel_x[0] > self.startup_forward_lin_vel_x[1]
    ):
      raise ValueError(
        "startup_forward_lin_vel_x lower bound must be <= upper bound."
      )
