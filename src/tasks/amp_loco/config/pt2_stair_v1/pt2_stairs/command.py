"""Target-point velocity command with PT2's adaptive gait phase.

``PoseVelocityCommand`` (used by ``yidong_watch_v1``) turns a terrain target
point into a body-frame velocity command, but it has no gait-phase oscillator.
PT2's gait supervision lives in ``UniformVelocityCommand``'s ``gait_phase``
field.  This subclass re-uses the pose-command target logic and ports the same
phase oscillator, so ``PT2_stairs`` can keep phase observations/rewards while
switching to target-point tracking.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.tasks.amp_loco.parkour.command import (
  PoseVelocityCommand,
  PoseVelocityCommandCfg,
)
from src.tasks.velocity.mdp.velocity_command import (
  AdaptiveGaitPhaseCfg,
  commanded_gait_targets,
)


def _circular_phase_error(
  target_phase: torch.Tensor, current_phase: torch.Tensor
) -> torch.Tensor:
  return torch.remainder(target_phase - current_phase + 0.5, 1.0) - 0.5


class Pt2PoseVelocityCommand(PoseVelocityCommand):
  """Target-point command + the PT2 adaptive gait phase."""

  cfg: Pt2PoseVelocityCommandCfg

  def __init__(self, cfg: Pt2PoseVelocityCommandCfg, env):
    super().__init__(cfg, env)
    self.gait_phase = torch.zeros(self.num_envs, device=self.device)
    self.gait_phase_active = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.gait_phase_target_cadence = torch.zeros_like(self.gait_phase)
    self.gait_phase_correction_rate = torch.zeros_like(self.gait_phase)
    self._gait_phase_joint_ids: list[int] = []
    self._gait_phase_joint_signs = torch.empty(0, device=self.device)

    phase_cfg = cfg.gait_phase
    if phase_cfg is not None and phase_cfg.use_kinematic_correction:
      joint_ids, _ = self.robot.find_joints(
        phase_cfg.kinematic_joint_names, preserve_order=True
      )
      if len(joint_ids) != 2:
        raise ValueError("Adaptive gait phase requires two kinematic joints.")
      self._gait_phase_joint_ids = joint_ids
      self._gait_phase_joint_signs = torch.tensor(
        phase_cfg.kinematic_joint_signs,
        device=self.device,
        dtype=torch.float32,
      )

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

  def reset(self, env_ids=None):
    if env_ids is None or isinstance(env_ids, slice):
      ids = torch.arange(self.num_envs, device=self.device)
    else:
      ids = env_ids
    extras = super().reset(ids)
    phase_cfg = self.cfg.gait_phase
    if phase_cfg is not None:
      if phase_cfg.restart_at_zero_on_activation:
        self.gait_phase[ids] = 0.0
      else:
        support_boundary = torch.randint(
          0, 2, (len(ids),), device=self.device
        )
        self.gait_phase[ids] = 0.5 * support_boundary.to(self.gait_phase.dtype)
    else:
      self.gait_phase[ids] = 0.0
    self.gait_phase_active[ids] = False
    self.gait_phase_target_cadence[ids] = 0.0
    self.gait_phase_correction_rate[ids] = 0.0
    return extras

  def _update_command(self) -> None:
    super()._update_command()
    dt = getattr(self, "_compute_dt", self._env.step_dt)
    if dt > 0.0:
      self._update_gait_phase(dt)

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
            torch.remainder(self.gait_phase + 0.5 * cadence * dt, 1.0),
          ),
        )
      else:
        self.gait_phase = torch.where(
          active,
          torch.remainder(self.gait_phase + 0.5 * cadence * dt, 1.0),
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
    default_joint_pos = self.robot.data.default_joint_pos[
      :, self._gait_phase_joint_ids
    ]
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


@dataclass(kw_only=True)
class Pt2PoseVelocityCommandCfg(PoseVelocityCommandCfg):
  """Pose command config with an optional PT2 gait-phase oscillator."""

  class_type: type = Pt2PoseVelocityCommand
  gait_phase: AdaptiveGaitPhaseCfg | None = None


__all__ = ["Pt2PoseVelocityCommand", "Pt2PoseVelocityCommandCfg"]
