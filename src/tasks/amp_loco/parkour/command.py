"""Parkour-specific commands used by the Yidong AMP tasks.

The command is intentionally implemented against mjlab's public command and
terrain interfaces.  It does not require a second environment framework.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class PoseVelocityCommand(CommandTerm):
  """Generate body-frame velocity commands towards terrain flat patches.

  Plane terrains do not provide flat-patch samples, so they use a short
  forward target relative to the robot pose.  This keeps target-point command
  semantics available for flat smoke/play tasks as well.
  """

  cfg: PoseVelocityCommandCfg

  def __init__(self, cfg: PoseVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot = env.scene[cfg.entity_name]
    self.terrain = env.scene["terrain"]

    shape = (self.num_envs,)
    self.pos_command_w = torch.zeros(*shape, 3, device=self.device)
    self.heading_command_w = torch.zeros(*shape, device=self.device)
    self.pos_command_b = torch.zeros_like(self.pos_command_w)
    self.vel_command_b = torch.zeros(*shape, 3, device=self.device)
    self.max_command_b = torch.zeros_like(self.vel_command_b)
    self.is_standing_env = torch.zeros(*shape, dtype=torch.bool, device=self.device)

    for name in (
      "error_vel_xy",
      "error_vel_yaw",
      "tracking_exp_vel_xy",
      "tracking_exp_vel_yaw",
      "command_nonzero_ratio",
      "target_near_ratio",
      "standing_env_ratio",
      "random_velocity_env_ratio",
    ):
      self.metrics[name] = torch.zeros(*shape, device=self.device)

    # Seed the per-env limits from ``cfg.ranges``.  ``velocity_ranges`` only
    # overrides the terrain types it lists, so a task that leaves it unset
    # (e.g. PT2_stairs) must still get its ``cfg.ranges`` limits here --
    # otherwise ``_resample_command`` builds an all-zero ``max_command_b`` and
    # the linear velocity command is clamped to exactly zero for the whole run.
    self.lin_vel_x_range = torch.zeros(self.num_envs, 2, device=self.device)
    self.lin_vel_y_range = torch.zeros_like(self.lin_vel_x_range)
    self.ang_vel_z_range = torch.zeros_like(self.lin_vel_x_range)
    for limits, tensor in (
      (cfg.ranges.lin_vel_x, self.lin_vel_x_range),
      (cfg.ranges.lin_vel_y, self.lin_vel_y_range),
      (cfg.ranges.ang_vel_z, self.ang_vel_z_range),
    ):
      tensor[:, 0] = limits[0]
      tensor[:, 1] = limits[1]
    self.random_lin_vel_x_range = torch.zeros_like(self.lin_vel_x_range)
    self.random_lin_vel_y_range = torch.zeros_like(self.lin_vel_x_range)
    self.random_ang_vel_z_range = torch.zeros_like(self.lin_vel_x_range)
    self.random_velocity_indices = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.random_lin_vel_x = torch.zeros(*shape, device=self.device)
    self.random_lin_vel_y = torch.zeros(*shape, device=self.device)
    self.random_ang_vel_z = torch.zeros(*shape, device=self.device)

    terrain_cfg = getattr(self.terrain.cfg, "terrain_generator", None)
    terrain_names = list(terrain_cfg.sub_terrains) if terrain_cfg is not None else []
    if cfg.velocity_ranges is not None and terrain_cfg is not None:
      for name, ranges in cfg.velocity_ranges.items():
        if name not in terrain_names:
          raise ValueError(
            f"Velocity range refers to unknown terrain '{name}'. "
            f"Available terrains: {terrain_names}"
          )
        terrain_ids = torch.where(
          self.terrain.terrain_types == terrain_names.index(name)
        )[0]
        self._set_ranges(terrain_ids, ranges)
      for name in cfg.random_velocity_terrain or ():
        if name not in terrain_names:
          raise ValueError(f"Unknown random-velocity terrain '{name}'.")
        self.random_velocity_indices |= (
          self.terrain.terrain_types == terrain_names.index(name)
        )

    self.random_lin_vel_x_range[:, 0] = cfg.ranges.lin_vel_x[0]
    self.random_lin_vel_x_range[:, 1] = cfg.ranges.lin_vel_x[1]
    self.random_lin_vel_y_range[:, 0] = cfg.ranges.lin_vel_y[0]
    self.random_lin_vel_y_range[:, 1] = cfg.ranges.lin_vel_y[1]
    self.random_ang_vel_z_range[:, 0] = cfg.ranges.ang_vel_z[0]
    self.random_ang_vel_z_range[:, 1] = cfg.ranges.ang_vel_z[1]

    flat_patches = getattr(self.terrain, "flat_patches", {})
    if "target" in flat_patches:
      self.valid_targets = flat_patches["target"]
    elif getattr(self.terrain, "terrain_origins", None) is not None:
      # A generated terrain without explicit patches still has safe origins.
      self.valid_targets = self.terrain.terrain_origins.unsqueeze(2)
    else:
      self.valid_targets = None

  def _set_ranges(self, env_ids: torch.Tensor, ranges: dict) -> None:
    self.lin_vel_x_range[env_ids] = torch.tensor(
      ranges["lin_vel_x"], device=self.device
    )
    self.lin_vel_y_range[env_ids] = torch.tensor(
      ranges["lin_vel_y"], device=self.device
    )
    self.ang_vel_z_range[env_ids] = torch.tensor(
      ranges["ang_vel_z"], device=self.device
    )

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b

  @property
  def pose_command(self) -> torch.Tensor:
    return torch.cat((self.pos_command_b[:, :2], self.vel_command_b[:, :1]), dim=-1)

  def _update_metrics(self) -> None:
    episode_length = max(float(self._env.max_episode_length), 1.0)
    step_divisor = max(
      self.cfg.resampling_time_range[1] / max(self._env.step_dt, 1e-6), 1.0
    )
    root_lin = self.robot.data.root_link_lin_vel_b[:, :2]
    root_yaw = self.robot.data.root_link_ang_vel_b[:, 2]
    self.metrics["error_vel_xy"] += torch.linalg.vector_norm(
      self.vel_command_b[:, :2] - root_lin, dim=-1
    ) / step_divisor
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - root_yaw) / step_divisor
    )
    self.metrics["tracking_exp_vel_xy"] += torch.exp(
      -torch.sum(torch.square(self.vel_command_b[:, :2] - root_lin), dim=-1)
      / self.cfg.lin_vel_metrics_std**2
    ) / episode_length
    self.metrics["tracking_exp_vel_yaw"] += torch.exp(
      -torch.square(self.vel_command_b[:, 2] - root_yaw)
      / self.cfg.ang_vel_metrics_std**2
    ) / episode_length
    target_dist = torch.linalg.vector_norm(
      (self.pos_command_w - self.robot.data.root_link_pos_w)[:, :2], dim=-1
    )
    active = (torch.linalg.vector_norm(self.vel_command_b[:, :2], dim=-1) > 1e-6) | (
      torch.abs(self.vel_command_b[:, 2]) > 1e-6
    )
    self.metrics["command_nonzero_ratio"] += active.float() / episode_length
    self.metrics["target_near_ratio"] += (
      target_dist <= self.cfg.target_dis_threshold
    ).float() / episode_length
    self.metrics["standing_env_ratio"] += self.is_standing_env.float() / episode_length
    self.metrics["random_velocity_env_ratio"] += (
      self.random_velocity_indices.float() / episode_length
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.valid_targets is None:
      heading = self.robot.data.heading_w[env_ids]
      forward = torch.stack(
        (torch.cos(heading), torch.sin(heading), torch.zeros_like(heading)), dim=-1
      )
      self.pos_command_w[env_ids] = (
        self.robot.data.root_link_pos_w[env_ids]
        + self.cfg.fallback_target_distance * forward
      )
    else:
      target_ids = torch.randint(
        self.valid_targets.shape[2], (len(env_ids),), device=self.device
      )
      self.pos_command_w[env_ids] = self.valid_targets[
        self.terrain.terrain_levels[env_ids],
        self.terrain.terrain_types[env_ids],
        target_ids,
      ]

    random = torch.rand(len(env_ids), 3, device=self.device)
    ranges = torch.stack((self.lin_vel_x_range, self.lin_vel_y_range, self.ang_vel_z_range), dim=1)
    self.max_command_b[env_ids] = ranges[env_ids, :, 0] + random * (
      ranges[env_ids, :, 1] - ranges[env_ids, :, 0]
    )
    self.is_standing_env[env_ids] = (
      torch.rand(len(env_ids), device=self.device) <= self.cfg.rel_standing_envs
    )
    random_ids = env_ids[self.random_velocity_indices[env_ids]]
    if len(random_ids):
      random_ranges = torch.stack(
        (
          self.random_lin_vel_x_range[random_ids],
          self.random_lin_vel_y_range[random_ids],
          self.random_ang_vel_z_range[random_ids],
        ),
        dim=1,
      )
      sampled = random_ranges[:, :, 0] + torch.rand(
        len(random_ids), 3, device=self.device
      ) * (random_ranges[:, :, 1] - random_ranges[:, :, 0])
      sampled[:, 2] *= (torch.abs(sampled[:, 2]) > 0.5).float()
      self.random_lin_vel_x[random_ids] = sampled[:, 0]
      self.random_lin_vel_y[random_ids] = sampled[:, 1]
      self.random_ang_vel_z[random_ids] = sampled[:, 2]

  def _update_command(self) -> None:
    target_vec = self.pos_command_w - self.robot.data.root_link_pos_w
    target_dist = torch.linalg.vector_norm(target_vec[:, :2], dim=-1)
    self.pos_command_b[:] = quat_apply_inverse(
      yaw_quat(self.robot.data.root_link_quat_w), target_vec
    )
    self.vel_command_b[:, :2] = (
      self.pos_command_b[:, :2] * self.cfg.velocity_control_stiffness
    )
    target_heading = torch.atan2(target_vec[:, 1], target_vec[:, 0])
    self.vel_command_b[:, 2] = wrap_to_pi(
      target_heading - self.robot.data.heading_w
    ) * self.cfg.heading_control_stiffness

    max_xy = self.max_command_b[:, :2].abs()
    if self.cfg.only_positive_lin_vel_x:
      self.vel_command_b[:, 0] = torch.minimum(
        torch.maximum(self.vel_command_b[:, 0], torch.zeros_like(max_xy[:, 0])),
        max_xy[:, 0],
      )
    else:
      self.vel_command_b[:, 0] = torch.minimum(
        torch.maximum(self.vel_command_b[:, 0], -max_xy[:, 0]), max_xy[:, 0]
      )
    self.vel_command_b[:, 1] = torch.minimum(
      torch.maximum(self.vel_command_b[:, 1], -max_xy[:, 1]), max_xy[:, 1]
    )
    self.vel_command_b[:, 2] = torch.clamp(
      self.vel_command_b[:, 2],
      self.cfg.ranges.ang_vel_z[0],
      self.cfg.ranges.ang_vel_z[1],
    )

    active = target_dist > self.cfg.target_dis_threshold
    self.vel_command_b *= active.unsqueeze(-1)
    self.vel_command_b[:, :2] *= (
      torch.linalg.vector_norm(self.vel_command_b[:, :2], dim=-1)
      > self.cfg.lin_vel_threshold
    ).unsqueeze(-1)
    self.vel_command_b[:, 2] *= (
      torch.abs(self.vel_command_b[:, 2]) > self.cfg.ang_vel_threshold
    )
    self.vel_command_b[self.is_standing_env] = 0.0
    random_ids = self.random_velocity_indices.nonzero(as_tuple=False).flatten()
    if len(random_ids):
      self.vel_command_b[random_ids] = torch.stack(
        (
          self.random_lin_vel_x[random_ids],
          self.random_lin_vel_y[random_ids],
          self.random_ang_vel_z[random_ids],
        ),
        dim=-1,
      )

  def __str__(self) -> str:
    return (
      "PoseVelocityCommand:\n"
      f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
      f"\tResampling time range: {self.cfg.resampling_time_range}"
    )


@dataclass(kw_only=True)
class PoseVelocityCommandCfg(CommandTermCfg):
  """Configuration for :class:`PoseVelocityCommand`."""

  class_type: type = PoseVelocityCommand
  entity_name: str = MISSING
  velocity_control_stiffness: float = 1.0
  heading_control_stiffness: float = 1.0
  only_positive_lin_vel_x: bool = False

  @dataclass(kw_only=True)
  class Ranges:
    lin_vel_x: tuple[float, float] = MISSING
    lin_vel_y: tuple[float, float] = MISSING
    ang_vel_z: tuple[float, float] = MISSING

  ranges: Ranges = MISSING
  random_velocity_terrain: list[str] | None = None
  velocity_ranges: dict[str, dict[str, tuple[float, float]]] | None = None
  lin_vel_threshold: float = 0.15
  ang_vel_threshold: float = 0.15
  lin_vel_metrics_std: float = 0.5
  ang_vel_metrics_std: float = 0.5
  rel_standing_envs: float = 0.0
  target_dis_threshold: float = 0.2
  fallback_target_distance: float = 3.0
  patch_vis: bool = False

  def build(self, env: ManagerBasedRlEnv) -> PoseVelocityCommand:
    return self.class_type(self, env)
