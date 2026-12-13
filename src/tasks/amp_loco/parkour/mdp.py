"""Small parkour MDP surface used by the Yidong tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, sample_uniform

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


def root_height_below_env_origin_minimum(
  env: ManagerBasedRlEnv,
  minimum_height: float,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Terminate when root height drops below the terrain-relative minimum."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain_base_height = torch.clamp(env.scene.env_origins[:, 2], max=0.0)
  return asset.data.root_link_pos_w[:, 2] - terrain_base_height < minimum_height


def heading_error(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Penalize the magnitude of the commanded yaw rate."""
  return torch.abs(env.command_manager.get_command(command_name)[:, 2])


def feet_orientation_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
  contact_force_threshold: float = 1.0,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  quats = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
  gravity = asset.data.gravity_vec_w[:, None, :].expand(-1, quats.shape[1], -1)
  projected = quat_apply_inverse(quats.reshape(-1, 4), gravity.reshape(-1, 3))
  error = torch.linalg.vector_norm(projected[:, :2].reshape(env.num_envs, -1, 2), dim=-1)
  contact = torch.max(
    torch.linalg.vector_norm(sensor.data.force_history, dim=-1), dim=2
  ).values > contact_force_threshold
  return torch.sum(error * contact.float(), dim=1)


def feet_at_plane(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str,
  left_height_scanner_name: str,
  right_height_scanner_name: str,
  asset_cfg: SceneEntityCfg,
  height_offset: float = 0.035,
  contact_force_threshold: float = 1.0,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  contact = torch.max(
    torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2
  ).values > contact_force_threshold
  left = env.scene[left_height_scanner_name]
  right = env.scene[right_height_scanner_name]
  left_hit = torch.where(
    left.data.distances < 0.0, 0.0, left.data.hit_pos_w[..., 2]
  )
  right_hit = torch.where(
    right.data.distances < 0.0, 0.0, right.data.hit_pos_w[..., 2]
  )
  body_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
  left_reward = torch.clamp(
    body_z[:, 0:1] - left_hit - height_offset, min=0.0, max=0.3
  ) * contact[:, 0:1].float()
  right_reward = torch.clamp(
    body_z[:, 1:2] - right_hit - height_offset, min=0.0, max=0.3
  ) * contact[:, 1:2].float()
  return left_reward.sum(dim=-1) + right_reward.sum(dim=-1)


def volume_points_penetration(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  tolerance: float = 0.0,
) -> torch.Tensor:
  sensor = env.scene.sensors[sensor_name]
  penetration = sensor.data.penetration_offset.reshape(env.num_envs, -1, 3)
  points_vel = sensor.data.points_vel_w.reshape(env.num_envs, -1, 3)
  depth = torch.linalg.vector_norm(penetration, dim=-1)
  speed = torch.linalg.vector_norm(points_vel, dim=-1)
  return torch.sum((depth > tolerance).float() * (speed + 1e-6) * depth, dim=-1)


def _joint_actuator_torque(asset: Entity, joint_vel: torch.Tensor) -> torch.Tensor:
  """Return actuator effort in joint space across supported mjlab versions.

  Newer mjlab releases expose ``qfrc_actuator`` directly.  mjlab 1.2 only
  exposes actuation-space ``actuator_force``, so reconstruct the joint-space
  vector from each joint actuator's target/control index mapping.
  """
  qfrc_actuator = getattr(asset.data, "qfrc_actuator", None)
  if qfrc_actuator is not None:
    return qfrc_actuator

  actuator_force = getattr(asset.data, "actuator_force", None)
  if actuator_force is None:
    raise AttributeError(
      "mjlab EntityData must provide qfrc_actuator or actuator_force for "
      "motors_power_square"
    )

  joint_torque = torch.zeros_like(joint_vel)
  mapped = False
  for actuator in getattr(asset, "actuators", ()):
    if getattr(actuator, "transmission_type", "joint") != "joint":
      continue
    target_ids = getattr(actuator, "target_ids", None)
    ctrl_ids = getattr(actuator, "ctrl_ids", None)
    if target_ids is None or ctrl_ids is None:
      continue
    target_ids = torch.as_tensor(
      target_ids, device=joint_torque.device, dtype=torch.long
    ).flatten()
    ctrl_ids = torch.as_tensor(
      ctrl_ids, device=actuator_force.device, dtype=torch.long
    ).flatten()
    if target_ids.numel() == 0 or ctrl_ids.numel() == 0:
      continue
    if ctrl_ids.numel() == 1 and target_ids.numel() > 1:
      # This is uncommon for joint transmissions, but preserves a scalar
      # control value for custom grouped actuators.
      joint_torque[:, target_ids] += actuator_force[:, ctrl_ids]
    elif target_ids.numel() == ctrl_ids.numel():
      joint_torque[:, target_ids] += actuator_force[:, ctrl_ids]
    else:
      raise ValueError(
        "Joint actuator target/control index counts differ: "
        f"{target_ids.numel()} targets vs {ctrl_ids.numel()} controls"
      )
    mapped = True

  # A few simple entities expose one actuation value per joint but do not keep
  # actuator objects; in that case the two vectors are already aligned.
  if not mapped and actuator_force.shape[-1] == joint_vel.shape[-1]:
    joint_torque = actuator_force
    mapped = True
  if not mapped:
    raise RuntimeError(
      "Could not map mjlab actuator_force values into the entity joint vector"
    )
  return joint_torque


def motors_power_square(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  normalize_by_stiffness: bool = True,
  normalize_by_num_joints: bool = False,
) -> torch.Tensor:
  """Penalize squared electrical work for selected joints."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_vel = asset.data.joint_vel
  power = _joint_actuator_torque(asset, joint_vel) * joint_vel
  if normalize_by_stiffness:
    # Actuator target IDs refer to the complete joint vector. Apply the
    # normalization before selecting the configured subset so both an explicit
    # list and ``slice(None)`` behave identically.
    stiffness = torch.ones(
      power.shape[-1], device=power.device, dtype=power.dtype
    )
    for actuator in getattr(asset, "actuators", ()):
      if getattr(actuator, "transmission_type", "joint") != "joint":
        continue
      base_actuator = actuator
      while hasattr(base_actuator, "base_actuator"):
        base_actuator = base_actuator.base_actuator
      target_ids = getattr(actuator, "target_ids", None)
      value = getattr(getattr(base_actuator, "cfg", None), "stiffness", None)
      if target_ids is not None and value is not None:
        ids = torch.as_tensor(target_ids, device=power.device, dtype=torch.long)
        stiffness[ids] = torch.as_tensor(value, device=power.device, dtype=power.dtype)
    power = power / stiffness.clamp_min(1e-6)
  power = power[:, asset_cfg.joint_ids]
  result = torch.sum(torch.square(power), dim=-1)
  if normalize_by_num_joints and power.shape[-1]:
    result = result / power.shape[-1]
  return result


def undesired_contacts(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
  return (torch.max(force, dim=2).values > threshold).float().sum(dim=1)


def tracking_exp_vel(
  env: ManagerBasedRlEnv,
  env_ids: Sequence[int] | torch.Tensor,
  lin_vel_threshold: tuple[float, float] = (0.3, 0.6),
  ang_vel_threshold: tuple[float, float] = (0.3, 0.5),
  command_name: str = "base_velocity",
) -> torch.Tensor:
  """Advance terrain levels when velocity tracking remains reliable."""
  terrain = env.scene.terrain
  if terrain is None:
    return torch.zeros((), device=env.device)

  # The first reset happens before command and root-state reset events.  Their
  # initial zero state would otherwise look like perfect tracking and promote
  # every environment from level 0 immediately.
  if getattr(env, "common_step_counter", 0) == 0:
    return torch.mean(terrain.terrain_levels.float())

  if isinstance(env_ids, slice):
    start = 0 if env_ids.start is None else env_ids.start
    stop = env.num_envs if env_ids.stop is None else env_ids.stop
    ids = torch.arange(start, stop, device=env.device, dtype=torch.long)
  else:
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)

  # Robustness-only episodes must not change locomotion terrain difficulty.
  # Fixed delayed-reset environments are excluded while their delay is active;
  # runtime airborne masks are excluded while the disturbance is active.
  blocked = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for owner, attr in (
    (env, "_delay_reward_mask"),
    (getattr(env, "termination_manager", None), "_delay_env_mask"),
    (getattr(env, "termination_manager", None), "_runtime_delay_env_mask"),
  ):
    mask = getattr(owner, attr, None) if owner is not None else None
    if attr == "_delay_env_mask" and isinstance(mask, torch.Tensor):
      counters = getattr(owner, "_delay_counters", None)
      if isinstance(counters, torch.Tensor) and counters.shape == blocked.shape:
        # This mask identifies the fixed subset eligible for delayed resets;
        # only environments with an active delay counter are blocked now.
        mask = mask & (counters > 0)
    if isinstance(mask, torch.Tensor) and mask.shape == blocked.shape:
      blocked |= mask.to(device=env.device, dtype=torch.bool)
  ids = ids[~blocked[ids]]
  if ids.numel() == 0:
    return torch.mean(terrain.terrain_levels.float())

  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None, f"Command '{command_name}' not found."
  if {"tracking_exp_vel_xy", "tracking_exp_vel_yaw"}.issubset(command_term.metrics):
    linear = command_term.metrics["tracking_exp_vel_xy"][ids]
    angular = command_term.metrics["tracking_exp_vel_yaw"][ids]
  else:
    # Keep compatibility with older command terms.  New UniformVelocityCommand
    # instances expose the accumulated metrics above and use this path only
    # when a custom command has not implemented them.
    command = env.command_manager.get_command(command_name)
    assert command is not None
    robot = env.scene["robot"]
    linear_error = torch.sum(
      torch.square(command[ids, :2] - robot.data.root_link_lin_vel_b[ids, :2]),
      dim=-1,
    )
    angular_error = torch.square(
      command[ids, 2] - robot.data.root_link_ang_vel_b[ids, 2]
    )
    cfg = getattr(command_term, "cfg", None)
    lin_std = float(getattr(cfg, "lin_vel_metrics_std", 0.5))
    ang_std = float(getattr(cfg, "ang_vel_metrics_std", 0.5))
    linear = torch.exp(-linear_error / lin_std**2)
    angular = torch.exp(-angular_error / ang_std**2)
  move_up = (linear > lin_vel_threshold[1]) & (angular > ang_vel_threshold[1])
  move_down = (linear < lin_vel_threshold[0]) & ~move_up
  terrain.update_env_origins(ids, move_up, move_down)
  return torch.mean(terrain.terrain_levels.float())


def mean_terrain_level(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return the current mean terrain row for TensorBoard episode metrics."""
  terrain = env.scene.terrain
  if terrain is None:
    return torch.zeros(env.num_envs, device=env.device)
  return terrain.terrain_levels.float().mean().expand(env.num_envs)


def normalized_mean_terrain_level(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return mean terrain difficulty normalized to ``[0, 1]`` for logging."""
  terrain = env.scene.terrain
  if terrain is None:
    return torch.zeros(env.num_envs, device=env.device)
  denominator = max(int(terrain.max_terrain_level) - 1, 1)
  value = terrain.terrain_levels.float().mean() / denominator
  return value.clamp(0.0, 1.0).expand(env.num_envs)


def randomize_rigid_body_material(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  static_friction_range: tuple[float, float] = (0.3, 1.0),
  dynamic_friction_range: tuple[float, float] = (0.3, 1.0),
  make_consistent: bool = True,
) -> None:
  ranges = (
    min(static_friction_range[0], dynamic_friction_range[0]),
    max(static_friction_range[1], dynamic_friction_range[1]),
  )
  dr.geom_friction(
    env=env,
    env_ids=env_ids,
    ranges=ranges,
    operation="abs",
    asset_cfg=asset_cfg,
    shared_random=make_consistent,
  )


def push_by_setting_velocity_without_stand(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  velocity_range: dict[str, tuple[float, float]],
  command_name: str,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  velocity_threshold: float = 0.15,
) -> None:
  """Apply an instantaneous push only while a command is active."""
  asset: Entity = env.scene[asset_cfg.name]
  velocities = asset.data.root_link_vel_w[env_ids]
  keys = ("x", "y", "z", "roll", "pitch", "yaw")
  ranges = torch.tensor(
    [velocity_range.get(key, (0.0, 0.0)) for key in keys], device=env.device
  )
  delta = sample_uniform(
    ranges[:, 0], ranges[:, 1], velocities.shape, device=env.device
  )
  command = env.command_manager.get_command(command_name)[env_ids]
  active = (
    (torch.linalg.vector_norm(command[:, :2], dim=-1) > velocity_threshold)
    | (torch.abs(command[:, 2]) > velocity_threshold)
  ).float().unsqueeze(-1)
  asset.write_root_link_velocity_to_sim(
    velocities + delta * active,
    env_ids=env_ids,
  )


def register_virtual_obstacle_to_sensor(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  sensor_cfgs: SceneEntityCfg,
) -> None:
  """Connect generated terrain virtual obstacles to compatible sensors."""
  del env_ids
  terrain = env.scene.terrain
  obstacles = getattr(terrain, "virtual_obstacles", {}) if terrain is not None else {}
  sensor = env.scene.sensors[sensor_cfgs.name]
  register = getattr(sensor, "register_virtual_obstacles", None)
  if callable(register):
    register(obstacles)
