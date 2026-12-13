"""Body and standing stability rewards for MOBO actor-new."""

from __future__ import annotations

from collections.abc import Callable
import math

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_apply,
  quat_apply_inverse,
)


def _command(env, name: str = "twist") -> torch.Tensor:
  command = env.command_manager.get_command(name)
  assert command is not None
  return command


def moving_mask(env, command_name: str = "twist", threshold: float = 0.1) -> torch.Tensor:
  command = _command(env, command_name)
  return (torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) > threshold


def torso_orientation_l2(env, asset_cfg: SceneEntityCfg, standing_pitch: float = 0.0,
                         command_name: str = "twist") -> torch.Tensor:
  """Penalize tilt, optionally relative to a forward lean while standing."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  gravity_b = quat_apply_inverse(quat, asset.data.gravity_vec_w)
  pitch_error = gravity_b[:, 0]
  if standing_pitch != 0.0:
    standing_error = (
      math.cos(standing_pitch) * gravity_b[:, 0]
      + math.sin(standing_pitch) * gravity_b[:, 2]
    )
    pitch_error = torch.where(moving_mask(env, command_name), pitch_error, standing_error)
  return torch.square(pitch_error) + torch.square(gravity_b[:, 1])


def torso_ang_vel_xy_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  vel_w = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
  return torch.sum(torch.square(quat_apply_inverse(quat, vel_w)[:, :2]), dim=1)


def torso_roll_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  return torch.square(quat_apply_inverse(quat, asset.data.gravity_vec_w)[:, 1])


def torso_roll_ang_vel_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  vel_w = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
  return torch.square(quat_apply_inverse(quat, vel_w)[:, 0])


def stand_torso_pitch_l2(env, asset_cfg: SceneEntityCfg, command_name: str = "twist",
                         target_pitch: float = 0.0) -> torch.Tensor:
  """Penalize standing pitch relative to a target angle in radians."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  gravity_b = quat_apply_inverse(quat, asset.data.gravity_vec_w)
  pitch_error = (
    math.cos(target_pitch) * gravity_b[:, 0]
    + math.sin(target_pitch) * gravity_b[:, 2]
  )
  return torch.square(pitch_error) * (~moving_mask(env, command_name)).float()


def stand_root_height_tracking_exp(
  env,
  asset_cfg: SceneEntityCfg,
  target_height: float,
  std: float,
  command_name: str = "twist",
  command_threshold: float = 0.1,
  ground_height_fn: Callable | None = None,
) -> torch.Tensor:
  """Track root height above ground only while a standing command is active.

  Flat terrain uses the environment origin as ground level. Generated terrain
  can supply a query for the surface height at the root's current XY position.
  """
  if std <= 0.0:
    raise ValueError("Standing height tracking std must be positive.")

  position = env.scene[asset_cfg.name].data.root_link_pos_w
  ground = (
    env.scene.env_origins[:, 2]
    if ground_height_fn is None
    else ground_height_fn(env, position)
  )
  height = position[:, 2] - ground
  reward = torch.exp(-torch.square((height - target_height) / std))
  standing = ~moving_mask(env, command_name, threshold=command_threshold)
  return torch.where(standing & torch.isfinite(height), reward, torch.zeros_like(reward))


def torso_pitch_tracking_exp(
  env,
  asset_cfg: SceneEntityCfg,
  speed_threshold: float,
  moving_pitch: float,
  std: float,
  standing_pitch: float = 0.0,
) -> torch.Tensor:
  """Track pitch selected by the actual root velocity along body-frame X.

  Above ``speed_threshold`` in either direction, target ``moving_pitch``;
  otherwise target ``standing_pitch``, including at the threshold. Positive
  pitch tilts the body's up axis towards its forward (+X) axis. Angles are
  in radians.
  """
  if speed_threshold < 0.0:
    raise ValueError("Pitch tracking speed_threshold must be non-negative.")
  if std <= 0.0:
    raise ValueError("Pitch tracking std must be positive.")

  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  _, pitch, _ = euler_xyz_from_quat(quat)
  moving = asset.data.root_link_lin_vel_b[:, 0].abs() > speed_threshold
  target_pitch = torch.where(moving, moving_pitch, standing_pitch)
  return torch.exp(-torch.square((pitch - target_pitch) / std))


def _yaw_command_gate(command: torch.Tensor, minimum_yaw_command: float | None,
                      maximum_yaw_command: float | None) -> torch.Tensor:
  """Select environments by the magnitude of their commanded yaw rate.

  ``minimum_yaw_command`` keeps environments whose ``|yaw command|`` reaches the
  value, ``maximum_yaw_command`` keeps those strictly below it.  ``None`` leaves
  that side unbounded, so ``None`` for both accepts every environment.
  """
  yaw_command = torch.abs(command[:, 2])
  gate = torch.ones_like(yaw_command, dtype=torch.bool)
  if minimum_yaw_command is not None:
    gate = gate & (yaw_command >= minimum_yaw_command)
  if maximum_yaw_command is not None:
    gate = gate & (yaw_command < maximum_yaw_command)
  return gate


def zero_command_joint_l2(env, asset_cfg: SceneEntityCfg, command_name: str = "twist",
                          threshold: float = 0.05,
                          minimum_yaw_command: float | None = None,
                          maximum_yaw_command: float | None = None) -> torch.Tensor:
  """Penalize joint deviation from the default pose while standing still.

  The default gate is the total command magnitude being below ``threshold``.
  Passing ``minimum_yaw_command``/``maximum_yaw_command`` replaces that gate with
  a commanded yaw-rate interval, which lets the same pose penalty target a
  specific turn-rate regime instead of only the standing one.
  """
  asset: Entity = env.scene[asset_cfg.name]
  default = asset.data.default_joint_pos
  assert default is not None
  error = asset.data.joint_pos[:, asset_cfg.joint_ids] - default[:, asset_cfg.joint_ids]
  command = _command(env, command_name)
  if minimum_yaw_command is None and maximum_yaw_command is None:
    magnitude = torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    gate = magnitude < threshold
  else:
    gate = _yaw_command_gate(command, minimum_yaw_command, maximum_yaw_command)
  return torch.sum(torch.square(error), dim=1) * gate.float()


def _feet_positions_b(asset: Entity, feet_cfg: SceneEntityCfg) -> torch.Tensor:
  pos_w = asset.data.body_link_pos_w[:, feet_cfg.body_ids, :]
  relative = pos_w - asset.data.root_link_pos_w.unsqueeze(1)
  quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, len(feet_cfg.body_ids), -1)
  return quat_apply_inverse(quat, relative)


def stand_feet_heading_l2(env, feet_cfg: SceneEntityCfg, command_name: str = "twist",
                          threshold: float = 0.05) -> torch.Tensor:
  asset: Entity = env.scene[feet_cfg.name]
  foot_quat = asset.data.body_link_quat_w[:, feet_cfg.body_ids]
  forward = torch.zeros((*foot_quat.shape[:-1], 3), device=env.device, dtype=foot_quat.dtype)
  forward[..., 0] = 1.0
  foot_forward_w = quat_apply(foot_quat, forward)
  pelvis_quat = asset.data.root_link_quat_w.unsqueeze(1).expand_as(foot_quat)
  foot_forward_b = quat_apply_inverse(pelvis_quat, foot_forward_w)
  error = torch.atan2(foot_forward_b[..., 1], foot_forward_b[..., 0])
  command = _command(env, command_name)
  magnitude = torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  return torch.sum(torch.square(error), dim=1) * (magnitude < threshold).float()


def _stable_weight(env, sensor_name: str, torso_cfg: SceneEntityCfg, command_name: str,
                   command_threshold: float, planar_speed_scale: float,
                   torso_ang_vel_scale: float, contact_force_threshold: float) -> torch.Tensor:
  asset: Entity = env.scene[torso_cfg.name]
  command = _command(env, command_name)
  command_mag = torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  planar_speed = torch.linalg.vector_norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
  quat = asset.data.body_link_quat_w[:, torso_cfg.body_ids, :].squeeze(1)
  ang_vel = asset.data.body_link_ang_vel_w[:, torso_cfg.body_ids, :].squeeze(1)
  torso_speed = torch.linalg.vector_norm(quat_apply_inverse(quat, ang_vel)[:, :2], dim=1)
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force_history is not None
  peak_force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1).amax(dim=2)
  double_support = torch.all(peak_force > contact_force_threshold, dim=1)
  weight = torch.exp(-torch.square(planar_speed / planar_speed_scale))
  weight *= torch.exp(-torch.square(torso_speed / torso_ang_vel_scale))
  return (command_mag < command_threshold).float() * double_support.float() * weight


def stable_stand_hip_roll_norm(env, asset_cfg: SceneEntityCfg, torso_cfg: SceneEntityCfg,
                               sensor_name: str, command_name: str = "twist",
                               command_threshold: float = 0.1, planar_speed_scale: float = 0.2,
                               torso_ang_vel_scale: float = 0.5, contact_force_threshold: float = 5.0) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  default = asset.data.default_joint_pos
  assert default is not None
  error = asset.data.joint_pos[:, asset_cfg.joint_ids] - default[:, asset_cfg.joint_ids]
  weight = _stable_weight(env, sensor_name, torso_cfg, command_name, command_threshold,
                          planar_speed_scale, torso_ang_vel_scale, contact_force_threshold)
  return torch.linalg.vector_norm(error, dim=1) * weight


def stable_stand_feet_fore_aft_l1(env, feet_cfg: SceneEntityCfg, torso_cfg: SceneEntityCfg,
                                  sensor_name: str, position_deadband: float = 0.02,
                                  command_name: str = "twist", command_threshold: float = 0.1,
                                  planar_speed_scale: float = 0.2, torso_ang_vel_scale: float = 0.5,
                                  contact_force_threshold: float = 5.0) -> torch.Tensor:
  feet = _feet_positions_b(env.scene[feet_cfg.name], feet_cfg)
  error = torch.sum(torch.relu(torch.abs(feet[:, :, 0]) - position_deadband), dim=1)
  weight = _stable_weight(env, sensor_name, torso_cfg, command_name, command_threshold,
                          planar_speed_scale, torso_ang_vel_scale, contact_force_threshold)
  return error * weight


def stable_stand_feet_lateral_center_l1(env, feet_cfg: SceneEntityCfg, torso_cfg: SceneEntityCfg,
                                        sensor_name: str, center_deadband: float = 0.01,
                                        command_name: str = "twist", command_threshold: float = 0.1,
                                        planar_speed_scale: float = 0.2, torso_ang_vel_scale: float = 0.5,
                                        contact_force_threshold: float = 5.0) -> torch.Tensor:
  feet = _feet_positions_b(env.scene[feet_cfg.name], feet_cfg)
  center = 0.5 * (feet[:, 0, 1] + feet[:, 1, 1])
  error = torch.relu(torch.abs(center) - center_deadband)
  weight = _stable_weight(env, sensor_name, torso_cfg, command_name, command_threshold,
                          planar_speed_scale, torso_ang_vel_scale, contact_force_threshold)
  return error * weight


def body_yaw_velocity_error_l2(env, asset_cfg: SceneEntityCfg, command_name: str = "twist",
                               minimum_yaw_command: float | None = None,
                               maximum_yaw_command: float | None = None) -> torch.Tensor:
  """Penalize the squared error between body yaw rate and the commanded one.

  ``minimum_yaw_command``/``maximum_yaw_command`` restrict the term to a
  commanded yaw-rate interval (rad/s); leaving both ``None`` keeps every env.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = _command(env, command_name)
  yaw_rate = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, 2].squeeze(1)
  error = torch.square(yaw_rate - command[:, 2])
  if minimum_yaw_command is None and maximum_yaw_command is None:
    return error
  return error * _yaw_command_gate(command, minimum_yaw_command, maximum_yaw_command).float()
