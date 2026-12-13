from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def mean_delay_steps(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean number of delay steps for environments in delayed termination.

  This metric is useful for monitoring the delay duration when using delayed termination.

  Returns:
    Per-environment scalar. Shape: ``(B,)``.
  """
  tm = env.termination_manager
  delay_counters = getattr(tm, "_delay_counters", None)
  delay_env_mask = getattr(tm, "_delay_env_mask", None)
  
  if delay_env_mask is not None and delay_counters is not None:
    total_delay_steps = torch.sum(delay_counters.float())
    total_delay_envs = torch.sum(delay_env_mask.float())
    mean_delay = total_delay_steps / (total_delay_envs + 1e-8)  # Avoid division by zero.
    return mean_delay.expand(env.num_envs)  # Return same mean for all envs for easier logging.
  else:
    return torch.zeros(env.num_envs, device=env.device)


def _pure_command_masks(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float,
  zero_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  pure_turn = (
    (torch.abs(command[:, 2]) > command_threshold)
    & (torch.abs(command[:, 0]) < zero_threshold)
    & (torch.abs(command[:, 1]) < zero_threshold)
  )
  pure_lateral = (
    (torch.abs(command[:, 1]) > command_threshold)
    & (torch.abs(command[:, 0]) < zero_threshold)
    & (torch.abs(command[:, 2]) < zero_threshold)
  )
  return command, pure_turn, pure_lateral


def _masked_batch_mean(
  env: ManagerBasedRlEnv,
  values: torch.Tensor,
  mask: torch.Tensor,
) -> torch.Tensor:
  count = torch.sum(mask.float())
  mean = torch.sum(values * mask.float()) / torch.clamp(count, min=1.0)
  return mean.expand(env.num_envs)


def pure_turn_motion_ratio(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Fraction of environments reset from pure-turn motion clips."""
  mask = getattr(env, "_force_pure_turn_command_env_mask", None)
  if not isinstance(mask, torch.Tensor):
    return torch.zeros(env.num_envs, device=env.device)
  return mask.float()


def pure_lateral_motion_ratio(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Fraction of environments reset from pure-lateral motion clips."""
  mask = getattr(env, "_force_pure_lateral_command_env_mask", None)
  if not isinstance(mask, torch.Tensor):
    return torch.zeros(env.num_envs, device=env.device)
  return mask.float()


def pure_turn_command_ratio(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Per-environment indicator for a pure-turn command."""
  _, pure_turn, _ = _pure_command_masks(
    env, command_name, command_threshold, zero_threshold
  )
  return pure_turn.float()


def pure_lateral_command_ratio(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Per-environment indicator for a pure-lateral command."""
  _, _, pure_lateral = _pure_command_masks(
    env, command_name, command_threshold, zero_threshold
  )
  return pure_lateral.float()


def pure_command_tracking_ratio(
  env: ManagerBasedRlEnv,
  command_name: str,
  mode: str,
  status: str,
  command_threshold: float = 0.3,
  velocity_threshold: float = 0.3,
  stopped_velocity_threshold: float = 0.1,
  zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Conditional tracked, slow, or stopped ratio for a pure command mode."""
  command, pure_turn, pure_lateral = _pure_command_masks(
    env, command_name, command_threshold, zero_threshold
  )
  asset: Entity = env.scene["robot"]
  if mode == "turn":
    active = pure_turn
    actual = asset.data.root_link_ang_vel_b[:, 2]
    target = command[:, 2]
  elif mode == "lateral":
    active = pure_lateral
    actual = asset.data.root_link_lin_vel_b[:, 1]
    target = command[:, 1]
  else:
    raise ValueError(f"Unsupported pure command mode: {mode}")

  directed_speed = actual * torch.sign(target)
  if status == "tracked":
    selected = directed_speed >= velocity_threshold
  elif status == "slow":
    selected = (
      (directed_speed > stopped_velocity_threshold)
      & (directed_speed < velocity_threshold)
    )
  elif status == "stopped":
    selected = directed_speed <= stopped_velocity_threshold
  else:
    raise ValueError(f"Unsupported pure command tracking status: {status}")
  return _masked_batch_mean(env, selected.float(), active)


def pure_lateral_yaw_rate_mean(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  zero_threshold: float = 0.08,
) -> torch.Tensor:
  """Mean absolute yaw rate while a pure-lateral command is active."""
  _, _, pure_lateral = _pure_command_masks(
    env, command_name, command_threshold, zero_threshold
  )
  asset: Entity = env.scene["robot"]
  yaw_rate = torch.abs(asset.data.root_link_ang_vel_b[:, 2])
  return _masked_batch_mean(env, yaw_rate, pure_lateral)


def pure_lateral_yaw_violation_ratio(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  zero_threshold: float = 0.08,
  yaw_deadband: float = 0.03,
) -> torch.Tensor:
  """Fraction of pure-lateral commands whose yaw rate exceeds the deadband."""
  _, _, pure_lateral = _pure_command_masks(
    env, command_name, command_threshold, zero_threshold
  )
  asset: Entity = env.scene["robot"]
  violation = torch.abs(asset.data.root_link_ang_vel_b[:, 2]) > yaw_deadband
  return _masked_batch_mean(env, violation.float(), pure_lateral)
