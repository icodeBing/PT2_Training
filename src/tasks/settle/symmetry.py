"""Left-right mirror symmetry transforms for PT2 SETTLE observations and actions.

Reuses PT2's XML-calibrated joint mirror signs (note ``elbow_pitch_joint`` has
sign -1.0 in ``pt2.xml``) and extends them with SETTLE-specific command terms:
- Actor ``command`` = ``[safe/safe_scale, cos(heading_err), sin(heading_err)]``
- Critic ``command`` = ``[cmd_xy (2), load_b (4x3), offset (4x3), hand_vel (4x3),
  mask (4), ramp_factor (1), spring (1), safe_norm (1), target_yaw_rate (1),
  rc_yaw_rate_active (1)]`` (47 dims per history frame)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from src.tasks.amp_loco.config.pt2.symmetry import (
  _mirror_body_history,
  _mirror_joint_history,
  _mirror_joint_values,
  _mirror_vectors,
  _reshape_vectors,
  _term_slices,
)

if TYPE_CHECKING:
  import torch.nn as nn
  from mjlab.envs import ManagerBasedRlEnv

# PT2 SETTLE contact points: (0: left_wrist, 1: right_wrist, 2: left_upper_arm, 3: right_upper_arm).
_POINT_SWAP_IDX = (1, 0, 3, 2)
_PRIV_CMD_FRAME_DIM = 47


def _mirror_privileged_command(term: torch.Tensor) -> torch.Tensor:
  """Mirror flattened history of ``mdp.privileged_following`` (47 dims/frame; legacy 44 supported)."""
  frame_dim = (
    _PRIV_CMD_FRAME_DIM
    if term.shape[-1] % _PRIV_CMD_FRAME_DIM == 0
    else 44
  )
  hist = _reshape_vectors(term, frame_dim)  # (B, H, frame_dim)
  swap = torch.tensor(_POINT_SWAP_IDX, device=term.device, dtype=torch.long)
  vec_signs = term.new_tensor((1.0, -1.0, 1.0))

  cmd_xy = hist[..., 0:2] * term.new_tensor((1.0, -1.0))
  load_b = (
    hist[..., 2:14].reshape(*hist.shape[:-1], 4, 3).index_select(-2, swap) * vec_signs
  ).reshape(*hist.shape[:-1], 12)
  offset = (
    hist[..., 14:26].reshape(*hist.shape[:-1], 4, 3).index_select(-2, swap) * vec_signs
  ).reshape(*hist.shape[:-1], 12)
  hand_vel = (
    hist[..., 26:38].reshape(*hist.shape[:-1], 4, 3).index_select(-2, swap) * vec_signs
  ).reshape(*hist.shape[:-1], 12)
  mask = hist[..., 38:42].index_select(-1, swap)
  if frame_dim == _PRIV_CMD_FRAME_DIM:
    # [ramp_factor (+1), spring (+1), safe_norm (+1), target_yaw_rate (-1), rc_yaw_rate_active (-1)]
    tail = hist[..., 42:47] * term.new_tensor((1.0, 1.0, 1.0, -1.0, -1.0))
  else:
    tail = hist[..., 42:44]

  mirrored = torch.cat((cmd_xy, load_b, offset, hand_vel, mask, tail), dim=-1)
  return mirrored.reshape_as(term)


def mirror_settle_observations(
  obs: torch.Tensor,
  env: ManagerBasedRlEnv,
  group_name: str,
) -> torch.Tensor:
  """Mirror a raw (unnormalized) PT2 SETTLE observation tensor across the X-Z plane."""
  base_env = env.unwrapped
  manager = base_env.observation_manager
  robot = base_env.scene["robot"]
  joint_names = list(robot.joint_names)
  mirrored = obs.clone()

  for term_name, term_slice in _term_slices(manager, group_name):
    term = obs[:, term_slice]
    if term_name == "base_ang_vel":
      transformed = _mirror_vectors(term, (-1.0, 1.0, -1.0))
    elif term_name in ("projected_gravity", "base_lin_vel"):
      transformed = _mirror_vectors(term, (1.0, -1.0, 1.0))
    elif term_name == "command":
      if group_name == "actor":
        # [safe/safe_scale, cos(heading_err), sin(heading_err)]
        transformed = _mirror_vectors(term, (1.0, 1.0, -1.0))
      elif group_name == "critic":
        transformed = _mirror_privileged_command(term)
      else:
        raise ValueError(f"Unsupported SETTLE command group: {group_name}")
    elif term_name == "gait_phase":
      transformed = _mirror_vectors(term, (-1.0, -1.0))
    elif term_name in ("joint_pos", "joint_vel", "actions"):
      transformed = _mirror_joint_history(term, joint_names)
    elif term_name in ("body_pos_b", "body_ori_b"):
      term_cfg = manager.get_term_cfg(group_name, term_name)
      body_names = tuple(term_cfg.params["body_cfg"].body_names)
      component_signs = (
        (1.0, -1.0, 1.0)
        if term_name == "body_pos_b"
        else (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
      )
      transformed = _mirror_body_history(term, body_names, component_signs)
    else:
      raise ValueError(
        f"No PT2 SETTLE symmetry transform is defined for {group_name}/{term_name}."
      )
    mirrored[:, term_slice] = transformed
  return mirrored


def mirror_settle_actions(
  actions: torch.Tensor, env: ManagerBasedRlEnv
) -> torch.Tensor:
  """Mirror PT2 SETTLE joint-position action tensor across the X-Z plane."""
  action_manager = env.unwrapped.action_manager
  joint_names = action_manager.get_term("joint_pos").target_names
  return _mirror_joint_values(actions, joint_names)


def _mirror_through_normalizer(
  x: torch.Tensor,
  normalizer: nn.Module | None,
  mirror_fn,
) -> torch.Tensor:
  if normalizer is not None and hasattr(normalizer, "_mean") and hasattr(normalizer, "_std"):
    mean = normalizer._mean
    std = normalizer._std + normalizer.eps
    raw = x * std + mean
    mirrored_raw = mirror_fn(raw)
    return (mirrored_raw - mean) / std
  return mirror_fn(x)


class SettleMirrorHelper:
  """Applies exact physical X-Z mirror transforms to normalized obs & actions."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    obs_normalizer: nn.Module | None = None,
    privileged_obs_normalizer: nn.Module | None = None,
  ):
    self.env = env
    self.obs_normalizer = obs_normalizer
    self.privileged_obs_normalizer = privileged_obs_normalizer

  @torch.no_grad()
  def mirror_obs(
    self, obs: torch.Tensor, critic_obs: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    mirrored_obs = _mirror_through_normalizer(
      obs,
      self.obs_normalizer,
      lambda x: mirror_settle_observations(x, self.env, "actor"),
    )
    mirrored_critic = _mirror_through_normalizer(
      critic_obs,
      self.privileged_obs_normalizer,
      lambda x: mirror_settle_observations(x, self.env, "critic"),
    )
    return mirrored_obs, mirrored_critic

  def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
    return mirror_settle_actions(actions, self.env)
