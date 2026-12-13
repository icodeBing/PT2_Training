"""Joint-position action term that can hold the reset pose during a landing.

The stand-up task drops the robot onto the bench in the reference seated pose.
With a standing default pose (the standard, and the pose the policy must reach)
the position controller would straighten the legs within one control step, so the
robot would never actually land on the seat.  This action term lets the reset
event pin the joint targets to the reset pose for a few steps; afterwards the
policy's actions are applied unchanged.

Only the first ``hold_steps`` policy steps after a reset are affected (~2.5 % of
an 8 s episode), which keeps the action/observation semantics of the task
identical to every other MOBO AMP task.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class LandingHoldJointPositionActionCfg(JointPositionActionCfg):
  """Joint-position action with a per-environment landing hold."""

  hold_steps: int = 10
  """Number of policy steps the reset pose is held (0 disables the hold)."""

  def build(self, env: ManagerBasedRlEnv) -> LandingHoldJointPositionAction:
    return LandingHoldJointPositionAction(self, env)


class LandingHoldJointPositionAction(JointPositionAction):
  """Hold a reset-time joint target for a few steps, then follow the policy."""

  cfg: LandingHoldJointPositionActionCfg

  def __init__(
    self, cfg: LandingHoldJointPositionActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg=cfg, env=env)
    self._hold_target = torch.zeros(
      self.num_envs, self.action_dim, device=self.device
    )
    self._hold_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

  def hold(
    self,
    env_ids: torch.Tensor,
    target: torch.Tensor,
    steps: int | None = None,
  ) -> None:
    """Pin ``target`` (joint positions in ``target_ids`` order) for ``steps``."""
    hold_steps = self.cfg.hold_steps if steps is None else steps
    if hold_steps <= 0 or len(env_ids) == 0:
      self._hold_left[env_ids] = 0
      return
    if target.shape[-1] != self.action_dim:
      raise ValueError(
        f"hold target must have {self.action_dim} columns, got {tuple(target.shape)}"
      )
    self._hold_target[env_ids] = target.to(self.device)
    self._hold_left[env_ids] = hold_steps

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    active = self._hold_left > 0
    if bool(active.any()):
      active_cols = active.unsqueeze(-1)
      self._processed_actions = torch.where(
        active_cols, self._hold_target, self._processed_actions
      )
      self._hold_left = (self._hold_left - active.long()).clamp(min=0)
