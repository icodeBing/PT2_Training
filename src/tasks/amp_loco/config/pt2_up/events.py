"""Use gait and get-up clips as separate reset pools from one dataset."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.tasks.amp_loco.ampmotion_loader import MotionLoader
from src.tasks.amp_loco.mdp.events import MotionResetManager

from .constants import RECOVERY_MOTION_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def init_up_motion_loader(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, motion_dir: str
) -> None:
  loader = MotionLoader(
    motion_dir=motion_dir,
    tgt_body_indexes=[],
    tgt_anchor_indexes=0,
    feet_indexes=0,
    device=str(env.device),
  )
  motions = {motion["motion_name"]: motion for motion in loader.motion_data}
  missing = set(RECOVERY_MOTION_NAMES) - motions.keys()
  if missing:
    raise ValueError(f"Missing PT2_up recovery motions: {sorted(missing)}")
  gait = [motion for name, motion in motions.items() if name not in RECOVERY_MOTION_NAMES]
  if not gait:
    raise ValueError("PT2_up requires gait motions")

  manager = MotionResetManager()
  manager.motion_data[motion_dir] = gait
  manager.walk_run_frames[motion_dir] = manager._concat_frames(gait)
  recovery = manager._concat_frames([motions[name] for name in RECOVERY_MOTION_NAMES])

  height_term = env.termination_manager.get_term_cfg("bad_base_height")
  orientation_term = env.termination_manager.get_term_cfg("bad_orientation")
  # The full clips remain available to AMP. Only fallen frames initialize resets.
  root_height = recovery["root_pos"][:, 2]
  root_quat = recovery["root_quat"]
  upright = 1.0 - 2.0 * root_quat[:, 1:3].square().sum(dim=1)
  fallen = (root_height < height_term.params["minimum_height"]) | (
    upright < math.cos(orientation_term.params["limit_angle"])
  )
  if not fallen.any():
    raise ValueError("PT2_up recovery motions have no frames below the fall thresholds")
  manager.recovery_frames[motion_dir] = {
    key: value[fallen] if isinstance(value, torch.Tensor) else value
    for key, value in recovery.items()
  }
  env._pt2_up_motion_reset_manager = manager
  print(
    f"[PT2_up] Reset pools: {len(gait)} gait clips, "
    f"{fallen.sum().item()} fallen frames from {len(RECOVERY_MOTION_NAMES)} recovery clips"
  )


def reset_up_from_motion(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  motion_dir: str,
  startup_motion_files: tuple[str, ...],
  startup_env_ratio: float,
  asset_cfg: SceneEntityCfg,
) -> None:
  if env_ids is None or isinstance(env_ids, slice):
    all_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = all_ids if env_ids is None else all_ids[env_ids]
  manager = env._pt2_up_motion_reset_manager
  manager.reset(env, env_ids, motion_dir, asset_cfg=asset_cfg)

  startup_mask = getattr(env, "_force_startup_forward_command_env_mask", None)
  if startup_mask is not None:
    startup_mask[env_ids] = False
  delay_mask = manager._get_delay_env_mask(env)
  gait_ids = env_ids if delay_mask is None else env_ids[~delay_mask[env_ids]]
  manager.reset_startup_forward(
    env,
    gait_ids,
    motion_files=startup_motion_files,
    env_ratio=startup_env_ratio,
    asset_cfg=asset_cfg,
    fallback_motion_dir=motion_dir,
  )
