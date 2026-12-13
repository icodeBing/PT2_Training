"""Add G1-style get-up resets and height shaping to PT2 gait."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from src.tasks.amp_loco import mdp

from ..pt2_gait.env_cfgs import pt2_gait_env_cfg
from .constants import (
  FALLEN_DELAY_ENV_RATIO,
  MAX_DELAY_STEPS,
  MOTION_DIR,
  STARTUP_MOTION_FILES,
)
from .events import init_up_motion_loader, reset_up_from_motion


def pt2_up_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pt2_gait_env_cfg(play=play, recovery_stillness=False)
  cfg.scene.num_envs = 5
  cfg.events["init_delayed_reset"].params.update(
    delay_reset_env_ratio=FALLEN_DELAY_ENV_RATIO,
    max_delay_steps=MAX_DELAY_STEPS,
    immediate_termination_terms=("time_out", "self_collision"),
  )
  for name in (
    "airborne_delay_reset",
    "init_startup_forward_motion_loader",
    "reset_base",
    "reset_robot_joints",
  ):
    cfg.events.pop(name)

  startup_reset = cfg.events.pop("reset_startup_forward_from_motion")
  cfg.events["init_motion_loader"] = EventTermCfg(
    func=init_up_motion_loader,
    mode="startup",
    params={"motion_dir": MOTION_DIR},
  )
  cfg.events["reset_from_motion"] = EventTermCfg(
    func=reset_up_from_motion,
    mode="reset",
    params={
      "motion_dir": MOTION_DIR,
      "startup_motion_files": STARTUP_MOTION_FILES,
      "startup_env_ratio": startup_reset.params["env_ratio"],
      "asset_cfg": startup_reset.params["asset_cfg"],
    },
  )
  # Add after PT2_gait applies its recovery reward masks.
  cfg.rewards["track_root_height"] = RewardTermCfg(
    func=mdp.track_root_height,
    weight=1.0,
    params={"std": 0.3, "mask_delay": True, "delay_env_rew_ratio": 3.5},
  )
  return cfg
