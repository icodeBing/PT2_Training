"""AMP-PPO configuration for the PT2 adaptive gait-phase task."""

from ..pt2_base.rl_cfg import (
  RslRlAmpRunnerCfg,
  pt2_ppo_runner_cfg,
)
from .constants import PT2_GAIT_MOTION_DIR


def pt2_gait_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  """Reuse PT2 PPO/AMP settings with a distinct experiment name."""
  cfg = pt2_ppo_runner_cfg()
  cfg.experiment_name = "pt2_gait_amp_locomotion"
  cfg.amp_motion_files = PT2_GAIT_MOTION_DIR
  return cfg
