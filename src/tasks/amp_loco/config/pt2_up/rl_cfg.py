"""PT2 gait AMP-PPO settings with the get-up dataset."""

from ..pt2_gait.rl_cfg import RslRlAmpRunnerCfg, pt2_gait_ppo_runner_cfg
from .constants import MOTION_DIR


def pt2_up_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  cfg = pt2_gait_ppo_runner_cfg()
  cfg.experiment_name = "pt2_up_amp_locomotion"
  cfg.amp_motion_files = MOTION_DIR
  return cfg
