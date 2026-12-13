"""Keep PT2_gait's actor and AMP settings with expanded critic observations."""

from .pt2_base.rl_cfg import RslRlAmpRunnerCfg
from .gait_base.rl_cfg import (
    pt2_gait_ppo_runner_cfg,
)


def pt2_gait_rough_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
    cfg = pt2_gait_ppo_runner_cfg()
    cfg.experiment_name = "pt2_gait_rough_amp_locomotion"
    return cfg
