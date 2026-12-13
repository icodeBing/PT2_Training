"""Register the PT2 adaptive gait-phase task."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.amp_loco.rl import AMPOnPolicyRunner

from .env_cfgs import pt2_gait_env_cfg
from .rl_cfg import pt2_gait_ppo_runner_cfg


TASK_ID = "PT2_gait"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=pt2_gait_env_cfg(),
  play_env_cfg=pt2_gait_env_cfg(play=True),
  rl_cfg=pt2_gait_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

__all__ = ["TASK_ID", "pt2_gait_env_cfg", "pt2_gait_ppo_runner_cfg"]
