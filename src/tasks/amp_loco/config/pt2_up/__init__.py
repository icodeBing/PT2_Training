"""Register PT2 gait and get-up training."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import pt2_up_env_cfg
from .rl_cfg import pt2_up_ppo_runner_cfg
from .runner import PT2UpOnPolicyRunner


TASK_ID = "PT2_up"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=pt2_up_env_cfg(),
  play_env_cfg=pt2_up_env_cfg(play=True),
  rl_cfg=pt2_up_ppo_runner_cfg(),
  runner_cls=PT2UpOnPolicyRunner,
)

__all__ = ["TASK_ID", "pt2_up_env_cfg", "pt2_up_ppo_runner_cfg"]
