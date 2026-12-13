"""Register the three PT2 SETTLE force-compliant following stages."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import pt2_settle_env_cfg
from .rl import STAGES, TASKS, SettleRunner, pt2_settle_ppo_cfg

TASK_IDS = tuple(TASKS[stage] for stage in STAGES)

for _stage, _task in TASKS.items():
  register_mjlab_task(
    task_id=_task,
    env_cfg=pt2_settle_env_cfg(),
    play_env_cfg=pt2_settle_env_cfg(play=True),
    rl_cfg=pt2_settle_ppo_cfg(_stage),
    runner_cls=SettleRunner,
  )

__all__ = ["STAGES", "TASKS", "TASK_IDS", "SettleRunner", "pt2_settle_env_cfg", "pt2_settle_ppo_cfg"]
