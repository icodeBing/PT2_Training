"""Register the independent PT2_stair_v1 training task."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.amp_loco.rl import PT2StairV1AMPOnPolicyRunner

from .env_cfgs import pt2_stair_v1_env_cfg
from .rl_cfg import pt2_stair_v1_ppo_runner_cfg

TASK_ID = "PT2_stair_v1"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=pt2_stair_v1_env_cfg(),
    play_env_cfg=pt2_stair_v1_env_cfg(play=True),
    rl_cfg=pt2_stair_v1_ppo_runner_cfg(),
    runner_cls=PT2StairV1AMPOnPolicyRunner,
)

__all__ = ["TASK_ID", "pt2_stair_v1_env_cfg", "pt2_stair_v1_ppo_runner_cfg"]
