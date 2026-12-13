"""Register the standalone PT2 training tasks."""

from src.instinct_mj.terrains.mjlab_compat import enable_filed_terrain

from .amp_loco.config.pt2_gait import TASK_ID as PT2_GAIT_TASK_ID
from .amp_loco.config.pt2_gait_rough import TASK_ID as PT2_GAIT_ROUGH_TASK_ID
from .amp_loco.config.pt2_stair_v1 import TASK_ID as PT2_STAIR_V1_TASK_ID
from .amp_loco.config.pt2_up import TASK_ID as PT2_UP_TASK_ID
from .settle import TASK_IDS as PT2_SETTLE_TASK_IDS

enable_filed_terrain()

TASK_IDS = (
    PT2_GAIT_TASK_ID,
    PT2_GAIT_ROUGH_TASK_ID,
    PT2_STAIR_V1_TASK_ID,
    PT2_UP_TASK_ID,
    *PT2_SETTLE_TASK_IDS,
)

__all__ = ["TASK_IDS"]
