"""Constants for the independent ``PT2_stair_v1`` training task."""

from .pt2_stairs.constants import PT2_STAIRS_MOTION_DATASET_DIR

PT2_STAIR_V1_PARKOUR_MOTION_NAMES = (
    "114_08_stageii",
    "114_09_stageii",
    "36_01_stageii",
    "36_11_stageii",
)
# These terrain types use the stair/parkour expert-motion sampling branch.
PT2_STAIR_V1_STAIR_TERRAIN_NAMES = (
    "pyramid_stairs",
    "pyramid_stairs_inv",
)
# Replace the entire gap share with boxes; keep all other terrain weights.
PT2_STAIR_V1_TERRAIN_PROPORTIONS = {
    "flat": 1.0 / 9.0,
    "perlin_rough": 1.0 / 9.0,
    "boxes": 1.0 / 9.0,
    "pyramid_stairs": 1.0 / 3.0,
    "pyramid_stairs_inv": 1.0 / 3.0,
}
# The base dataset's four parkour clips account for 4/19 expert motions.
# In v1, stair-conditioned expert samples select those four
# clips 75% of the time; other terrain samples use only the remaining motions.
PT2_STAIR_V1_PARKOUR_SAMPLING_PROBABILITY = 0.75


__all__ = [
    "PT2_STAIRS_MOTION_DATASET_DIR",
    "PT2_STAIR_V1_PARKOUR_MOTION_NAMES",
    "PT2_STAIR_V1_PARKOUR_SAMPLING_PROBABILITY",
    "PT2_STAIR_V1_STAIR_TERRAIN_NAMES",
    "PT2_STAIR_V1_TERRAIN_PROPORTIONS",
]
