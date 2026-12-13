"""PT2-Stairs dataset configuration.

This module is intentionally independent from ``pt2.constants``: the default
``PT2`` / ``PT2_gait`` / ``PT2_watch`` tasks keep using
``pt2_wide_gait_low_v2``, while the new ``PT2_stairs`` task points at the
``pt2_stairs`` motion directory (flat gaits + e1 turns + four UMR parkour clips).
"""

from __future__ import annotations

from pathlib import Path

from src import SRC_PATH


PT2_STAIRS_MOTION_SET = "pt2_stairs"
PT2_STAIRS_MOTION_DATASET_DIR = str(
  SRC_PATH / "assets" / "motions" / "pt2" / PT2_STAIRS_MOTION_SET
)
# Same 10% startup subset as PT2: the half-stride flat clip already exists in the
# stairs directory, so the reset event never falls back to another dataset.
PT2_STAIRS_STARTUP_FORWARD_MOTION_FILES = (
  str(Path(PT2_STAIRS_MOTION_DATASET_DIR) / "B15_forward_only_stageii_low.npz"),
)

__all__ = [
  "PT2_STAIRS_MOTION_SET",
  "PT2_STAIRS_MOTION_DATASET_DIR",
  "PT2_STAIRS_STARTUP_FORWARD_MOTION_FILES",
]
