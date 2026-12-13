"""Motion references shared by PT2_gait's discriminator and startup resets."""

from pathlib import Path

from src import SRC_PATH

PT2_GAIT_MOTION_DIR = str(
  SRC_PATH / "assets" / "motions" / "pt2" / "pt2_umr_full_v4"
)
PT2_GAIT_STARTUP_MOTION_FILES = (
  str(Path(PT2_GAIT_MOTION_DIR) / "B15_forward_only_stageii.npz"),
)
