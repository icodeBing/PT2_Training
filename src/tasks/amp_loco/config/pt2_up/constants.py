"""PT2 gait and get-up motion references."""

from pathlib import Path

from src import SRC_PATH


MOTION_DIR = str(SRC_PATH / "assets" / "motions" / "pt2" / "pt2_stand_lying")
RECOVERY_MOTION_NAMES = ("p1", "p3", "p6")
STARTUP_MOTION_FILES = (str(Path(MOTION_DIR) / "B15_forward_only_stageii.npz"),)
FALLEN_DELAY_ENV_RATIO = 0.40
MAX_DELAY_STEPS = 400  # 8 s at 50 Hz, covering the longest demonstrated get-up.
