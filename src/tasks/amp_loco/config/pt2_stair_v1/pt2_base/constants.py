"""PT2 自有常量：数据路径、刚体名称、控制周期和随机化幅度。

环境、奖励与 PPO 共用这些值；修改 PT2 时无需追溯其他机器人的配置。
"""

from src import SRC_PATH

# AMP 判别器加载整个目录；下面的启动复位片段仅供显式启用该功能的派生任务使用。
PT2_MOTION_SET = "pt2_wide_gait_low_v2"
MOTION_DATASET_DIR = str(SRC_PATH / "assets" / "motions" / "pt2" / PT2_MOTION_SET)
PT2_STARTUP_FORWARD_MOTION_FILES = (
  str(
    SRC_PATH
    / "assets"
    / "motions"
    / "pt2"
    / PT2_MOTION_SET
    / "B15_forward_only_stageii_low.npz"
  ),
)
# 可选启动直行配置；基础 PT2 默认关闭，不预留这 10% 的采样。
STARTUP_FORWARD_ENV_RATIO = 0.10
STARTUP_FORWARD_SPEED_RANGE = (0.2, 0.5)
# 以角速度命令绝对值区分普通运动和转向奖励，单位 rad/s。
TURN_YAW_COMMAND_THRESHOLD = 0.3


# 刚体名称：root 用于基座稳定性，anchor 用于 AMP 相对坐标和速度跟踪。
PT2_ROOT_NAME = "base_link"
PT2_ANCHOR_NAME = "waist_yaw_link"
PT2_FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
PT2_FOOT_GEOM_NAMES = tuple(
  f"{side}_foot_collision_{index}"
  for side in ("left", "right")
  for index in range(7)
)
# AMP 与 critic 使用的 11 个采样刚体；顺序决定观测拼接与运动数据映射。
PT2_AMP_BODY_NAMES = (
  "base_link",
  "left_hip_roll_link",
  "left_knee_pitch_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_pitch_link",
  "right_ankle_roll_link",
  "left_shoulder_roll_link",
  "left_elbow_pitch_link",
  "right_shoulder_roll_link",
  "right_elbow_pitch_link",
)

# 全部 23 个物理刚体：用于质心、惯量等物理参数随机化。
PT2_PHYSICAL_BODY_NAMES = (
  "base_link",
  "waist_yaw_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_pitch_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_pitch_link",
  "head_pitch_link",
  "right_hip_pitch_link",
  "right_hip_roll_link",
  "right_hip_yaw_link",
  "right_knee_pitch_link",
  "right_ankle_pitch_link",
  "right_ankle_roll_link",
  "left_hip_pitch_link",
  "left_hip_roll_link",
  "left_hip_yaw_link",
  "left_knee_pitch_link",
  "left_ankle_pitch_link",
  "left_ankle_roll_link",
)


# 控制周期：物理仿真 400 Hz，每 8 个物理步执行一次策略，即策略 50 Hz。
SIMULATION_DT_S = 0.0025
DECIMATION = 8
POLICY_DT_S = SIMULATION_DT_S * DECIMATION
OBS_LATENCY_RANGE_S = (0.001, 0.010)  # 秒；组装环境时换算为整数策略步延迟。
RESET_MINIMUM_HEIGHT = 0.20  # 米；基座低于此高度时终止当前 episode。
# 质心偏移的长度缩放系数；保留现有扰动幅度，并由 PT2 独立维护。
RANDOMIZATION_LENGTH_SCALE = 0.556
