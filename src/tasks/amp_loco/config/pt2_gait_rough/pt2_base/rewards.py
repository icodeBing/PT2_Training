"""PT2 奖励配置，按跟踪、稳定性、站立、转向侧移和直行步态分段说明。

这里只配置权重和参数，具体计算位于共享的 amp_loco/mdp。
各项是否生效还受命令阈值、接触状态等条件控制，需结合参数阅读。
"""

import math

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.tasks.amp_loco import mdp

from .constants import (
  PT2_ANCHOR_NAME,
  PT2_FOOT_BODY_NAMES,
  PT2_ROOT_NAME,
  TURN_YAW_COMMAND_THRESHOLD,
)


def pt2_rewards_cfg() -> dict[str, RewardTermCfg]:
  """构造完整奖励集合；保留原有项名及顺序，便于对照训练日志。"""
  # weight 乘以对应 MDP 函数的输出；正值通常奖励，负值通常惩罚。
  # std／deadband 的物理含义随函数而定；角度统一用弧度，时间用秒。
  return {
    # ── 一、速度跟踪与基础正则 ────────────────────────────────────
    # 以腰部 anchor 跟踪命令线速度，误差越小，指数奖励越高。
    "track_anchor_linear_velocity": RewardTermCfg(
      func=mdp.track_anchor_linear_velocity,
      weight=3.5,
      params={
        "command_name": "twist",
        "std": 0.5,
        "mask_delay": True,
        "delay_env_rew_ratio": 0.0,
        "anchor_cfg": SceneEntityCfg("robot", body_names=PT2_ANCHOR_NAME),
      },
    ),
    # 跟踪 yaw 角速度，并限制腰部绕 x／y 轴晃动。
    "track_anchor_angular_velocity": RewardTermCfg(
      func=mdp.track_anchor_angular_velocity,
      weight=2.0,
      params={
        "command_name": "twist",
        "std": 0.5,
        "mask_delay": True,
        "delay_env_rew_ratio": 0.0,
        "anchor_cfg": SceneEntityCfg("robot", body_names=PT2_ANCHOR_NAME),
      },
    ),
    # 虽然名称带 l2，这个共享函数返回指数奖励：基座横滚／俯仰角速度越小越好。
    "body_ang_vel_xy_l2": RewardTermCfg(
      func=mdp.body_ang_vel_xy_l2,
      weight=0.5,
      params={
        "std": 3.14,
        "mask_delay": True,
        "delay_env_rew_ratio": 0.0,
        "body_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    # 失败终止重罚；其余三项分别抑制关节加速度、越限和策略动作跳变。
    "is_terminated": RewardTermCfg(
      func=mdp.is_terminated,
      weight=-200.0,
    ),
    "joint_acc_l2": RewardTermCfg(
      func=mdp.joint_acc_l2,
      weight=-2.5e-07,
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-10.0,
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2,
      weight=-0.01,
    ),
    # 仅在摔倒或抱起延时 reset 窗口内生效：所有关节回到默认角并尽量静止，
    # 给恢复窗口提供明确的姿态目标；正常行走/站立时该项为零。
    "delayed_reset_default_joint_pose": RewardTermCfg(
      func=mdp.delayed_reset_default_joint_pose,
      weight=1.0,
      params={
        "position_std": 0.5,
        "velocity_std": 1.0,
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    # 接触约束：减少支撑脚平移滑动，以及超过阈值的自碰撞。
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slide,
      weight=-0.25,
      params={
        "sensor_name": "feet_ground_contact",
        "feet_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
      },
    ),
    "self_collisions": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-0.1,
      params={
        "sensor_name": "self_collision",
        "force_threshold": 10.0,
      },
    ),
    # 通用停滞项当前权重为 0，仅保留配置；转向／侧移的停滞惩罚见末尾。
    "dont_wait": RewardTermCfg(
      func=mdp.dont_wait,
      weight=-0.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.15,
        "velocity_threshold": 0.15,
        "stopped_velocity_threshold": 0.1,
        "pure_command_only": True,
        "pure_command_zero_threshold": 0.08,
      },
    ),
    # ── 二、直行方向与落脚姿态 ────────────────────────────────────
    # 纯前进时抑制基座偏航，避免走直线时身体不断转动。
    "straight_yaw_velocity": RewardTermCfg(
      func=mdp.straight_yaw_velocity_penalty,
      weight=-2.0,
      params={
        "command_name": "twist",
        "std": 0.2,
        "minimum_forward_speed": 0.1,
        "lateral_command_threshold": 0.05,
        "yaw_command_threshold": 0.05,
        "mask_delay": True,
        "delay_env_rew_ratio": 0.0,
        "anchor_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    # 纯直行时限制脚尖外八；支撑脚权重高于摆动脚，允许 3° 死区。
    "feet_outward_yaw": RewardTermCfg(
      func=mdp.feet_outward_yaw_penalty,
      weight=-0.5,
      params={
        "command_name": "twist",
        "deadband": math.radians(3.0),
        "std": math.radians(6.0),
        "minimum_speed": 0.1,
        "lateral_command_threshold": 0.08,
        "yaw_command_threshold": 0.08,
        "stance_weight": 1.0,
        "swing_weight": 0.25,
        "sensor_name": "feet_ground_contact",
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
        "anchor_cfg": SceneEntityCfg("robot", body_names=(PT2_ANCHOR_NAME,)),
      },
    ),
    # 空中只罚脚尖上翘，保留脚尖朝下的蹬地／抬脚；触地后前 80 ms
    # 再限制脚掌双向俯仰／横滚，允许 3° 误差；不限制脚尖水平朝向。
    # 传感器按模型顺序排列，必须显式对齐到这里的左脚／右脚顺序。
    "flat_touchdown": RewardTermCfg(
      func=mdp.flat_touchdown,
      weight=-1.0,
      params={
        "sensor_name": "feet_ground_contact",
        "std": math.radians(15.0),
        "contact_window_s": 0.08,
        "deadband": math.radians(3.0),
        "foot_names": PT2_FOOT_BODY_NAMES,
        "swing_toe_up_weight": 1.0,
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
      },
    ),
    # ── 三、基座稳定性与站立姿态 ──────────────────────────────────
    # 下面四项分别限制整体倾斜、横滚／俯仰角速度、侧倾和侧倾角速度。
    "base_orientation": RewardTermCfg(
      func=mdp.torso_orientation_l2,
      weight=-2.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    "base_ang_vel_xy": RewardTermCfg(
      func=mdp.torso_ang_vel_xy_l2,
      weight=-0.2,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    "base_roll": RewardTermCfg(
      func=mdp.torso_roll_l2,
      weight=-5.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    "base_roll_ang_vel": RewardTermCfg(
      func=mdp.torso_roll_ang_vel_l2,
      weight=-0.3,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    # 站立时额外限制前后倾；普通／转向 yaw 跟踪分别使用不同权重。
    "stand_base_pitch": RewardTermCfg(
      func=mdp.stand_torso_pitch_l2,
      weight=-20.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    "base_yaw_velocity_error": RewardTermCfg(
      func=mdp.body_yaw_velocity_error_l2,
      weight=-0.5,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
        "maximum_yaw_command": TURN_YAW_COMMAND_THRESHOLD,
      },
    ),
    # 零命令下约束髋 yaw、腰 yaw、肩 roll／yaw 相对默认姿态的偏差。
    "stand_hip_yaw": RewardTermCfg(
      func=mdp.zero_command_joint_l2,
      weight=-5.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=("left_hip_yaw_joint", "right_hip_yaw_joint")
        ),
      },
    ),
    "stand_waist_yaw": RewardTermCfg(
      func=mdp.zero_command_joint_l2,
      weight=-0.5,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=("waist_yaw_joint",)),
      },
    ),
    "stand_shoulder_roll": RewardTermCfg(
      func=mdp.zero_command_joint_l2,
      weight=-3.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=("left_shoulder_roll_joint", "right_shoulder_roll_joint")
        ),
      },
    ),
    "stand_shoulder_yaw": RewardTermCfg(
      func=mdp.zero_command_joint_l2,
      weight=-3.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=("left_shoulder_yaw_joint", "right_shoulder_yaw_joint")
        ),
      },
    ),
    # 零命令下让双脚朝向与骨盆一致。
    "stand_feet_heading": RewardTermCfg(
      func=mdp.stand_feet_heading_l2,
      weight=-2.0,
      params={
        "feet_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
      },
    ),
    # 已进入双脚稳定支撑时再收紧髋 roll、双脚前后位置和横向中心。
    # 这些项有低速度／低晃动门控，避免妨碍运动中的正常迈步。
    "stable_stand_hip_roll": RewardTermCfg(
      func=mdp.stable_stand_hip_roll_norm,
      weight=-2.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=("left_hip_roll_joint", "right_hip_roll_joint")
        ),
        "torso_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
        "sensor_name": "feet_ground_contact",
      },
    ),
    "stable_stand_feet_fore_aft": RewardTermCfg(
      func=mdp.stable_stand_feet_fore_aft_l1,
      weight=-2.0,
      params={
        "feet_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
        "torso_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
        "sensor_name": "feet_ground_contact",
      },
    ),
    "stable_stand_feet_lateral_center": RewardTermCfg(
      func=mdp.stable_stand_feet_lateral_center_l1,
      weight=-5.0,
      params={
        "feet_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
        "torso_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
        "sensor_name": "feet_ground_contact",
      },
    ),
    # ── 四、起步与转向／侧移 ──────────────────────────────────────
    # 鼓励收到平面速度命令后实际迈步；此项按命令门控，不依赖启动直行子集。
    "startup_forward_motion": RewardTermCfg(
      func=mdp.startup_forward_motion,
      weight=1.0,
      params={
        "command_name": "twist",
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
        "command_threshold": 0.25,
        "target_velocity": 0.3,
        "minimum_body_velocity": 0.05,
        "std": 0.15,
      },
    ),
    # 脚接地时抑制绕竖直轴的旋转滑移，与前面的平移滑移惩罚互补。
    "foot_contact_yaw_slip": RewardTermCfg(
      func=mdp.feet_contact_yaw_slip,
      weight=-0.05,
      params={
        "sensor_name": "feet_ground_contact",
        "feet_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
        "contact_force_threshold": 1.0,
        "velocity_deadband": 0.05,
      },
    ),
    # 纯侧移时保持身体朝向，避免把横向行走变成转身行走。
    "pure_lateral_yaw": RewardTermCfg(
      func=mdp.pure_lateral_yaw_penalty,
      weight=-1.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.25,
        "yaw_command_threshold": 0.08,
        "yaw_deadband": 0.03,
        "std": 0.15,
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
    # |yaw 命令| 达到阈值时，加大基座角速度跟踪力度，并约束腰部扭转。
    "base_yaw_velocity_error_turn": RewardTermCfg(
      func=mdp.body_yaw_velocity_error_l2,
      weight=-2.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
        "minimum_yaw_command": TURN_YAW_COMMAND_THRESHOLD,
      },
    ),
    "turn_waist_yaw": RewardTermCfg(
      func=mdp.zero_command_joint_l2,
      weight=-2.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=("waist_yaw_joint",)),
        "minimum_yaw_command": TURN_YAW_COMMAND_THRESHOLD,
      },
    ),
    # 转向／侧移的稀疏腾空奖励：落脚时依据摆动和前一支撑的持续时间评分。
    "turn_lateral_air_time": RewardTermCfg(
      func=mdp.turn_lateral_air_time,
      weight=2.0,
      params={
        "sensor_name": "feet_ground_contact",
        "minimum_air_time": 0.35,
        "full_reward_air_time": 0.52,
        "minimum_support_time": 0.2,
        "command_name": "twist",
        "command_threshold": 0.25,
        "pure_command_zero_threshold": 0.08,
      },
    ),
    # 鼓励合理的单脚支撑接触模式，减少双脚粘地拖转。
    "turn_lateral_contact_pattern": RewardTermCfg(
      func=mdp.turn_lateral_contact_pattern,
      weight=0.5,
      params={
        "sensor_name": "feet_ground_contact",
        "minimum_contact_time": 0.02,
        "command_name": "twist",
        "command_threshold": 0.25,
        "pure_command_zero_threshold": 0.08,
      },
    ),
    # 在摆动过程中提供稠密反馈，补充只在落脚时结算的腾空奖励。
    "turn_lateral_air_time_dense": RewardTermCfg(
      func=mdp.turn_lateral_air_time_dense,
      weight=0.8,
      params={
        "sensor_name": "feet_ground_contact",
        "turn_air_time_threshold": 0.35,
        "lateral_air_time_threshold": 0.35,
        "minimum_contact_time": 0.02,
        "command_name": "twist",
        "command_threshold": 0.25,
        "pure_command_zero_threshold": 0.08,
      },
    ),
    # ── 五、普通前进步态 ──────────────────────────────────────────
    # 纯前进且速度不超过 1 m/s 时，鼓励脚部腾空。
    "feet_air_time": RewardTermCfg(
      func=mdp.feet_air_time,
      weight=1.0,
      params={
        "command_name": "twist",
        "vel_threshold": 0.15,
        "sensor_name": "feet_ground_contact",
        "forward_only": True,
        "maximum_forward_speed": 1.0,
        "pure_command_zero_threshold": 0.08,
      },
    ),
    # 慢速直行摆动脚的高度约束；以接触参考高度为零点，目标净空 8 cm。
    "walk_swing_foot_clearance": RewardTermCfg(
      func=mdp.walk_swing_foot_clearance,
      weight=-0.15,
      params={
        "sensor_name": "feet_ground_contact",
        "feet_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
        "contact_height": 0.06,
        "target_clearance": 0.08,
        "minimum_air_time": 0.16,
        "maximum_air_time": 0.36,
        "minimum_support_time": 0.04,
        "command_name": "twist",
        "minimum_command": 0.1,
        "maximum_forward_speed": 0.8,
        "include_turning": False,
      },
    ),
    # 前进步态的摆动时间目标为 0.6 s；只在对应命令范围内生效。
    "walk_air_time_tracking": RewardTermCfg(
      func=mdp.walk_air_time_tracking,
      weight=-2.0,
      params={
        "sensor_name": "feet_ground_contact",
        "target_air_time": 0.6,
        "std": 0.12,
        "minimum_support_time": 0.05,
        "command_name": "twist",
        "minimum_command": 0.1,
        "maximum_forward_speed": 1.0,
        "include_turning": False,
      },
    ),
    # 两脚最近一次完成的腾空时长不一致时惩罚；所有运动方向生效，站立命令关闭。
    "walk_air_time_symmetry": RewardTermCfg(
      func=mdp.forward_feet_air_time_symmetry_huber_l1,
      weight=-10.0,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "air_time_soft_range": 0.10,
        "huber_delta": 1.0,
        "minimum_command": 0.08,
        "warmup_seconds": 1.0,
        "min_air_time": 0.08,
      },
    ),
    # 限制落脚速度，减轻触地冲击；0.25 m/s 以内不惩罚。
    "touchdown_foot_velocity": RewardTermCfg(
      func=mdp.touchdown_foot_velocity,
      weight=-0.3,
      params={
        "sensor_name": "feet_ground_contact",
        "feet_cfg": SceneEntityCfg(
          "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
        ),
        "velocity_deadband": 0.25,
        "maximum_velocity": 2.0,
        "command_name": "twist",
        "minimum_command": 0.1,
        "maximum_forward_speed": 0.8,
        "include_turning": False,
      },
    ),
    # ── 六、转向／侧移的停滞补充项 ────────────────────────────────
    # 对明确的纯转向／纯侧移命令，惩罚移动过慢、停住或逆着命令移动。
    "dont_wait_turn_lateral": RewardTermCfg(
      func=mdp.dont_wait,
      weight=-0.5,
      params={
        "command_name": "twist",
        "command_threshold": 0.25,
        "velocity_threshold": 0.3,
        "stopped_velocity_threshold": 0.1,
        "pure_command_only": True,
        "pure_command_zero_threshold": 0.08,
        "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      },
    ),
  }
