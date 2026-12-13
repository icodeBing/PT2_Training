"""PT2 locomotion with adaptive gait phase, body pitch, and foot placement costs."""

import math
from copy import deepcopy
from functools import wraps

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from src.assets.robots.pt2.pt2_constants import PT2_JOINT_NAMES
from src.tasks.amp_loco import mdp
from .pt2_base.constants import PT2_FOOT_BODY_NAMES, PT2_ROOT_NAME
from .pt2_base.env_cfgs import pt2_env_cfg
from src.tasks.velocity.mdp import (
  AdaptiveGaitPhaseCfg,
  UniformVelocityCommandCfg,
)

from .constants import PT2_GAIT_MOTION_DIR, PT2_GAIT_STARTUP_MOTION_FILES

PHASE_COMMAND_THRESHOLD = 0.06
SELF_COLLISION_FORCE_THRESHOLD = 1.0
STANDING_PITCH = math.radians(5.0)
# Reference cadence was measured from PT2 joint trajectories.  The phase
# parameter is twice the full-cycle frequency because an entire left-right
# cycle corresponds to two half-cycle phase advances.
GAIT_CADENCE_OFFSET = 0.78
GAIT_CADENCE_SLOPE = 1.225
GAIT_CADENCE_RANGE = (1.2, 2.0)
PURE_LATERAL_CADENCE_SCALE = 1.5
PURE_TURN_CADENCE_SCALE = 1.5
FORWARD_CADENCE_SCALE = 1.3
# Backward stepping at the same speed is harder than forward, so a pure
# backward command runs the phase clock 1.2x faster than the forward cadence.
BACKWARD_CADENCE_SCALE = 1.2
WALK_CONTACT_DUTY = 0.60
RUN_CONTACT_DUTY = 0.30
RUN_START_SPEED = 0.85
RUN_FULL_SPEED = 1.35

# Rewards that stay active while a delayed reset is in progress.  Every other
# task reward is masked, so this set is what the policy can optimise inside the
# window.  Keep it purely negative: a positive term here (the former
# ``delayed_reset_default_joint_pose``) rewards moving the joints towards the
# standing pose, which on the ground or while being lifted looks like flailing.
DELAY_RECOVERY_REWARD_TERMS = (
  "joint_acc_l2",
  "joint_pos_limits",
  "action_rate_l2",
  "foot_slip",
  "self_collisions",
)

# PT2 stands at a 0.417 m root height.  The shared PT2 threshold (0.20 m) misses
# robots that settle on the ground while kneeling or squatting, so the delay
# counter never accumulates and the recovery window never opens.
GAIT_FALLEN_MIN_ROOT_HEIGHT = 0.30
RECOVERY_JOINT_VELOCITY_WEIGHT = -0.01


def _zero_reward_during_delay(func):
  """Keep a reward unchanged normally and zero it during delayed reset."""

  @wraps(func)
  def wrapped(env, **kwargs):
    value = func(env, **kwargs)
    delay_mask = getattr(env, "_delay_reward_mask", None)
    if not isinstance(delay_mask, torch.Tensor):
      return value
    return torch.where(
      delay_mask.to(device=value.device, dtype=torch.bool),
      torch.zeros_like(value),
      value,
    )

  return wrapped


def _configure_delay_recovery_rewards(
  cfg: ManagerBasedRlEnvCfg,
) -> ManagerBasedRlEnvCfg:
  """Keep only recovery pose and regular safety costs during delayed reset."""
  missing = set(DELAY_RECOVERY_REWARD_TERMS) - set(cfg.rewards)
  if missing:
    raise ValueError(
      "PT2_gait recovery reward whitelist references missing terms: "
      f"{sorted(missing)}"
    )

  preserved = set(DELAY_RECOVERY_REWARD_TERMS)
  for name, term in cfg.rewards.items():
    if name not in preserved:
      term.func = _zero_reward_during_delay(term.func)
  return cfg


def _configure_gait_phase(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Add command-gated phase observations and contact-timing supervision."""
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)

  # PT2's left and right knee hinges both use the +Y axis.  A positive phase
  # residual therefore has the same sign on both sides.
  phase_cfg = AdaptiveGaitPhaseCfg(
    kinematic_joint_names=("left_knee_pitch_joint", "right_knee_pitch_joint"),
    kinematic_joint_signs=(1.0, 1.0),
    cadence_offset=GAIT_CADENCE_OFFSET,
    cadence_slope=GAIT_CADENCE_SLOPE,
    cadence_range=GAIT_CADENCE_RANGE,
    pure_lateral_cadence_scale=PURE_LATERAL_CADENCE_SCALE,
    pure_turn_cadence_scale=PURE_TURN_CADENCE_SCALE,
    forward_cadence_scale=FORWARD_CADENCE_SCALE,
    backward_cadence_scale=BACKWARD_CADENCE_SCALE,
    turning_radius=0.12,
    command_threshold=PHASE_COMMAND_THRESHOLD,
    min_joint_amplitude=0.08,
    full_joint_amplitude=0.35,
    correction_gain=0.75,
    max_correction_rate=0.12,
    stop_correction_rate=0.75,
    zero_observation_when_inactive=True,
    use_kinematic_correction=False,
    restart_at_zero_on_activation=True,
  )
  twist.gait_phase = phase_cfg

  for group_name in ("actor", "critic"):
    cfg.observations[group_name].terms["gait_phase"] = ObservationTermCfg(
      func=mdp.gait_phase,
      params={"command_name": "twist"},
    )

  cfg.rewards["gait_phase_contact"] = RewardTermCfg(
    func=mdp.gait_phase_contact_schedule_speed_adaptive,
    weight=2.0,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "walk_duty_factor": WALK_CONTACT_DUTY,
      "run_duty_factor": RUN_CONTACT_DUTY,
      "run_start_speed": RUN_START_SPEED,
      "run_full_speed": RUN_FULL_SPEED,
      "transition_width": 0.025,
      "reward_margin": 0.10,
      "activity_timeout": 1.0,
      "foot_names": PT2_FOOT_BODY_NAMES,
    },
  )

  return cfg


def _configure_fallen_delay(
  cfg: ManagerBasedRlEnvCfg,
) -> ManagerBasedRlEnvCfg:
  """Configure PT2_gait's delayed reset after a fall.

  Raise the fall height threshold from 0.20 m to 0.30 m, so a robot that
  settles on the ground (kneeling, squatting, hips just above the old
  threshold) is still classified as fallen and the delay counter keeps
  accumulating instead of being cleared after one or two steps.

  The recovery-pose reward is disabled here: inside the window it rewarded
  moving the joints towards the default standing pose, which is exactly the
  flailing we want to remove.  The term stays in ``cfg.rewards`` so other PT2
  tasks that reference it keep working; its weight is zero, and
  ``_configure_delay_recovery_rewards`` additionally masks it during the
  window.
  """
  cfg.terminations["bad_base_height"].params["minimum_height"] = (
    GAIT_FALLEN_MIN_ROOT_HEIGHT
  )
  cfg.rewards["delayed_reset_default_joint_pose"].weight = 0.0

  return cfg


def _recovery_state_masks(env) -> tuple[torch.Tensor, torch.Tensor]:
  """Identify fallen and lifted rows before the environment resets."""
  active = env._delay_reward_mask
  manager = env.termination_manager
  lifted = getattr(manager, "_runtime_delay_env_mask", None)
  lifted = torch.zeros_like(active) if lifted is None else active & lifted
  fall_detected = manager.get_term("bad_orientation") | manager.get_term("bad_base_height")
  fallen = active & fall_detected & ~lifted
  return fallen, lifted


def _recovery_joint_vel_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Charge joint motion in either recovery window, using the pre-reset mask."""
  fallen, lifted = _recovery_state_masks(env)
  cost = mdp.joint_vel_l2(env, asset_cfg)
  log = env.extras.setdefault("log", {})
  for name, mask in (("fallen", fallen), ("lifted", lifted)):
    log[f"Metrics/recovery/{name}_fraction"] = mask.float().mean()
    # Divide by the corresponding fraction after rollout averaging to get the
    # conditional mean squared joint speed without bias from steps with no samples.
    log[f"Metrics/recovery/{name}_joint_vel_sq"] = (
      torch.where(mask, cost, 0.0).mean() / len(PT2_JOINT_NAMES)
    )
  return torch.where(fallen | lifted, cost, 0.0)


def pt2_gait_env_cfg(
  play: bool = False, *, recovery_stillness: bool = True
) -> ManagerBasedRlEnvCfg:
  """Create PT2 with phase-conditioned contact, pitch, and foot placement rewards."""
  cfg = _configure_gait_phase(pt2_env_cfg(play=play, startup_forward=True))
  if not play:
    # Split encoder bias by joint group so ankle pitch and roll use a wider range.
    cfg.events["encoder_bias"].params["asset_cfg"] = SceneEntityCfg(
      "robot",
      joint_names=tuple(name for name in PT2_JOINT_NAMES if "_ankle_" not in name),
    )
    cfg.events["ankle_encoder_bias"] = EventTermCfg(
      func=dr.encoder_bias,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_ankle_.*",)),
        "bias_range": (-0.12, 0.12),
      },
    )
  # Keep the strongest self-contact and all physics substeps so a brief arm/hip
  # or knee/knee impact cannot disappear before the policy-step reset check.
  for sensor in cfg.scene.sensors:
    if sensor.name == "self_collision":
      sensor.reduce = "maxforce"
      sensor.history_length = cfg.decimation
  cfg.terminations["self_collision"] = TerminationTermCfg(
    func=mdp.illegal_contact_outside_delayed_reset,
    params={
      "sensor_name": "self_collision",
      "force_threshold": SELF_COLLISION_FORCE_THRESHOLD,
    },
  )
  # Recovery contacts are filtered above; upright contact failures still
  # bypass the delay even when the robot belongs to the fixed delay subset.
  cfg.events["init_delayed_reset"].params["immediate_termination_terms"] = (
    "self_collision",
  )
  # Align inherited standing costs with the pitch reward's forward-lean target.
  cfg.rewards["stand_base_pitch"].params["target_pitch"] = STANDING_PITCH
  cfg.rewards["base_orientation"].params["standing_pitch"] = STANDING_PITCH
  cfg.rewards["stand_base_height"] = RewardTermCfg(
    func=mdp.stand_root_height_tracking_exp,
    weight=3.0,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "target_height": 0.417,
      "std": 0.05,
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  cfg.rewards["base_pitch_tracking"] = RewardTermCfg(
    func=mdp.torso_pitch_tracking_exp,
    weight=0.5,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      "speed_threshold": 0.15,
      "moving_pitch": math.radians(5.0),
      "standing_pitch": STANDING_PITCH,
      "std": math.radians(5.0),
    },
  )
  # Keep hip roll near the default pose during both standing and locomotion.
  cfg.rewards["hip_roll_deviation_l2"] = RewardTermCfg(
    func=mdp.joint_deviation_l2,
    weight=-0.5,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("left_hip_roll_joint", "right_hip_roll_joint")
      ),
    },
  )
  cfg.rewards["forward_feet_min_width"] = RewardTermCfg(
    func=mdp.forward_feet_min_width_penalty,
    weight=-0.5,
    params={
      "feet_cfg": SceneEntityCfg(
        "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
      ),
      "torso_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      "command_name": "twist",
      "minimum_width": 0.16,
      "width_scale": 0.04,
      "minimum_forward_speed": 0.1,
      "lateral_command_threshold": 0.08,
      "yaw_command_threshold": 0.08,
    },
  )
  # Keep the feet side by side during pure lateral commands, in both support
  # and swing. The heading-only projection ignores foot height and body tilt.
  cfg.rewards["pure_lateral_feet_alignment"] = RewardTermCfg(
    func=mdp.pure_lateral_feet_alignment_penalty,
    weight=-0.5,
    params={
      "feet_cfg": SceneEntityCfg(
        "robot", body_names=PT2_FOOT_BODY_NAMES, preserve_order=True
      ),
      "torso_cfg": SceneEntityCfg("robot", body_names=(PT2_ROOT_NAME,)),
      "command_name": "twist",
      "position_deadband": 0.02,
      "position_scale": 0.04,
      "minimum_lateral_speed": 0.1,
      "forward_command_threshold": 0.08,
      "yaw_command_threshold": 0.08,
    },
  )
  # Replace only PT2_gait's motion references.  Other PT2 tasks keep their
  # existing dataset, and no source npz is modified.
  for event_name in (
    "init_startup_forward_motion_loader",
    "reset_startup_forward_from_motion",
  ):
    params = cfg.events[event_name].params
    params["motion_files"] = PT2_GAIT_STARTUP_MOTION_FILES
    params["fallback_motion_dir"] = PT2_GAIT_MOTION_DIR
  cfg = _configure_fallen_delay(cfg)
  cfg = _configure_delay_recovery_rewards(cfg)
  if recovery_stillness:
    cfg.rewards["recovery_joint_vel_l2"] = RewardTermCfg(
      func=_recovery_joint_vel_l2,
      weight=RECOVERY_JOINT_VELOCITY_WEIGHT,
      params={"asset_cfg": SceneEntityCfg("robot")},
    )
    if not play:
      # Sample a fall on the existing fixed subset even after natural falls
      # become rare. The event skips rows already in a delayed fall.
      cfg.events["force_delay_env_falls"] = EventTermCfg(
        func=mdp.force_delay_env_falls,
        mode="step",
        params={
          "speed_range": (2.0, 3.0),
          "angular_rate_range": (-1.5, 1.5),
          "cooldown_s": (4.0, 8.0),
        },
      )
  # The robot asset and mjlab terrain defaults contain mutable objects.
  return deepcopy(cfg)
