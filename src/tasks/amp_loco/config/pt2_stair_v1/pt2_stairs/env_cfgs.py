"""PT2-Stairs environment: PT2-Watch with the ``pt2_stairs`` AMP dataset.

The environment, sensors, terrain and visual policy are those of ``PT2_watch``.
These things are changed:

* the AMP motion source is swapped to ``PT2_STAIRS_MOTION_DATASET_DIR`` (in
  ``rl_cfg.py``) and the motion-sampled startup resets use
  ``PT2_STAIRS_STARTUP_FORWARD_MOTION_FILES``;
* the delayed-reset robustness setup is disabled: the ``init_delayed_reset``
  and ``airborne_delay_reset`` events, the
  ``delayed_reset_default_joint_pose`` reward, its ``mean_delay_steps`` metric
  and the delay-reward mask parameters are removed.  Terminations reset
  immediately, as in a standard mjlab task;
* the generated terrain has non-zero spawn heights (stairs are about +0.49 m
  and inverted stairs about -0.46 m), so the absolute ``root_height_below_minimum``
  termination and the flat-task reset ranges / motion resets are replaced by
  the Watch-V1 terrain-aware versions;
* lateral sampling is absent: the pose command uses ``lin_vel_y=(0, 0)`` and
  the lateral-only ``pure_lateral_yaw`` reward is removed (the AMP dataset no
  longer contains side-stepping clips);
* the direct ``twist`` velocity command is replaced by the Watch-V1
  target-point command (``base_velocity``): a terrain target point is sampled
  and converted into a body-frame velocity command, with forward speed limited
  to ``vx = 0..1.0 m/s``.  PT2's adaptive gait phase is preserved by the local
  ``Pt2PoseVelocityCommand`` subclass;
* the stagnation penalty ``dont_wait`` is replaced by the *all-direction*
  variant (``weight=-0.5``, ``pure_command_only=False``, thresholds
  ``0.30 / 0.30 / 0.10``), so standing still while any axis is commanded is
  penalised, including forward walking.  The shared PT2 configuration keeps
  ``weight=-0.0`` with ``pure_command_only=True``, for which the term is inert
  on forward commands.

``PT2_watch`` itself is untouched: it keeps the old dataset, its ``twist``
command and its delayed-reset setup.
"""

from __future__ import annotations

import inspect

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from src.tasks.amp_loco import mdp
from ..pt2_watch.env_cfgs import pt2_watch_env_cfg
from src.tasks.amp_loco.mdp import track_anchor_linear_velocity_xy
from src.tasks.amp_loco.parkour.command import PoseVelocityCommandCfg
from src.tasks.amp_loco.parkour.mdp import (
  root_height_below_env_origin_minimum,
)

from .command import Pt2PoseVelocityCommandCfg

# Motion-sampled resets write an absolute root z from the motion clip, which
# does not match the +/-0.5 m stair spawn heights.  Watch-V1 uses the same
# parkour-style reset for every env, so PT2_stairs does too.
_DISABLED_MOTION_EVENTS = (
  "init_startup_forward_motion_loader",
  "reset_startup_forward_from_motion",
)
_RESET_POSITION_RANGE = {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)}
_RESET_VELOCITY_RANGE = {axis: (-0.2, 0.2) for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
_RESET_JOINT_POSITION_RANGE = (-0.15, 0.15)

# These are *explosion* limits, not "normal PT2 value" limits.  The guard only
# has to catch finite contact-solver blow-ups before they reach observations,
# rewards, or the empirical observation normalizer; it must not fire on ordinary
# stair impacts.
#
# Calibration evidence: the earlier values (qvel 1e2, qacc 1e3,
# qacc_warmstart 1e3, sensordata 1e4) flagged ~33% of 3072 PT2_stairs
# environments as out-of-range at *every* step, starting from iteration 0.  That
# terminated a third of the envs each step (mean episode length collapsed to
# ~33 steps, terrain curriculum stuck at level 0) and made the finite-safe
# runner drop ~24k of ~74k transitions per iteration.  A 1 m/s foot impact
# stopped inside one 0.0025 s physics step is already ~400 m/s^2 linear and
# thousands of rad/s^2 of joint acceleration, so those thresholds were
# impact-scale.
#
# The same task ran without any absolute-limit check for 72k iterations with
# zero dropped transitions (mean episode length ~900 steps, terrain level ~4.5).
# Its only failure was a cascade in the final ~200 iterations (5% of transitions
# dropped at iteration 72,057, 95% at 72,264), i.e. a genuine end-of-training
# blow-up, not the ordinary dynamics of the terrain.  This guard is meant to
# discard such rows when they happen, not to flag every stair landing.
#
# ``qacc_warmstart`` is intentionally absent: it is the solver's warm-start
# guess for the next step, not a physical state, and it is large by construction
# in contact-rich scenes.  Non-finite (NaN/Inf) values are always caught.
_PHYSICS_ABS_LIMITS = {
  "qpos": 1.0e4,
  "qvel": 1.0e3,
  "qacc": 1.0e6,
  "sensordata": 1.0e6,
}

# Delayed-reset robustness is intentionally not part of PT2_stairs.
_DISABLED_EVENTS = (
  "init_delayed_reset",
  "airborne_delay_reset",
  "force_delay_env_falls",
)
_DISABLED_REWARDS = (
  "delayed_reset_default_joint_pose",
  # The stairs dataset has no side-stepping motions, and the pose command never
  # requests lateral velocity, so this term is permanently zero.
  "pure_lateral_yaw",
)
_DISABLED_METRICS = ("mean_delay_steps",)
# ``mask_delay``/``delay_env_rew_ratio`` only matter when a delayed-reset mask
# exists; with the events gone they would be dead parameters, so drop them.
_DELAY_REWARD_PARAMS = ("mask_delay", "delay_env_rew_ratio")

# All-direction stagnation penalty for this task only.  The shared PT2
# configuration uses ``pure_command_only=True`` (only pure yaw / pure lateral
# commands are penalised), which never fires for this task's forward-dominant
# target-point command.  PT2_stairs therefore installs the all-direction
# variant (``pure_command_only`` defaults to False, so every commanded axis is
# checked, sign-aware, i.e. backwards commands too).  Weight and thresholds
# follow the existing ``base_velocity`` tasks (``yidong_vel``).
_DONT_WAIT_WEIGHT = -0.5
_DONT_WAIT_COMMAND_THRESHOLD = 0.30
_DONT_WAIT_VELOCITY_THRESHOLD = 0.30
_DONT_WAIT_STOPPED_VELOCITY_THRESHOLD = 0.10

# Target-point command used by Watch-V1, with PT2's forward-speed range.
_OLD_COMMAND_NAME = "twist"
_TARGET_COMMAND_NAME = "base_velocity"
_TARGET_LIN_VEL_X = (0.0, 1.0)
_TARGET_LIN_VEL_Y = (0.0, 0.0)
_TARGET_ANG_VEL_Z = (-1.0, 1.0)
_TARGET_RESAMPLING_S = (8.0, 12.0)


def _bind_command_name(term) -> None:
  """Bind a term to ``base_velocity``, including implicit ``twist`` defaults.

  Several standing/turn rewards accept ``command_name`` but omit it from their
  params, relying on the function default (``"twist"``).  Replacing the command
  term alone is not enough: those calls would still look up ``twist``.
  """
  params = term.params
  if "command_name" in params:
    if params["command_name"] == _OLD_COMMAND_NAME:
      params["command_name"] = _TARGET_COMMAND_NAME
    return
  try:
    signature = inspect.signature(term.func)
  except (TypeError, ValueError):
    return
  if "command_name" in signature.parameters:
    params["command_name"] = _TARGET_COMMAND_NAME


def _remap_command_name(cfg: ManagerBasedRlEnvCfg) -> None:
  """Point every ``twist`` reference at the new ``base_velocity`` command."""
  for group in cfg.observations.values():
    for term in group.terms.values():
      _bind_command_name(term)
  for term in cfg.rewards.values():
    _bind_command_name(term)
  for term in (cfg.curriculum or {}).values():
    _bind_command_name(term)
  for term in (cfg.metrics or {}).values():
    _bind_command_name(term)


def _target_point_command_cfg(
  old_twist: PoseVelocityCommandCfg,
) -> Pt2PoseVelocityCommandCfg:
  """Build the Watch-V1 target-point command with ``vx`` clamped to 0..1 m/s."""
  phase_cfg = getattr(old_twist, "gait_phase", None)
  if phase_cfg is None:
    raise RuntimeError("PT2_stairs expects PT2_gait's adaptive gait phase on 'twist'")
  return Pt2PoseVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=_TARGET_RESAMPLING_S,
    velocity_control_stiffness=2.0,
    heading_control_stiffness=2.0,
    only_positive_lin_vel_x=True,
    ranges=PoseVelocityCommandCfg.Ranges(
      lin_vel_x=_TARGET_LIN_VEL_X,
      lin_vel_y=_TARGET_LIN_VEL_Y,
      ang_vel_z=_TARGET_ANG_VEL_Z,
    ),
    lin_vel_threshold=0.0,
    ang_vel_threshold=0.0,
    rel_standing_envs=0.05,
    target_dis_threshold=0.4,
    gait_phase=phase_cfg,
  )


def pt2_stairs_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Build PT2-Watch, swap in ``pt2_stairs``, remove delayed reset, use pose command."""
  cfg = pt2_watch_env_cfg(play=play)

  # Register the guard explicitly for this task.  It runs before the automatic
  # per-environment reset and exposes its row mask to FiniteSafeAMPOnPolicyRunner,
  # which removes the transition from PPO, AMP, symmetry loss, and normalization.
  cfg.terminations = {
    "non_finite_physics": TerminationTermCfg(
      func=mdp.non_finite_physics,
      params={"abs_limits": dict(_PHYSICS_ABS_LIMITS)},
    ),
    **cfg.terminations,
  }

  for name in _DISABLED_MOTION_EVENTS:
    cfg.events.pop(name, None)

  # The stock 3-D tracker compares the anchor's world z velocity against a
  # zero z target, which penalises climbing.  Stairs need vertical motion, so
  # track only the horizontal command here (PT2_watch keeps the 3-D term).
  cfg.rewards["track_anchor_linear_velocity"].func = (
    track_anchor_linear_velocity_xy
  )

  # Standing still in front of a gap / stair is almost free for the shared
  # configuration (weight -0.0) while falling costs -200, so the policy settles
  # on a "stop at the edge" local optimum.  Install the all-direction
  # ``dont_wait`` for PT2_stairs only: the inherited term is restricted to pure
  # yaw / pure lateral commands (``pure_command_only=True``) and would stay at
  # exactly zero here, because the target-point command is forward-dominant.
  cfg.rewards["dont_wait"] = RewardTermCfg(
    func=mdp.dont_wait,
    weight=_DONT_WAIT_WEIGHT,
    params={
      "command_name": _TARGET_COMMAND_NAME,
      "command_threshold": _DONT_WAIT_COMMAND_THRESHOLD,
      "velocity_threshold": _DONT_WAIT_VELOCITY_THRESHOLD,
      "stopped_velocity_threshold": _DONT_WAIT_STOPPED_VELOCITY_THRESHOLD,
    },
  )

  # Terrain heights are non-zero on stairs, so use Watch-V1's terrain-relative
  # fall check and its tighter parkour reset.
  cfg.terminations["bad_base_height"].func = root_height_below_env_origin_minimum
  # PT2_gait raises the threshold to 0.30 m for its delayed-reset window; stairs
  # inherit from PT2_watch but have no delay window, so keep the original value.
  cfg.terminations["bad_base_height"].params["minimum_height"] = 0.20
  # Re-declare the two reset events exactly like yidong_watch_v1.
  cfg.events["reset_base"] = EventTermCfg(
    func=envs_mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "pose_range": dict(_RESET_POSITION_RANGE),
      "velocity_range": dict(_RESET_VELOCITY_RANGE),
    },
  )
  cfg.events["reset_robot_joints"] = EventTermCfg(
    func=envs_mdp.reset_joints_by_offset,
    mode="reset",
    params={
      "position_range": _RESET_JOINT_POSITION_RANGE,
      "velocity_range": (0.0, 0.0),
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
    },
  )

  if _OLD_COMMAND_NAME not in cfg.commands:
    raise RuntimeError(f"PT2_stairs expected command {_OLD_COMMAND_NAME!r}")
  old_twist = cfg.commands.pop(_OLD_COMMAND_NAME)
  cfg.commands[_TARGET_COMMAND_NAME] = _target_point_command_cfg(old_twist)
  _remap_command_name(cfg)

  # Match InstinctLab parkour: terrain promotion is gated by linear tracking;
  # a zero yaw threshold keeps the shared tracking_exp_vel term from blocking
  # stair progression on target-point heading changes.
  cfg.curriculum["terrain_levels"].params["ang_vel_threshold"] = (0.0, 0.0)

  for name in _DISABLED_EVENTS:
    cfg.events.pop(name, None)
  for name in _DISABLED_REWARDS:
    cfg.rewards.pop(name, None)
  if cfg.metrics is not None:
    for name in _DISABLED_METRICS:
      cfg.metrics.pop(name, None)
  for term in cfg.rewards.values():
    for name in _DELAY_REWARD_PARAMS:
      term.params.pop(name, None)
  return cfg


def pt2_stairs_env_cfg_factory(play: bool = False) -> ManagerBasedRlEnvCfg:
  return pt2_stairs_env_cfg(play=play)


__all__ = ["pt2_stairs_env_cfg", "pt2_stairs_env_cfg_factory"]
