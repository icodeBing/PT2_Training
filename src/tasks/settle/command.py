"""Apply PT2 upper-body loads and generate compliance and walking targets."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from src.tasks.velocity.mdp.velocity_command import (
  AdaptiveGaitPhaseCfg,
  commanded_gait_targets,
)

if TYPE_CHECKING:
  import viser
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


# PT2 has 4 upper-body contact points:
#   0: left hand/wrist tip (local offset (0, +0.17, 0) on left_elbow_pitch_link)
#   1: right hand/wrist tip (local offset (0, -0.17, 0) on right_elbow_pitch_link)
#   2: left upper arm (left_shoulder_yaw_link origin)
#   3: right upper arm (right_shoulder_yaw_link origin)
# Forces at the wrist points are transmitted to the load-bearing forearm links
# with the exact moment arm about each link's COM.
_LOAD_BODIES = (
  "left_elbow_pitch_link",
  "right_elbow_pitch_link",
  "left_shoulder_yaw_link",
  "right_shoulder_yaw_link",
)
_POINT_LOCAL_OFFSETS = (
  (0.0, 0.17, 0.0),
  (0.0, -0.17, 0.0),
  (0.0, 0.0, 0.0),
  (0.0, 0.0, 0.0),
)
_NUM_POINTS = len(_LOAD_BODIES)

_BODY_MASKS: dict[str, tuple[bool, bool, bool, bool]] = {
  "left_wrist": (True, False, False, False),
  "right_wrist": (False, True, False, False),
  "both_wrists": (True, True, False, False),
  "left_upper_arm": (False, False, True, False),
  "right_upper_arm": (False, False, False, True),
  "both_upper_arms": (False, False, True, True),
  "all_upper": (True, True, True, True),
}


def limit_norm(vector: torch.Tensor, limit: float | torch.Tensor) -> torch.Tensor:
  return vector * (limit / vector.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(
    max=1.0
  )


def excess_force(force_xy: torch.Tensor, safe: torch.Tensor) -> torch.Tensor:
  magnitude = force_xy.norm(dim=-1, keepdim=True)
  return force_xy * ((magnitude - safe).clamp_min(0.0) / magnitude.clamp_min(1e-6))


def follow_pull_yaw_rate(
  delta_theta: torch.Tensor,
  gain: float,
  deadband_rad: float,
  max_rate: float,
) -> torch.Tensor:
  """Auto-align yaw rate with a soft angle deadband to prevent single-arm yaw limit cycles."""
  excess = torch.sign(delta_theta) * (delta_theta.abs() - deadband_rad).clamp_min(0.0)
  return (gain * excess).clamp(-max_rate, max_rate)


@dataclass(kw_only=True)
class SettleCommandCfg(CommandTermCfg):
  """Force-compliant threshold-following command tuned for PT2 (~21.2 kg, 0.417 m)."""

  # Event duration is replaced by the sum of its sampled ramp/hold phases.
  resampling_time_range: tuple[float, float] = (1.0, 1.0)
  debug_vis: bool = True
  # Tuned to PT2's 21.2 kg mass (~18.7 Nm static tipping torque limit).
  safe_range: tuple[float, float] = (2.5, 8.0)
  ramp_range_s: tuple[float, float] = (0.8, 2.0)
  hold_range_s: tuple[float, float] = (6.0, 18.0)
  spring_stiffness_range: tuple[float, float] = (5.0, 140.0)
  constant_probability: float = 0.65
  max_load: float = 22.0
  # Steady-state v_ref = excess_force / body_damping.
  # With excess in [2, 10] N and damping=22, v_ref spans [0.09, 0.45] m/s.
  body_damping: float = 22.0
  body_vel_limit: float = 0.60
  curriculum_steps: int = 0
  # Two-stage physical force curriculum: ramp physical wrench applied to MuJoCo
  # from 0.20 -> 1.00 over these steps while keeping full admittance velocity
  # targets from step 0 so PT2 learns clean omnidirectional stepping first.
  physical_force_curriculum_steps: int = 0
  pure_axis_probability: float = 0.50
  # Deterministic horizontal wrench for play/validation, with zero load after hold.
  test_force_xy: tuple[float, float] | None = None
  test_safe: float = 8.0
  test_point: int = 0
  test_delay_s: float = 2.0
  test_hold_s: float = 8.0
  # Optional PT2_gait omnidirectional gait phase oscillator.
  gait_phase: AdaptiveGaitPhaseCfg | None = None
  # Human-like heading arbitration:
  # - "follow_pull": RC yaw overrides -> forward/lateral pulls align smoothly ->
  #   rear pulls (> backward_enter_deg, hysteresis exit < backward_exit_deg) walk
  #   backward without spinning 180 deg -> rest latches current heading.
  # - "fixed": legacy locked initial_heading mode.
  heading_mode: str = "follow_pull"
  rc_yaw_rate_range: tuple[float, float] = (0.25, 0.80)
  rc_turn_in_place_probability: float = 0.20
  rc_steer_while_pull_probability: float = 0.15
  heading_turn_gain: float = 0.8
  heading_turn_deadband_deg: float = 12.0
  max_turn_yaw_rate: float = 0.80
  backward_enter_deg: float = 125.0
  backward_exit_deg: float = 105.0
  turn_stepping_radius: float = 0.15

  def build(self, env: ManagerBasedRlEnv) -> SettleCommand:
    return SettleCommand(self, env)


class SettleCommand(CommandTerm):
  cfg: SettleCommandCfg

  def __init__(self, cfg: SettleCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if cfg.test_force_xy is not None:
      if not all(math.isfinite(x) for x in cfg.test_force_xy) or not (
        math.isfinite(cfg.test_safe) and cfg.test_safe > 0
      ):
        raise ValueError("Fixed force must be finite and safe must be positive.")
      if not 0 <= cfg.test_point < _NUM_POINTS:
        raise ValueError("Invalid fixed-force body index.")
    self.robot = env.scene["robot"]
    self._load_bodies, _ = self.robot.find_bodies(_LOAD_BODIES, preserve_order=True)
    self._local_offsets = torch.tensor(
      _POINT_LOCAL_OFFSETS, device=self.device, dtype=torch.float32
    )
    self.nominal, self.mass = self._standing_geometry()
    # Limit virtual displacement in the stand frame (scaled for PT2 arm length).
    self.travel = self.nominal.new_tensor([0.12, 0.12, 0.07, 0.07])[None, :, None]
    n = self.num_envs
    self.safe = torch.full((n, 1), cfg.safe_range[1], device=self.device)
    self.initial_heading = torch.zeros(n, device=self.device)
    self.hold_heading = torch.zeros(n, device=self.device)
    self.heading_error = torch.zeros_like(self.initial_heading)
    self.rc_yaw_rate = torch.zeros(n, device=self.device)
    self.rc_yaw_rate_active = torch.zeros(n, device=self.device)
    self.target_yaw_rate = torch.zeros(n, device=self.device)
    self.pull_angle_error = torch.zeros(n, device=self.device)
    self.rc_active = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.backward_mode = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.turn_align_mode = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.initialized = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.mask = torch.zeros(n, _NUM_POINTS, dtype=torch.bool, device=self.device)
    self.spring = torch.zeros_like(self.initialized)
    self.ramp = torch.ones(n, 2, device=self.device)
    self.duration = torch.zeros_like(self.initial_heading)
    self.test_time = torch.zeros_like(self.duration)
    self.ramp_factor = torch.zeros_like(self.initial_heading)
    self.stiffness = torch.zeros(n, _NUM_POINTS, 1, device=self.device)
    self.anchor = torch.zeros(n, _NUM_POINTS, 3, device=self.device)
    self.constant_load = torch.zeros_like(self.anchor)
    self.load = torch.zeros_like(self.anchor)
    self.applied_load = torch.zeros_like(self.anchor)
    self.follow_force = torch.zeros(n, 2, device=self.device)
    self.body_velocity = torch.zeros(n, 2, device=self.device)
    self.offset = torch.zeros_like(self.anchor)
    self.hand_velocity = torch.zeros_like(self.anchor)
    self.expected_load = torch.zeros_like(self.anchor)
    self._command = torch.zeros(n, 3, device=self.device)
    # PT2_gait omnidirectional alternating gait phase clock.
    self.gait_phase = torch.zeros(n, device=self.device)
    self.gait_phase_active = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.gait_phase_target_cadence = torch.zeros(n, device=self.device)
    # Optional Viser GUI handles populated during interactive playback.
    self._gui_enabled: viser.GuiCheckboxHandle | None = None
    self._gui_mode: viser.GuiDropdownHandle | None = None
    self._gui_force: viser.GuiSliderHandle | None = None
    self._gui_stiffness: viser.GuiSliderHandle | None = None
    self._gui_offset: viser.GuiSliderHandle | None = None
    self._gui_yaw: viser.GuiSliderHandle | None = None
    self._gui_pitch: viser.GuiSliderHandle | None = None
    self._gui_safe: viser.GuiSliderHandle | None = None
    self._gui_body: viser.GuiDropdownHandle | None = None
    self._gui_rc_yaw: viser.GuiSliderHandle | None = None
    self._gui_status: viser.GuiHtmlHandle | None = None
    self._gui_get_env_idx: Callable[[], int] | None = None

  def effective_stepping_speed(self) -> torch.Tensor:
    """Combined translational + turning speed used to gate stepping & gait posture."""
    return (
      self.body_velocity.norm(dim=-1)
      + self.cfg.turn_stepping_radius * self.target_yaw_rate.abs()
    )

  def rc_heading_obs_angle(self) -> torch.Tensor:
    """Heading angle encoded into the 2-D [cos, sin] actor observation slot.

    In ``follow_pull`` mode this carries ONLY the operator RC yaw-rate command
    (0 when the RC stick is centered -> [1, 0]), keeping real-robot deployment
    100% free of F/T sensors and compass drift while preserving mirror symmetry.
    """
    if self.cfg.heading_mode == "fixed":
      return self.heading_error
    return (
      self.rc_yaw_rate_active / max(float(self.cfg.heading_turn_gain), 1e-3)
    ).clamp(-1.0, 1.0)

  @property
  def command(self) -> torch.Tensor:
    """Planar tracking command in body yaw coordinates for locomotion rewards."""
    return self._command

  @property
  def gait_phase_observation(self) -> torch.Tensor | None:
    """Return (sin(2pi*phase), cos(2pi*phase)) matching PT2_gait's observation."""
    phase_cfg = self.cfg.gait_phase
    if phase_cfg is None:
      return None
    angle = 2.0 * math.pi * self.gait_phase
    obs = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
    if phase_cfg.zero_observation_when_inactive:
      obs = torch.where(
        self.gait_phase_active.unsqueeze(-1), obs, torch.zeros_like(obs)
      )
    return obs

  def _update_gait_phase(self, dt: float) -> None:
    phase_cfg = self.cfg.gait_phase
    if phase_cfg is None:
      return
    _, gait_speed, cadence, _ = commanded_gait_targets(
      self._command,
      phase_cfg.cadence_offset,
      phase_cfg.cadence_slope,
      phase_cfg.cadence_range,
      phase_cfg.turning_radius,
      getattr(phase_cfg, "pure_lateral_cadence_scale", 1.0),
      getattr(phase_cfg, "pure_turn_cadence_scale", 1.0),
      getattr(phase_cfg, "command_threshold", 0.05),
      getattr(phase_cfg, "forward_cadence_scale", 1.0),
      getattr(phase_cfg, "backward_cadence_scale", 1.0),
    )
    active = gait_speed >= phase_cfg.command_threshold
    if phase_cfg.restart_at_zero_on_activation:
      newly_active = active & ~self.gait_phase_active
      self.gait_phase = torch.where(
        ~active,
        torch.zeros_like(self.gait_phase),
        torch.where(
          newly_active,
          torch.zeros_like(self.gait_phase),
          torch.remainder(self.gait_phase + 0.5 * cadence * dt, 1.0),
        ),
      )
    else:
      self.gait_phase = torch.where(
        active,
        torch.remainder(self.gait_phase + 0.5 * cadence * dt, 1.0),
        torch.zeros_like(self.gait_phase),
      )
    self.gait_phase_active = active
    self.gait_phase_target_cadence = torch.where(
      active, cadence, torch.zeros_like(cadence)
    )

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    self.initialized[env_ids] = False
    self.offset[env_ids] = 0.0
    self.hand_velocity[env_ids] = 0.0
    self.body_velocity[env_ids] = 0.0
    self.applied_load[env_ids] = 0.0
    self.test_time[env_ids] = 0.0
    self.rc_yaw_rate[env_ids] = 0.0
    self.rc_yaw_rate_active[env_ids] = 0.0
    self.target_yaw_rate[env_ids] = 0.0
    self.pull_angle_error[env_ids] = 0.0
    self.rc_active[env_ids] = False
    self.backward_mode[env_ids] = False
    self.turn_align_mode[env_ids] = False
    self.gait_phase[env_ids] = 0.0
    self.gait_phase_active[env_ids] = False
    self.gait_phase_target_cadence[env_ids] = 0.0
    return super().reset(env_ids)

  def _standing_geometry(self) -> tuple[torch.Tensor, float]:
    model = self._env.sim.mj_model
    data = mujoco.MjData(model)
    root = model.body("robot/base_link").id
    root_qadr = model.jnt_qposadr[model.body_jntadr[root]]
    default_root = self.robot.data.default_root_state[0, :7].cpu().numpy()
    data.qpos[root_qadr : root_qadr + 7] = default_root
    for name, value in zip(
      self.robot.joint_names, self.robot.data.default_joint_pos[0].tolist(), strict=True
    ):
      data.qpos[model.joint(f"robot/{name}").qposadr[0]] = value
    mujoco.mj_kinematics(model, data)
    root_pos = data.xpos[root]
    root_rot = data.xmat[root].reshape(3, 3)
    pts_w = []
    for body_name, local_off in zip(_LOAD_BODIES, _POINT_LOCAL_OFFSETS, strict=True):
      bid = model.body(f"robot/{body_name}").id
      b_pos = data.xpos[bid]
      b_rot = data.xmat[bid].reshape(3, 3)
      pts_w.append(b_pos + b_rot @ np.asarray(local_off, dtype=np.float64))
    nominal = (np.stack(pts_w, axis=0) - root_pos) @ root_rot
    return torch.as_tensor(nominal, device=self.device, dtype=torch.float32), float(
      model.body_subtreemass[root]
    )

  def _uniform(
    self, dims: tuple[int, ...], bounds: tuple[float, float]
  ) -> torch.Tensor:
    return torch.empty(dims, device=self.device).uniform_(*bounds)

  def _point_positions_w(self, ids: torch.Tensor | slice) -> torch.Tensor:
    data = self.robot.data
    body_pos = data.body_link_pos_w[ids][:, self._load_bodies]
    body_quat = data.body_link_quat_w[ids][:, self._load_bodies]
    offsets = self._local_offsets.unsqueeze(0).expand_as(body_pos)
    return body_pos + quat_apply(body_quat, offsets)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    cfg = self.cfg
    n = len(env_ids)
    if cfg.test_force_xy is not None:
      self.safe[env_ids] = cfg.test_safe
      self.spring[env_ids] = False
      self.mask[env_ids] = False
      self.mask[env_ids, cfg.test_point] = True
      self.constant_load[env_ids] = 0.0
      self.constant_load[env_ids, cfg.test_point, :2] = self.safe.new_tensor(
        cfg.test_force_xy
      )
      self.duration[env_ids] = cfg.test_delay_s + cfg.test_hold_s + 2.0
      self.time_left[env_ids] = 1e6
      return

    # Sample active contact set and total force, then distribute across active points.
    category = torch.rand(n, 1, device=self.device)
    side = torch.randint(0, 2, (n, 1), device=self.device)
    point_id = torch.arange(_NUM_POINTS, device=self.device)[None, :]
    mask = torch.where(
      category < 0.82,
      ((category >= 0.12) & (point_id == side)) | ((category >= 0.60) & (point_id < 2)),
      torch.rand(n, _NUM_POINTS, device=self.device) < 0.5,
    )
    mask |= (category >= 0.82) & ~mask.any(dim=-1, keepdim=True) & (point_id == side)
    self.mask[env_ids] = mask
    safe = self._uniform((n, 1), cfg.safe_range)
    self.safe[env_ids] = safe
    self.spring[env_ids] = torch.rand(n, device=self.device) >= cfg.constant_probability
    self.ramp[env_ids] = ramps = self._uniform((n, 2), cfg.ramp_range_s)
    duration = ramps.sum(dim=-1) + self._uniform((n,), cfg.hold_range_s)
    self.duration[env_ids] = duration
    self.time_left[env_ids] = duration

    curriculum = 1.0
    if cfg.curriculum_steps:
      curriculum = 0.35 + 0.65 * min(
        self._env.common_step_counter / cfg.curriculum_steps, 1.0
      )
    regime = torch.rand(n, 1, device=self.device)
    newtons = torch.where(
      regime < 0.20,
      safe * self._uniform((n, 1), (0.2, 0.9)),
      torch.where(
        regime < 0.35,
        safe * self._uniform((n, 1), (0.9, 1.1)),
        safe + curriculum * self._uniform((n, 1), (2.0, 10.0)),
      ),
    )
    random_azimuth = self._uniform((n, 1), (-math.pi, math.pi))
    axis_idx = torch.randint(0, 4, (n, 1), device=self.device)
    axis_angles = self.safe.new_tensor([0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi])
    pure_axis_azimuth = axis_angles[axis_idx]
    use_pure_axis = torch.rand(n, 1, device=self.device) < cfg.pure_axis_probability
    azimuth = torch.where(use_pure_axis, pure_axis_azimuth, random_azimuth)
    direction = torch.cat(
      (azimuth.cos(), azimuth.sin(), torch.zeros_like(azimuth)), dim=-1
    )
    self.constant_load[env_ids] = (
      direction * newtons / mask.sum(1, keepdim=True).clamp_min(1)
    )[:, None, :] * mask[:, :, None]

    # Share one pull direction across active points so multi-point springs do not cancel.
    spring_direction = torch.randn(n, 1, 3, device=self.device)
    spring_direction[..., 2] *= 0.25
    spring_direction = torch.nn.functional.normalize(spring_direction, dim=-1).expand(
      -1, _NUM_POINTS, -1
    )
    distance = torch.where(
      torch.rand(n, 1, 1, device=self.device) < 0.5,
      self._uniform((n, 1, 1), (0.08, 0.18)),
      0.15,
    )
    self.anchor[env_ids] = self.nominal + spring_direction * distance
    self.stiffness[env_ids] = self._uniform(
      (n, _NUM_POINTS, 1), cfg.spring_stiffness_range
    )

    # Sample RC yaw-rate regimes: turn-in-place (20%), steer-while-pull (15%), pure force (65%).
    self.rc_yaw_rate[env_ids] = 0.0
    if cfg.heading_mode == "follow_pull":
      u_rc = torch.rand(n, device=self.device)
      turn_in_place = u_rc < cfg.rc_turn_in_place_probability
      steer_pull = (u_rc >= cfg.rc_turn_in_place_probability) & (
        u_rc < cfg.rc_turn_in_place_probability + cfg.rc_steer_while_pull_probability
      )
      has_rc = turn_in_place | steer_pull
      if has_rc.any():
        signs = torch.where(
          torch.rand(n, device=self.device) < 0.5,
          -torch.ones(n, device=self.device),
          torch.ones(n, device=self.device),
        )
        mags = self._uniform((n,), cfg.rc_yaw_rate_range)
        self.rc_yaw_rate[env_ids] = torch.where(
          has_rc, signs * mags, torch.zeros_like(mags)
        )
      if turn_in_place.any():
        # 70% pure 0 N turn-in-place, 30% light below-safe arm contact while turning.
        clear_load = turn_in_place & (torch.rand(n, device=self.device) < 0.70)
        keep_light = turn_in_place & ~clear_load
        if clear_load.any():
          clear_ids = env_ids[clear_load]
          self.mask[clear_ids] = False
          self.constant_load[clear_ids] = 0.0
          self.spring[clear_ids] = False
        if keep_light.any():
          light_ids = env_ids[keep_light]
          self.spring[light_ids] = False
          light_newtons = self.safe[light_ids] * self._uniform(
            (len(light_ids), 1), (0.2, 0.7)
          )
          light_mask = self.mask[light_ids]
          light_dir = torch.nn.functional.normalize(
            self.constant_load[light_ids].sum(dim=1), dim=-1
          )
          self.constant_load[light_ids] = (
            light_dir * light_newtons / light_mask.sum(1, keepdim=True).clamp_min(1)
          )[:, None, :] * light_mask[:, :, None]

  def _update_metrics(self) -> None:
    pass

  def _point_positions_b(
    self,
    point_positions_w: torch.Tensor,
    ids: torch.Tensor | slice,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = self.robot.data
    root_quat = data.root_link_quat_w[ids, None, :].expand(-1, _NUM_POINTS, -1)
    lever = point_positions_w - data.root_link_pos_w[ids, None, :]
    return quat_apply_inverse(root_quat, lever), root_quat, lever

  def point_state(self) -> tuple[torch.Tensor, torch.Tensor]:
    data = self.robot.data
    pts_w = self._point_positions_w(slice(None))
    points, root_quat, lever = self._point_positions_b(pts_w, slice(None))
    body_pos = data.body_link_pos_w[:, self._load_bodies]
    body_vel = data.body_link_lin_vel_w[:, self._load_bodies]
    body_ang = data.body_link_ang_vel_w[:, self._load_bodies]
    pt_vel_w = body_vel + torch.cross(body_ang, pts_w - body_pos, dim=-1)
    rel_vel = pt_vel_w - data.root_link_lin_vel_w[:, None, :]
    rel_vel = rel_vel - torch.cross(
      data.root_link_ang_vel_w[:, None, :].expand_as(lever), lever, dim=-1
    )
    return points, quat_apply_inverse(root_quat, rel_vel)

  def _force_w(self, points_b: torch.Tensor, ids: torch.Tensor | slice) -> torch.Tensor:
    quat = self.robot.data.root_link_quat_w[ids, None, :].expand(-1, _NUM_POINTS, -1)
    spring_b = (
      (self.anchor[ids] - points_b) * self.stiffness[ids] * self.mask[ids, :, None]
    )
    actual = torch.where(
      self.spring[ids, None, None], quat_apply(quat, spring_b), self.constant_load[ids]
    )
    actual = actual * self.ramp_factor[ids, None, None]
    if self.cfg.test_force_xy is None:
      length = actual.norm(dim=-1).sum(dim=-1, keepdim=True).clamp_min(1e-6)
      actual = actual * (self.cfg.max_load / length).clamp(max=1.0)[:, :, None]
    return actual

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    cfg = self.cfg
    data = self.robot.data
    heading = data.heading_w[ids]
    was_initialized = self.initialized[ids]
    dt = was_initialized[:, None] * self._env.step_dt
    self.initial_heading[ids] = torch.where(
      was_initialized, self.initial_heading[ids], heading
    )
    self.hold_heading[ids] = torch.where(
      was_initialized, self.hold_heading[ids], heading
    )
    self.initialized[ids] = True

    if cfg.test_force_xy is None:
      elapsed = self.duration[ids] - self.time_left[ids]
      envelope = torch.minimum(
        elapsed / self.ramp[ids, 0], self.time_left[ids] / self.ramp[ids, 1]
      )
    else:
      self.test_time[ids] += dt[:, 0]
      elapsed = self.test_time[ids] - cfg.test_delay_s
      envelope = torch.minimum(elapsed, cfg.test_hold_s + 2.0 - elapsed)
    self.ramp_factor[ids] = envelope.clamp(0.0, 1.0)
    if self._gui_enabled is not None and self._gui_enabled.value:
      self._apply_gui_override()

    points, quat, _ = self._point_positions_b(self._point_positions_w(ids), ids)
    force = self._force_w(points, ids)
    self.load[ids] = force
    follow = excess_force(force.sum(dim=1)[:, :2], self.safe[ids])
    self.follow_force[ids] = follow
    body_vel = self.body_velocity[ids]
    accel = limit_norm((follow - cfg.body_damping * body_vel) / self.mass, 2.0)
    body_vel = limit_norm(body_vel + dt * accel, cfg.body_vel_limit)
    self.body_velocity[ids] = body_vel
    body_vel_b = quat_apply_inverse(
      yaw_quat(data.root_link_quat_w[ids]),
      torch.cat((body_vel, torch.zeros_like(body_vel[:, :1])), -1),
    )

    # Four-state human-like heading arbitration with RC yaw override.
    speed = body_vel.norm(dim=-1)
    translating = speed >= 0.05
    rc_w = self.rc_yaw_rate[ids] * self.ramp_factor[ids]
    rc_active = rc_w.abs() > 0.05
    pull_yaw = torch.atan2(body_vel[:, 1], body_vel[:, 0])
    delta_raw = pull_yaw - heading
    delta_theta = torch.where(
      translating,
      torch.atan2(delta_raw.sin(), delta_raw.cos()),
      torch.zeros_like(heading),
    )
    if cfg.heading_mode == "follow_pull":
      enter_rad = math.radians(cfg.backward_enter_deg)
      exit_rad = math.radians(cfg.backward_exit_deg)
      prev_back = self.backward_mode[ids]
      prev_holding = (~self.rc_active[ids]) & (~self.turn_align_mode[ids])
      back_mode = (
        translating
        & (~rc_active)
        & ((delta_theta.abs() > enter_rad) | (prev_back & (delta_theta.abs() > exit_rad)))
      )
      turn_align = translating & (~rc_active) & (~back_mode)
      auto_wz = follow_pull_yaw_rate(
        delta_theta,
        gain=cfg.heading_turn_gain,
        deadband_rad=math.radians(cfg.heading_turn_deadband_deg),
        max_rate=cfg.max_turn_yaw_rate,
      )
      target_wz = torch.where(
        rc_active, rc_w, torch.where(turn_align, auto_wz, torch.zeros_like(rc_w))
      )
      # Latch current heading when entering rest or backward mode; track live heading while turning.
      refresh_hold = (~was_initialized) | (~prev_holding) | rc_active | turn_align
      hold_heading = torch.where(refresh_hold, heading, self.hold_heading[ids])
      self.hold_heading[ids] = hold_heading
      h_err = hold_heading - heading
      self.heading_error[ids] = torch.atan2(h_err.sin(), h_err.cos())
      self.backward_mode[ids] = back_mode
      self.turn_align_mode[ids] = turn_align
    else:
      target_wz = torch.where(rc_active, rc_w, torch.zeros_like(rc_w))
      h_err = self.initial_heading[ids] - heading
      self.heading_error[ids] = torch.atan2(h_err.sin(), h_err.cos())
      self.backward_mode[ids] = False
      self.turn_align_mode[ids] = False

    self.rc_yaw_rate_active[ids] = rc_w
    self.rc_active[ids] = rc_active
    self.target_yaw_rate[ids] = target_wz
    self.pull_angle_error[ids] = delta_theta
    self._command[ids, :2] = body_vel_b[:, :2]
    self._command[ids, 2] = target_wz
    self._update_gait_phase(self._env.step_dt)

    # Integrate virtual arms in the root frame.
    safe = self.safe[ids, :, None]
    kp = safe / 0.04
    kd = 2.0 * torch.sqrt(0.1 * kp)
    vel = self.hand_velocity[ids]
    offset = self.offset[ids]
    for _ in range(self._env.cfg.decimation):
      drive = limit_norm(-kp * offset - kd * vel, safe)
      expected = self._force_w(self.nominal + offset, ids)
      interact = quat_apply_inverse(quat, expected)
      acc = limit_norm((drive + interact - 2.0 * vel) / 0.1, 1000.0)
      sub_dt = dt[:, :, None] / self._env.cfg.decimation
      vel = limit_norm(vel + sub_dt * acc, 4.0)
      candidate = offset + sub_dt * vel
      norm = candidate.norm(dim=-1, keepdim=True)
      radial = candidate / norm.clamp_min(1e-6)
      vel = (
        vel
        - (norm > self.travel)
        * (vel * radial).sum(dim=-1, keepdim=True).clamp_min(0.0)
        * radial
      )
      offset = limit_norm(candidate, self.travel)
    self.offset[ids] = offset
    self.hand_velocity[ids] = vel
    self.expected_load[ids] = self._force_w(self.nominal + offset, ids)

  def _physical_force_scale(self) -> float:
    steps = self.cfg.physical_force_curriculum_steps
    if steps <= 0 or self.cfg.test_force_xy is not None:
      return 1.0
    progress = min(self._env.common_step_counter / steps, 1.0)
    return 0.20 + 0.80 * progress

  def apply_load(self) -> None:
    data = self.robot.data
    positions = self._point_positions_w(slice(None))
    points, _, _ = self._point_positions_b(positions, slice(None))
    force = self._force_w(points, slice(None))
    self.applied_load[:] = force
    phys_force = force * self._physical_force_scale()
    moment_arm = positions - data.body_com_pos_w[:, self._load_bodies]
    self.robot.write_external_wrench_to_sim(
      phys_force, torch.cross(moment_arm, phys_force, dim=-1), body_ids=self._load_bodies
    )

  def set_interactive_force(
    self,
    env_idx: int,
    force_n: float,
    yaw_deg: float,
    pitch_deg: float,
    safe_n: float,
    body_mode: str,
    load_mode: str = "stable",
    spring_stiffness: float = 80.0,
    spring_offset: float = 0.15,
    rc_yaw_rate: float = 0.0,
  ) -> None:
    """Override one environment's load with a live interactive 3D wrench/spring and RC yaw."""
    if body_mode not in _BODY_MASKS:
      raise ValueError(f"Unknown interactive body mode: {body_mode!r}")
    yaw_rad = math.radians(yaw_deg)
    pitch_rad = math.radians(pitch_deg)
    cp = math.cos(pitch_rad)
    dx = cp * math.cos(yaw_rad)
    dy = cp * math.sin(yaw_rad)
    dz = math.sin(pitch_rad)
    mask = torch.tensor(_BODY_MASKS[body_mode], dtype=torch.bool, device=self.device)
    self.safe[env_idx] = safe_n
    self.time_left[env_idx] = 1e6
    self.rc_yaw_rate[env_idx] = float(rc_yaw_rate)
    rc_on = abs(rc_yaw_rate) > 0.01
    if load_mode == "spring":
      active = spring_stiffness > 0.0 and spring_offset > 0.0
      self.spring[env_idx] = True
      self.mask[env_idx] = mask if active else False
      direction = self.anchor.new_tensor([dx, dy, dz])
      self.anchor[env_idx] = self.nominal + direction[None, :] * spring_offset
      self.stiffness[env_idx] = spring_stiffness
      self.ramp_factor[env_idx] = 1.0 if (active or rc_on) else 0.0
    else:
      self.spring[env_idx] = False
      self.mask[env_idx] = mask if force_n > 0.0 else False
      self.constant_load[env_idx] = 0.0
      if force_n > 0.0:
        self.constant_load[env_idx, mask, 0] = force_n * dx
        self.constant_load[env_idx, mask, 1] = force_n * dy
        self.constant_load[env_idx, mask, 2] = force_n * dz
      self.ramp_factor[env_idx] = 1.0 if (force_n > 0.0 or rc_on) else 0.0

  def _apply_gui_override(self) -> None:
    assert (
      self._gui_mode is not None
      and self._gui_force is not None
      and self._gui_stiffness is not None
      and self._gui_offset is not None
      and self._gui_yaw is not None
      and self._gui_pitch is not None
      and self._gui_safe is not None
      and self._gui_body is not None
      and self._gui_rc_yaw is not None
      and self._gui_get_env_idx is not None
    )
    self.set_interactive_force(
      env_idx=self._gui_get_env_idx(),
      force_n=float(self._gui_force.value),
      yaw_deg=float(self._gui_yaw.value),
      pitch_deg=float(self._gui_pitch.value),
      safe_n=float(self._gui_safe.value),
      body_mode=str(self._gui_body.value),
      load_mode=str(self._gui_mode.value),
      spring_stiffness=float(self._gui_stiffness.value),
      spring_offset=float(self._gui_offset.value),
      rc_yaw_rate=float(self._gui_rc_yaw.value),
    )

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Create interactive 3D force/spring/safe sliders, presets, and telemetry in Viser."""
    del name, request_action
    cfg = self.cfg
    init_enabled = cfg.test_force_xy is not None
    if cfg.test_force_xy is not None:
      init_force = min(30.0, math.hypot(*cfg.test_force_xy))
      init_yaw = math.degrees(math.atan2(cfg.test_force_xy[1], cfg.test_force_xy[0]))
    else:
      init_force = 0.0
      init_yaw = 0.0
    body_options = tuple(_BODY_MASKS.keys())
    point_to_option = ("left_wrist", "right_wrist", "left_upper_arm", "right_upper_arm")
    init_body = point_to_option[cfg.test_point]

    with server.gui.add_folder("PT2 SETTLE Interactive Force"):
      status_html = server.gui.add_html(
        '<div style="font-size:0.85em;line-height:1.4;font-family:monospace;'
        'padding:4px 8px;background:rgba(0,0,0,0.05);border-radius:4px;">'
        "<b>Target Vel:</b> 0.000 m/s<br/>"
        "<b>Actual Vel:</b> 0.000 m/s<br/>"
        "<b>Net Force:</b> 0.0 N (safe=10.0 N)<br/>"
        "<b>Yaw Err:</b> +0.0&deg;"
        "</div>"
      )
      enabled = server.gui.add_checkbox("Enable", initial_value=init_enabled)
      mode_dropdown = server.gui.add_dropdown(
        "Load Mode",
        options=("stable", "spring"),
        initial_value="stable",
      )
      force_slider = server.gui.add_slider(
        "Force (N / point)",
        min=0.0,
        max=30.0,
        step=0.5,
        initial_value=round(init_force * 2.0) / 2.0,
      )
      stiffness_slider = server.gui.add_slider(
        "Spring Stiffness (N/m)",
        min=0.0,
        max=180.0,
        step=5.0,
        initial_value=80.0,
      )
      offset_slider = server.gui.add_slider(
        "Spring Offset (m)",
        min=0.0,
        max=0.25,
        step=0.01,
        initial_value=0.15,
      )
      yaw_slider = server.gui.add_slider(
        "Direction Yaw (deg)",
        min=-180.0,
        max=180.0,
        step=5.0,
        initial_value=round(init_yaw / 5.0) * 5.0,
      )
      pitch_slider = server.gui.add_slider(
        "Direction Pitch Up/Down (deg)",
        min=-90.0,
        max=90.0,
        step=5.0,
        initial_value=0.0,
      )
      safe_slider = server.gui.add_slider(
        "Safe Threshold (N)",
        min=2.5,
        max=8.0,
        step=0.5,
        initial_value=float(min(8.0, max(2.5, cfg.test_safe))),
      )
      body_dropdown = server.gui.add_dropdown(
        "Force Body",
        options=body_options,
        initial_value=init_body,
      )
      rc_yaw_slider = server.gui.add_slider(
        "RC Yaw Rate (rad/s)",
        min=-0.8,
        max=0.8,
        step=0.05,
        initial_value=0.0,
      )
      rc_buttons = server.gui.add_button_group(
        "Quick RC Turn",
        options=("Turn L (+0.6)", "Stop Turn", "Turn R (-0.6)"),
      )
      rc_presets = {"Turn L (+0.6)": 0.6, "Stop Turn": 0.0, "Turn R (-0.6)": -0.6}

      @rc_buttons.on_click
      def _(event) -> None:
        enabled.value = True
        rc_yaw_slider.value = rc_presets[event.target.value]
        if on_change is not None:
          on_change()

      presets: dict[str, tuple[str, float, float, float]] = {
        "0 N": ("stable", 0.0, 0.0, 0.0),
        "+X 5N": ("stable", 5.0, 0.0, 0.0),
        "+X 14N": ("stable", 14.0, 0.0, 0.0),
        "-X 14N": ("stable", 14.0, 180.0, 0.0),
        "+Y 14N": ("stable", 14.0, 90.0, 0.0),
        "-Y 14N": ("stable", 14.0, -90.0, 0.0),
        "+Z 8N": ("stable", 8.0, 0.0, 90.0),
        "-Z 8N": ("stable", 8.0, 0.0, -90.0),
      }
      quick_buttons = server.gui.add_button_group(
        "Quick Force",
        options=tuple(presets.keys()),
      )

      @quick_buttons.on_click
      def _(event) -> None:
        mode, mag, yaw, pitch = presets[event.target.value]
        enabled.value = True
        mode_dropdown.value = mode
        force_slider.value = mag
        yaw_slider.value = yaw
        pitch_slider.value = pitch
        if on_change is not None:
          on_change()

      for handle in (
        enabled,
        mode_dropdown,
        force_slider,
        stiffness_slider,
        offset_slider,
        yaw_slider,
        pitch_slider,
        safe_slider,
        body_dropdown,
        rc_yaw_slider,
      ):

        @handle.on_update
        def _(_, _h=handle) -> None:
          if _h is force_slider and float(force_slider.value) > 0.0:
            enabled.value = True
          if _h is rc_yaw_slider and abs(float(rc_yaw_slider.value)) > 0.01:
            enabled.value = True
          if on_change is not None:
            on_change()

    self._gui_enabled = enabled
    self._gui_mode = mode_dropdown
    self._gui_force = force_slider
    self._gui_stiffness = stiffness_slider
    self._gui_offset = offset_slider
    self._gui_yaw = yaw_slider
    self._gui_pitch = pitch_slider
    self._gui_safe = safe_slider
    self._gui_body = body_dropdown
    self._gui_rc_yaw = rc_yaw_slider
    self._gui_status = status_html
    self._gui_get_env_idx = get_env_idx

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    """Draw applied arm forces and target/actual planar velocity in Viser."""
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    data = self.robot.data
    point_pos = self._point_positions_w(slice(None)).cpu().numpy()
    applied = self.applied_load.cpu().numpy()
    root_pos = data.root_link_pos_w.cpu().numpy()
    target_vel = self.body_velocity.cpu().numpy()
    actual_vel = data.root_link_lin_vel_w[:, :2].cpu().numpy()
    if self._gui_status is not None and self._gui_get_env_idx is not None:
      idx0 = self._gui_get_env_idx()
      t_spd = float(np.linalg.norm(target_vel[idx0]))
      a_spd = float(np.linalg.norm(actual_vel[idx0]))
      v_err = float(np.linalg.norm(actual_vel[idx0] - target_vel[idx0]))
      net_f = float(np.linalg.norm(applied[idx0].sum(axis=0)))
      safe_v = float(self.safe[idx0, 0].item())
      h_deg = math.degrees(float(self.heading_error[idx0].item()))
      tgt_wz = float(self.target_yaw_rate[idx0].item())
      act_wz = float(data.root_link_ang_vel_w[idx0, 2].item())
      self._gui_status.content = (
        '<div style="font-size:0.85em;line-height:1.4;font-family:monospace;'
        'padding:4px 8px;background:rgba(0,0,0,0.05);border-radius:4px;">'
        f"<b>Target Vel:</b> {t_spd:.3f} m/s "
        f"({target_vel[idx0, 0]:+.2f}, {target_vel[idx0, 1]:+.2f})<br/>"
        f"<b>Actual Vel:</b> {a_spd:.3f} m/s "
        f"({actual_vel[idx0, 0]:+.2f}, {actual_vel[idx0, 1]:+.2f})<br/>"
        f"<b>Net Force:</b> {net_f:.1f} N (safe={safe_v:.1f} N)<br/>"
        f"<b>Vel Err:</b> {v_err:.3f} m/s | <b>Yaw Err:</b> {h_deg:+.1f}&deg;<br/>"
        f"<b>Wz (tgt/act):</b> {tgt_wz:+.2f} / {act_wz:+.2f} rad/s"
        "</div>"
      )
    for idx in env_indices:
      for pt in range(_NUM_POINTS):
        f = applied[idx, pt]
        if float(np.linalg.norm(f)) > 0.2:
          start = point_pos[idx, pt]
          visualizer.add_arrow(
            start, start + f * 0.025, color=(0.1, 0.4, 1.0, 0.9), width=0.012
          )
      anchor = root_pos[idx] + np.array([0.0, 0.0, 0.50], dtype=np.float32)
      tv = np.array([target_vel[idx, 0], target_vel[idx, 1], 0.0], dtype=np.float32)
      av = np.array([actual_vel[idx, 0], actual_vel[idx, 1], 0.0], dtype=np.float32)
      if float(np.linalg.norm(tv)) > 0.01:
        visualizer.add_arrow(
          anchor, anchor + tv, color=(1.0, 0.2, 0.1, 0.9), width=0.012
        )
      if float(np.linalg.norm(av)) > 0.01:
        visualizer.add_arrow(
          anchor, anchor + av, color=(0.0, 0.75, 1.0, 0.8), width=0.010
        )
