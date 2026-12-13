"""MDP terms for the MOBO stand-up-from-a-bench task.

The task is the mirror of ``mdp.sitting``: every episode starts with the robot
seated on a randomized-height bench, and the policy has to leave the seat and
finish in a stable standing pose.  The module is standalone so the sit-down task
can keep evolving independently.

Reset geometry
--------------
At reset the robot is written in the reference clip's first frame (the seated
pose) at the environment origin, lifted ``drop_height`` above the bench, with
zero root and joint velocity.  The bench is a fixed-base mocap entity whose top
is the clip's lowest pelvis point plus a uniform +-3 cm randomization, so the
robot free-falls the last 10 cm onto the seat and has to absorb the impact
before standing up.

Rewards
-------
``stand_height_reward`` is the base-height reward: a Gaussian kernel around the
clip's standing root height.  ``stand_progress_reward`` is its linear companion,
which keeps a usable gradient in the seated pose where the Gaussian is almost
flat.  Foot terms are gated by the rise fraction so that simply staying seated
earns (almost) nothing; ``seated_penalty`` then pushes the policy off the bench.
All task terms are muted for ``grace_s`` seconds after reset so the landing
transient is not scored.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


# The clip carries the same 21 joint columns as the sit-down capture: the
# eighth MOBO joint (right_shoulder_yaw_joint) is absent from the file.
_MOTION_JOINT_NAMES = (
  "waist_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_pitch_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_elbow_pitch_joint",
  "head_pitch_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_pitch_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_pitch_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
)

_MOTION_CACHE: dict[tuple[str, str], dict[str, torch.Tensor | tuple[str, ...]]] = {}


def _load_seated_frame(
  motion_file: str, device: str | torch.device
) -> dict[str, torch.Tensor | tuple[str, ...]]:
  """Load and cache the clip's first (seated) frame."""
  key = (str(Path(motion_file).resolve()), str(device))
  cached = _MOTION_CACHE.get(key)
  if cached is not None:
    return cached
  data = np.load(motion_file)
  if data["joint_pos"].shape[0] == 0:
    raise ValueError(f"Stand-up motion file has no frames: {motion_file}")
  joint_names = (
    tuple(str(name) for name in data["joint_names"].tolist())
    if "joint_names" in data.files
    else _MOTION_JOINT_NAMES
  )
  if len(joint_names) != data["joint_pos"].shape[1]:
    raise ValueError(
      f"Motion joint_names has {len(joint_names)} entries, but joint_pos has "
      f"{data['joint_pos'].shape[1]} columns: {motion_file}"
    )
  frame = {
    "root_pos": torch.as_tensor(
      data["body_pos_w"][0, 0], dtype=torch.float32, device=device
    ),
    "root_quat": torch.as_tensor(
      data["body_quat_w"][0, 0], dtype=torch.float32, device=device
    ),
    "joint_pos": torch.as_tensor(
      data["joint_pos"][0], dtype=torch.float32, device=device
    ),
    "joint_vel": torch.as_tensor(
      data["joint_vel"][0], dtype=torch.float32, device=device
    ),
    "joint_names": joint_names,
  }
  _MOTION_CACHE[key] = frame
  return frame


def _resolve_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None
) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  return env_ids.to(device=env.device, dtype=torch.long)


def bench_seat_height(
  env: ManagerBasedRlEnv,
  bench_asset_name: str = "bench",
) -> torch.Tensor:
  """Return each environment's current seat top height ``(num_envs,)``.

  The bench height is sampled once per reset by the ``dr.geom_size`` event, which
  writes the per-environment geom half-height, so reading the model keeps this
  helper valid before the first reset as well.
  """
  bench: Entity = env.scene[bench_asset_name]
  geom_ids = bench.indexing.geom_ids
  half_height = env.sim.model.geom_size[:, geom_ids, 2].mean(dim=1)
  return half_height * 2.0


def reset_stand_from_bench(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  motion_file: str,
  drop_height: float = 0.10,
  root_offset: float = 0.033,
  bench_offset_xy: tuple[float, float] = (0.0, 0.0),
  landing_hold_steps: int = 0,
  robot_asset_name: str = "robot",
  bench_asset_name: str = "bench",
) -> None:
  """Reset the robot seated on the bench, ``drop_height`` above the seat.

  ``root_offset`` is the measured height of the settled seated root above the
  seat top; adding ``drop_height`` to it places the reference seated pose
  exactly ``drop_height`` above the seat.  Root and joint velocities are zeroed
  so the episode starts with a free fall onto the bench.

  When ``landing_hold_steps > 0`` and the ``joint_pos`` action term supports it,
  the seated joint target is held for that many policy steps so the fall is not
  cancelled by the position controller tracking the standing default pose.
  """
  ids = _resolve_env_ids(env, env_ids)
  if len(ids) == 0:
    return
  if drop_height < 0.0:
    raise ValueError("drop_height must be non-negative")

  robot: Entity = env.scene[robot_asset_name]
  bench: Entity = env.scene[bench_asset_name]
  frame = _load_seated_frame(motion_file, env.device)

  root_quat_frame = frame["root_quat"]
  joint_pos_frame = frame["joint_pos"]
  joint_names = frame["joint_names"]
  assert isinstance(root_quat_frame, torch.Tensor)
  assert isinstance(joint_pos_frame, torch.Tensor)
  assert isinstance(joint_names, tuple)

  seat_height = bench_seat_height(env, bench_asset_name)[ids]

  # Keep the clip's heading and put every instance at its terrain origin in
  # x/y, as the AMP motion reset does.  The height is the settled seated height
  # above this environment's bench plus the requested drop.
  root_pos = env.scene.env_origins[ids].clone()
  root_pos[:, 2] = seat_height + root_offset + drop_height
  root_quat = torch.nn.functional.normalize(root_quat_frame, dim=-1).expand(
    len(ids), -1
  )
  robot.write_root_link_pose_to_sim(
    torch.cat((root_pos, root_quat), dim=-1), env_ids=ids
  )
  robot.write_root_link_velocity_to_sim(
    torch.zeros((len(ids), 6), device=env.device), env_ids=ids
  )

  # Map named columns into MOBO's 22-joint asset; the omitted shoulder-yaw joint
  # stays at its default value.
  joint_pos = robot.data.default_joint_pos[ids].clone()
  name_to_index = {name: i for i, name in enumerate(joint_names)}
  for asset_index, name in enumerate(robot.joint_names):
    source_index = name_to_index.get(name)
    if source_index is None:
      continue
    joint_pos[:, asset_index] = joint_pos_frame[source_index]
  limits = robot.data.soft_joint_pos_limits[ids]
  joint_pos.clamp_(limits[..., 0], limits[..., 1])
  robot.write_joint_state_to_sim(
    joint_pos, torch.zeros_like(joint_pos), env_ids=ids
  )

  # Put the bench under the seated pelvis.  The mocap body moves the box, so the
  # per-environment random height does not need a recompiled model.
  local_offset = torch.zeros((len(ids), 3), device=env.device)
  local_offset[:, 0] = bench_offset_xy[0]
  local_offset[:, 1] = bench_offset_xy[1]
  bench_pos = root_pos + quat_apply(yaw_quat(root_quat), local_offset)
  bench_pos[:, 2] = seat_height * 0.5
  bench_quat = yaw_quat(root_quat)
  bench.write_mocap_pose_to_sim(
    torch.cat((bench_pos, bench_quat), dim=-1), env_ids=ids
  )
  # Kept for logging and for tools that inspect the sampled seat afterwards.
  env._bench_seat_height = bench_seat_height(env, bench_asset_name)

  # Hold the seated pose for the first control steps so the robot really lands
  # on the bench instead of the position controller tracking the standing pose
  # while it is still in the air.
  if landing_hold_steps > 0:
    _hold_action_term(env, ids, robot, joint_pos, landing_hold_steps)


def _hold_action_term(
  env: ManagerBasedRlEnv,
  ids: torch.Tensor,
  robot: Entity,
  joint_pos: torch.Tensor,
  steps: int,
) -> None:
  """Pin the ``joint_pos`` action target to ``joint_pos`` for ``steps`` steps."""
  action_manager = getattr(env, "action_manager", None)
  if action_manager is None:
    return
  term = action_manager.get_term("joint_pos")
  hold = getattr(term, "hold", None)
  if hold is None:
    return
  target_ids = term.target_ids
  target = joint_pos[:, target_ids].clone()
  hold(ids, target, steps)


def seat_position_b(
  env: ManagerBasedRlEnv,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Return the bench center in the robot's yaw-aligned root frame."""
  robot: Entity = env.scene[robot_asset_name]
  bench: Entity = env.scene[bench_asset_name]
  delta_w = bench.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), delta_w)


def seat_position_observation(
  env: ManagerBasedRlEnv,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Seat-top position relative to the robot root (critic only)."""
  position = seat_position_b(env, bench_asset_name, robot_asset_name).clone()
  position[:, 2] += bench_seat_height(env, bench_asset_name) * 0.5
  return position


def seat_contact_observation(
  env: ManagerBasedRlEnv,
  sensor_name: str = "bench_contact",
) -> torch.Tensor:
  return _contact_mask(env, sensor_name).to(torch.float32).unsqueeze(-1)


def _contact_mask(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=-1)


def after_landing(env: ManagerBasedRlEnv, grace_s: float) -> torch.Tensor:
  """Return 1.0 once the landing transient is over, else 0.0."""
  if grace_s <= 0.0:
    return torch.ones(env.num_envs, device=env.device)
  elapsed = env.episode_length_buf.to(torch.float32) * env.step_dt
  return (elapsed >= grace_s).to(torch.float32)


def rise_fraction(
  env: ManagerBasedRlEnv,
  seated_root_offset: float = 0.033,
  standing_root_z: float = 0.3788,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """How far the pelvis has risen from the seat towards the standing height.

  ``0`` is the settled seated pose, ``1`` is the reference standing height.
  ``seated_root_offset`` is measured: the seated root settles ``0.033 m`` above
  the seat top when the feet are planted.
  """
  robot: Entity = env.scene[robot_asset_name]
  seated_root_z = bench_seat_height(env, bench_asset_name) + seated_root_offset
  span = (standing_root_z - seated_root_z).clamp(min=1.0e-6)
  rise = (robot.data.root_link_pos_w[:, 2] - seated_root_z) / span
  return rise.clamp(0.0, 1.0)


def stand_com_over_ankle_reward(
  env: ManagerBasedRlEnv,
  feet_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot",
    body_names=("left_ankle_roll_Link", "right_ankle_roll_Link"),
    preserve_order=True,
  ),
  sensor_names: tuple[str, ...] = ("left_foot_ground", "right_foot_ground"),
  min_offset: float = -0.16,
  grace_s: float = 0.6,
) -> torch.Tensor:
  """Reward shifting the centre of mass forward over the ankles.

  This is the physical bottleneck of a sit-to-stand on MOBO: the ankle
  actuators are limited to 15 Nm, while holding the seated pose needs
  ``m g d = 18.5 kg * 9.81 * 0.146 m = 26.6 Nm`` of ankle torque because the
  CoM sits ~0.15 m behind the ankles.  Any leg extension before the weight has
  moved forward therefore rotates the body backwards about the feet (the ankle
  saturates and the robot falls).  The reference clip spends its first second
  moving the CoM from -0.146 m to ~-0.08 m before the rise.

  ``d`` is the signed CoM-to-ankle offset along the robot's heading; the reward
  ramps linearly from 0 at ``min_offset`` to 1 with the CoM over the ankles, so
  it also provides a gradient while the robot is still seated.

  The term is gated by the planted feet: lying on the floor also puts the CoM
  over the ankles (the feet are then beside the pelvis), which must not be
  rewarded.
  """
  robot: Entity = env.scene[feet_cfg.name]
  assert feet_cfg.body_ids is not None
  ankle_xy = robot.data.body_link_pos_w[:, feet_cfg.body_ids, :2].mean(dim=1)
  com_xy = _robot_com(env, robot)[:, :2]
  forward_local = torch.tensor(
    [1.0, 0.0, 0.0], device=env.device, dtype=torch.float32
  ).expand(env.num_envs, 3)
  forward = quat_apply(robot.data.root_link_quat_w, forward_local)[:, :2]
  offset = torch.sum((com_xy - ankle_xy) * forward, dim=1)
  span = max(-min_offset, 1.0e-6)
  progress = 1.0 - torch.abs(torch.clamp(offset, min=min_offset)) / span
  planted = torch.stack(
    [_contact_mask(env, name).to(torch.float32) for name in sensor_names], dim=1
  ).mean(dim=1)
  return progress.clamp(0.0, 1.0) * planted * after_landing(env, grace_s)


def _robot_com(env: ManagerBasedRlEnv, robot: Entity) -> torch.Tensor:
  """World centre of mass of the robot subtree ``(num_envs, 3)``."""
  subtree_com = getattr(env.sim.data, "subtree_com", None)
  if subtree_com is None:
    raise RuntimeError("subtree_com is not available on the simulation data")
  body_id = int(robot.indexing.root_body_id)
  return subtree_com[:, body_id, :]


def stand_height_reward(
  env: ManagerBasedRlEnv,
  standing_root_z: float = 0.3788,
  std: float = 0.09,
  grace_s: float = 0.6,
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Base-height reward around the reference standing root height."""
  robot: Entity = env.scene[robot_asset_name]
  error = robot.data.root_link_pos_w[:, 2] - standing_root_z
  return torch.exp(-torch.square(error) / (std * std)) * after_landing(env, grace_s)


def stand_progress_reward(
  env: ManagerBasedRlEnv,
  seated_root_offset: float = 0.033,
  standing_root_z: float = 0.3788,
  grace_s: float = 0.6,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Linear rise progress, kept for the seated pose where the kernel is flat."""
  rise = rise_fraction(
    env,
    seated_root_offset=seated_root_offset,
    standing_root_z=standing_root_z,
    bench_asset_name=bench_asset_name,
    robot_asset_name=robot_asset_name,
  )
  return rise * after_landing(env, grace_s)


def stand_feet_contact_reward(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...] = ("left_foot_ground", "right_foot_ground"),
  seated_root_offset: float = 0.033,
  standing_root_z: float = 0.3788,
  grace_s: float = 0.6,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Reward soles that stay on the ground once the robot starts to rise.

  Each planted foot contributes half of the term, so both planted scores 1.0.
  """
  contact = torch.stack(
    [_contact_mask(env, name).to(torch.float32) for name in sensor_names], dim=1
  )
  both = contact.mean(dim=1)
  rise = rise_fraction(
    env,
    seated_root_offset,
    standing_root_z,
    bench_asset_name,
    robot_asset_name,
  )
  return both * rise * after_landing(env, grace_s)


def _sole_flatness(quat: torch.Tensor, exponent: float = 8.0) -> torch.Tensor:
  """1.0 for a sole parallel to the ground, decaying with tilt.

  ``quat`` is the world orientation (w, x, y, z) of the ankle-roll link, whose
  +z axis is the sole normal when the foot is flat.
  """
  normal = torch.tensor(
    [0.0, 0.0, 1.0], device=quat.device, dtype=quat.dtype
  ).expand(*quat.shape[:-1], 3)
  up = quat_apply(quat, normal)
  return torch.exp(-exponent * torch.square(1.0 - up[..., 2]))


def stand_feet_flat_reward(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...] = ("left_foot_ground", "right_foot_ground"),
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot",
    body_names=("left_ankle_roll_Link", "right_ankle_roll_Link"),
    preserve_order=True,
  ),
  seated_root_offset: float = 0.033,
  standing_root_z: float = 0.3788,
  grace_s: float = 0.6,
  bench_asset_name: str = "bench",
  exponent: float = 8.0,
) -> torch.Tensor:
  """Reward planted soles that stay parallel to the ground while rising."""
  robot: Entity = env.scene[asset_cfg.name]
  assert asset_cfg.body_ids is not None
  quat = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
  flat = _sole_flatness(quat, exponent)
  contact = torch.stack(
    [_contact_mask(env, name).to(torch.float32) for name in sensor_names], dim=1
  )
  rise = rise_fraction(
    env,
    seated_root_offset,
    standing_root_z,
    bench_asset_name,
    asset_cfg.name,
  )
  return (flat * contact).mean(dim=1) * rise * after_landing(env, grace_s)


def stand_airborne_penalty(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...] = ("left_foot_ground", "right_foot_ground"),
  seated_root_offset: float = 0.033,
  standing_root_z: float = 0.3788,
  grace_s: float = 0.6,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Penalize lifted feet while standing up; two airborne feet cost 1.0."""
  airborne = torch.stack(
    [1.0 - _contact_mask(env, name).to(torch.float32) for name in sensor_names],
    dim=1,
  ).mean(dim=1)
  rise = rise_fraction(
    env,
    seated_root_offset,
    standing_root_z,
    bench_asset_name,
    robot_asset_name,
  )
  return airborne * rise * after_landing(env, grace_s)


def seated_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "bench_contact",
  grace_s: float = 0.6,
) -> torch.Tensor:
  """Penalize staying on the bench after the landing grace period."""
  return _contact_mask(env, sensor_name).to(torch.float32) * after_landing(
    env, grace_s
  )


def stand_hold_reward(
  env: ManagerBasedRlEnv,
  standing_root_z: float = 0.3788,
  height_std: float = 0.05,
  velocity_std: float = 0.25,
  angular_velocity_std: float = 0.8,
  grace_s: float = 0.6,
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Reward standing quietly at the target height."""
  robot: Entity = env.scene[robot_asset_name]
  height_match = torch.exp(
    -torch.square((robot.data.root_link_pos_w[:, 2] - standing_root_z) / height_std)
  )
  lin_speed = torch.linalg.vector_norm(robot.data.root_link_lin_vel_w, dim=1)
  ang_speed = torch.linalg.vector_norm(robot.data.root_link_ang_vel_w, dim=1)
  stable = torch.exp(
    -torch.square(lin_speed / velocity_std)
    -torch.square(ang_speed / angular_velocity_std)
  )
  return height_match * stable * after_landing(env, grace_s)


def stand_foot_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", site_names=("left_foot", "right_foot"), preserve_order=True
  ),
  grace_s: float = 0.6,
) -> torch.Tensor:
  """Penalize foot sliding while a foot is in ground contact."""
  robot: Entity = env.scene[asset_cfg.name]
  sensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  contact = (sensor.data.found > 0).to(torch.float32)
  velocity = torch.linalg.vector_norm(
    robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1
  )
  return (
    torch.sum(torch.square(velocity) * contact, dim=1) * after_landing(env, grace_s)
  )
