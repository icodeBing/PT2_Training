"""MDP terms for the fixed-bench sit-down task."""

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


# FK validation against the MOBO MJCF shows the supplied 21-column clip omits
# right_shoulder_yaw_joint.  Inserting that joint at index 7 reproduces the
# named body positions to numerical precision.
_MOTION_JOINT_NAMES = (
  "waist_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_pitch_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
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
_MOTION_JOINT_NAMES_WITHOUT_RIGHT_SHOULDER_YAW = tuple(
  name for name in _MOTION_JOINT_NAMES if name != "right_shoulder_yaw_joint"
)


_MOTION_CACHE: dict[tuple[str, str], dict[str, torch.Tensor | tuple[str, ...]]] = {}


def _load_sit_frame(
  motion_file: str, device: str | torch.device
) -> dict[str, torch.Tensor | tuple[str, ...]]:
  key = (str(Path(motion_file).resolve()), str(device))
  cached = _MOTION_CACHE.get(key)
  if cached is not None:
    return cached
  data = np.load(motion_file)
  if data["joint_pos"].shape[0] == 0:
    raise ValueError(f"Sit motion file has no frames: {motion_file}")
  joint_names = (
    tuple(str(name) for name in data["joint_names"].tolist())
    if "joint_names" in data.files
    else _MOTION_JOINT_NAMES_WITHOUT_RIGHT_SHOULDER_YAW
  )
  if len(joint_names) != data["joint_pos"].shape[1]:
    raise ValueError(
      f"Motion joint_names has {len(joint_names)} entries, but joint_pos has "
      f"{data['joint_pos'].shape[1]} columns: {motion_file}"
    )
  frame = {
    "root_pos": torch.as_tensor(data["body_pos_w"][0, 0], dtype=torch.float32, device=device),
    "root_quat": torch.as_tensor(data["body_quat_w"][0, 0], dtype=torch.float32, device=device),
    "root_lin_vel": torch.as_tensor(data["body_lin_vel_w"][0, 0], dtype=torch.float32, device=device),
    "root_ang_vel": torch.as_tensor(data["body_ang_vel_w"][0, 0], dtype=torch.float32, device=device),
    "joint_pos": torch.as_tensor(data["joint_pos"][0], dtype=torch.float32, device=device),
    "joint_vel": torch.as_tensor(data["joint_vel"][0], dtype=torch.float32, device=device),
    "joint_names": joint_names,
  }
  _MOTION_CACHE[key] = frame
  return frame


def _resolve_env_ids(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  return env_ids.to(device=env.device, dtype=torch.long)


def reset_sit_scene(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  motion_file: str,
  bench_height_range: tuple[float, float],
  bench_offset_x: float = -0.21,
  robot_asset_name: str = "robot",
  bench_asset_name: str = "bench",
) -> None:
  """Reset the robot to the standing frame and place a bench behind it.

  The bench is a fixed-base mocap entity, so each environment can receive an
  independent seat height without changing the compiled MuJoCo model.
  """
  ids = _resolve_env_ids(env, env_ids)
  if len(ids) == 0:
    return
  if bench_height_range[1] <= bench_height_range[0]:
    raise ValueError("bench_height_range must be increasing")

  robot: Entity = env.scene[robot_asset_name]
  bench: Entity = env.scene[bench_asset_name]
  frame = _load_sit_frame(motion_file, env.device)

  root_pos_frame = frame["root_pos"]
  root_quat_frame = frame["root_quat"]
  root_lin_vel = frame["root_lin_vel"]
  root_ang_vel = frame["root_ang_vel"]
  joint_pos_frame = frame["joint_pos"]
  joint_vel_frame = frame["joint_vel"]
  joint_names = frame["joint_names"]
  assert isinstance(root_pos_frame, torch.Tensor)
  assert isinstance(root_quat_frame, torch.Tensor)
  assert isinstance(root_lin_vel, torch.Tensor)
  assert isinstance(root_ang_vel, torch.Tensor)
  assert isinstance(joint_pos_frame, torch.Tensor)
  assert isinstance(joint_vel_frame, torch.Tensor)
  assert isinstance(joint_names, tuple)

  # Keep the trajectory's height and heading, while placing every instance at
  # its terrain origin in x/y.  This is the same convention as AMP motion reset.
  low, high = current_bench_seat_range(env, (bench_height_range[0], bench_height_range[1]))
  bench_height_range = (low, high)

  root_pos = env.scene.env_origins[ids].clone()
  root_pos[:, 2] = root_pos_frame[2]
  root_quat = torch.nn.functional.normalize(root_quat_frame, dim=-1).expand(len(ids), -1)
  robot.write_root_link_pose_to_sim(
    torch.cat((root_pos, root_quat), dim=-1), env_ids=ids
  )
  root_vel = torch.cat((root_lin_vel, root_ang_vel), dim=-1).expand(len(ids), -1)
  robot.write_root_link_velocity_to_sim(root_vel, env_ids=ids)

  # Map named columns into MOBO's 22-joint asset; the omitted shoulder-yaw
  # joint remains at its default value.
  default_joint_pos = robot.data.default_joint_pos
  default_joint_vel = robot.data.default_joint_vel
  if default_joint_pos is None or default_joint_vel is None:
    raise RuntimeError("Robot default joint state is unavailable")
  default_pos = default_joint_pos[ids].clone()
  default_vel = default_joint_vel[ids].clone()
  name_to_index = {name: i for i, name in enumerate(joint_names)}
  for asset_index, name in enumerate(robot.joint_names):
    source_index = name_to_index.get(name)
    if source_index is None:
      continue
    default_pos[:, asset_index] = joint_pos_frame[source_index]
    default_vel[:, asset_index] = joint_vel_frame[source_index]
  limits = robot.data.soft_joint_pos_limits[ids]
  default_pos.clamp_(limits[..., 0], limits[..., 1])
  robot.write_joint_state_to_sim(default_pos, default_vel, env_ids=ids)

  # The preceding native geom-size reset event samples one box height per
  # world. Use that same sample to put the block bottom on the floor.
  geom_ids = bench.indexing.geom_ids.to(device=env.device, dtype=ids.dtype)
  if geom_ids.numel() != 1:
    raise RuntimeError(
      f"Expected one bench geom, found {geom_ids.numel()} for {bench_asset_name}"
    )
  env_grid, geom_grid = torch.meshgrid(ids, geom_ids, indexing="ij")
  geom_size = env.sim.model.geom_size[env_grid, geom_grid]
  seat_height = geom_size[..., 2].mean(dim=1) * 2.0

  # Place the block behind the robot, following its reset heading.
  local_offset = torch.zeros((len(ids), 3), device=env.device)
  dynamic_offset = getattr(env, "_bench_offset_x", None)
  if isinstance(dynamic_offset, float):
    bench_offset_x = dynamic_offset
  local_offset[:, 0] = bench_offset_x
  bench_pos = root_pos + quat_apply(yaw_quat(root_quat), local_offset)
  bench_pos[:, 2] = seat_height * 0.5
  bench_quat = yaw_quat(root_quat)
  bench.write_mocap_pose_to_sim(
    torch.cat((bench_pos, bench_quat), dim=-1), env_ids=ids
  )
  if not hasattr(env, "_sit_seat_height"):
    env._sit_seat_height = torch.zeros(env.num_envs, device=env.device)
  env._sit_seat_height[ids] = seat_height


def bench_position_b(
  env: ManagerBasedRlEnv,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Return bench center in the robot's yaw-aligned root frame."""
  robot: Entity = env.scene[robot_asset_name]
  bench: Entity = env.scene[bench_asset_name]
  delta_w = bench.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), delta_w)


def bench_position_observation(
  env: ManagerBasedRlEnv,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  pos_b = bench_position_b(env, bench_asset_name, robot_asset_name).clone()
  # Expose seat top relative to the robot root, not the block center. This is
  # also valid before the first reset, when managers probe observation shapes.
  bench: Entity = env.scene[bench_asset_name]
  geom_ids = bench.indexing.geom_ids
  half_height = env.sim.model.geom_size[:, geom_ids, 2].mean(dim=1)
  pos_b[:, 2] += half_height
  return pos_b


def bench_contact_observation(
  env: ManagerBasedRlEnv,
  sensor_name: str = "bench_contact",
) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=1, keepdim=True).to(torch.float32)


def _contact_mask(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=1)


def bench_approach_reward(
  env: ManagerBasedRlEnv,
  target_x: float = 0.0,
  x_std: float = 0.20,
  y_std: float = 0.16,
  bench_asset_name: str = "bench",
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  pos_b = bench_position_b(env, bench_asset_name, robot_asset_name)
  error = torch.square((pos_b[:, 0] - target_x) / x_std)
  error += torch.square(pos_b[:, 1] / y_std)
  return torch.exp(-error)


def sit_height_reward(
  env: ManagerBasedRlEnv,
  root_offset: float = 0.015,
  std: float = 0.07,
  stand_height: float = 0.389,
  below_gain: float = 3.0,
  robot_asset_name: str = "robot",
) -> torch.Tensor:
  """Reward the fraction of the standing -> seated height drop that is done.

  A Gaussian around the seat height gives no gradient while the robot is still
  upright (~0.24 m away, exp(-0.24^2/0.07^2) ~ 1e-5), which is exactly where
  the deep-squat sit gets stuck.  The linear progress form keeps a constant
  gradient all the way down; ``std`` is kept for backwards compatibility.
  """
  del std
  robot: Entity = env.scene[robot_asset_name]
  seat_height = getattr(env, "_sit_seat_height", None)
  if not isinstance(seat_height, torch.Tensor):
    raise RuntimeError("reset_sit_scene must run before sit_height_reward")
  target = seat_height + root_offset
  z = robot.data.root_link_pos_w[:, 2]
  drop = torch.clamp((stand_height - z) / (stand_height - target).clamp_min(1e-3), 0.0, 1.0)
  # Sitting *below* the seat target means the pelvis sinks into the bench (the
  # mesh interpenetration the user sees); charge for every centimetre of it.
  below = torch.relu(target - z)
  proximity = bench_approach_reward(
    env, target_x=0.0, x_std=0.30, y_std=0.20
  )
  return proximity * torch.clamp(drop - below_gain * below, min=0.0)


def bench_contact_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str = "bench_contact",
) -> torch.Tensor:
  return _contact_mask(env, sensor_name).to(torch.float32)


def sit_hold_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str = "bench_contact",
  velocity_std: float = 0.20,
  angular_velocity_std: float = 0.60,
) -> torch.Tensor:
  robot: Entity = env.scene["robot"]
  contact = _contact_mask(env, sensor_name).to(torch.float32)
  lin_speed = torch.linalg.vector_norm(robot.data.root_link_lin_vel_w, dim=1)
  ang_speed = torch.linalg.vector_norm(robot.data.root_link_ang_vel_w, dim=1)
  stable = torch.exp(
    -torch.square(lin_speed / velocity_std)
    -torch.square(ang_speed / angular_velocity_std)
  )
  return contact * stable


def sit_foot_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", site_names=("left_foot", "right_foot"), preserve_order=True
  ),
) -> torch.Tensor:
  """Penalize foot sliding while either foot is in ground contact."""
  robot: Entity = env.scene[asset_cfg.name]
  sensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  contact = (sensor.data.found > 0).to(torch.float32)
  velocity = torch.linalg.vector_norm(
    robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1
  )
  return torch.sum(torch.square(velocity) * contact, dim=1)


def foot_flatness(quat: torch.Tensor, exponent: float = 8.0) -> torch.Tensor:
  """Return 1.0 for a sole parallel to the ground, decaying with tilt.

  ``quat`` is the world orientation (w, x, y, z) of the ankle-roll link, whose
  +z axis is the sole normal when the foot is flat on the floor.
  """
  sole_normal = torch.tensor(
    [0.0, 0.0, 1.0], device=quat.device, dtype=quat.dtype
  ).expand(*quat.shape[:-1], 3)
  up = quat_apply(quat, sole_normal)
  tilt = 1.0 - up[..., 2]
  return torch.exp(-exponent * torch.square(tilt))


def feet_airborne_penalty(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...] = ("left_foot_ground", "right_foot_ground"),
  seated_sensor_name: str = "bench_contact",
) -> torch.Tensor:
  """Penalize feet lifted off the ground while the pelvis is on the bench.

  Airborne feet let the policy dangle and jitter its ankles; one lifted foot
  costs 1.0, two cost 2.0.  While the robot is still standing up / approaching
  the bench the pelvis is not on the seat yet, so the term stays inactive.
  """
  seated = _contact_mask(env, seated_sensor_name).to(torch.float32)
  airborne = torch.stack(
    [1.0 - _contact_mask(env, name).to(torch.float32) for name in sensor_names], dim=1
  )
  return seated * airborne.sum(dim=1)


def feet_flat_contact_reward(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...] = ("left_foot_ground", "right_foot_ground"),
  asset_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot",
    body_names=("left_ankle_roll_Link", "right_ankle_roll_Link"),
    preserve_order=True,
  ),
  seated_sensor_name: str = "bench_contact",
  exponent: float = 8.0,
) -> torch.Tensor:
  """Reward feet that plant the sole flat on the ground while seated."""
  robot: Entity = env.scene[asset_cfg.name]
  assert asset_cfg.body_ids is not None
  quat = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
  flat = foot_flatness(quat, exponent)
  contact = torch.stack(
    [_contact_mask(env, name).to(torch.float32) for name in sensor_names], dim=1
  )
  seated = _contact_mask(env, seated_sensor_name).to(torch.float32)
  return seated * (flat * contact).mean(dim=1)


# --------------------------------------------------------------------------- #
# Bench-height curriculum
# --------------------------------------------------------------------------- #
def current_bench_seat_range(
  env: ManagerBasedRlEnv, default: tuple[float, float]
) -> tuple[float, float]:
  """Seat-height range for this reset (curriculum value if one is active)."""
  dynamic = getattr(env, "_bench_height_range", None)
  if isinstance(dynamic, tuple) and len(dynamic) == 2 and dynamic[1] > dynamic[0]:
    return dynamic
  return default


def randomize_bench_seat_height(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  bench_height_range: tuple[float, float] = (0.12, 0.18),
  asset_cfg: SceneEntityCfg = SceneEntityCfg("bench", geom_names=("bench_geom",)),
) -> None:
  """Sample the bench top height from the curriculum's current range.

  ``dr.geom_size`` samples the box half-height; the box is re-seated on the
  floor by ``reset_sit_scene`` using the same sample.
  """
  from mjlab.envs.mdp import dr

  low, high = current_bench_seat_range(env, bench_height_range)
  dr.geom_size(
    env,
    env_ids,
    ranges=(low * 0.5, high * 0.5),
    asset_cfg=asset_cfg,
    operation="abs",
    axes=[2],
    shared_random=False,
  )


def bench_height_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  start_range: tuple[float, float] = (0.15, 0.19),
  end_range: tuple[float, float] = (0.039, 0.099),
  hold_steps: int = 6000,
  anneal_steps: int = 6000,
) -> dict[str, float]:
  """Start on a tall bench, then lower the seat to the reference height.

  A seat at the clip's measured pelvis height (0.069 m) needs a deep squat
  before any bench contact is possible, which from-scratch exploration almost
  never finds; starting high reproduces the easy contact phase first.
  """
  step = int(getattr(env, "common_step_counter", 0))
  if step <= hold_steps:
    progress = 0.0
  else:
    progress = min(1.0, (step - hold_steps) / max(1, anneal_steps))
  low = start_range[0] + progress * (end_range[0] - start_range[0])
  high = start_range[1] + progress * (end_range[1] - start_range[1])
  env._bench_height_range = (float(low), float(high))
  return {
    "seat_center": 0.5 * (low + high),
    "seat_half_range": 0.5 * (high - low),
    "progress": progress,
  }


def bench_offset_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  start_x: float = -0.17,
  end_x: float = -0.27,
  hold_steps: int = 1200,
  anneal_steps: int = 3600,
) -> dict[str, float]:
  """Start with the bench close, then slide it back to its final offset.

  Sitting on a low seat only works once the pelvis is over the bench; starting
  close (easy contact, like the first successful run) and moving it back by
  10 cm keeps the contact signal alive while the final geometry is reached.
  """
  step = int(getattr(env, "common_step_counter", 0))
  if step <= hold_steps:
    progress = 0.0
  else:
    progress = min(1.0, (step - hold_steps) / max(1, anneal_steps))
  offset = start_x + progress * (end_x - start_x)
  env._bench_offset_x = float(offset)
  return {"bench_offset_x": float(offset), "progress": progress}
