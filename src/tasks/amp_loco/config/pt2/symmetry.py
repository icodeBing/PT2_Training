"""PT2 左右镜像：交换左右名称、修正坐标符号，再沿 batch 维追加镜像样本。

观测项从 observation manager 读取，动作顺序从 action manager 读取。
新增观测项时，需要在 _mirror_observations 中明确其镜像规则。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


# 关节镜像符号由 PT2 XML 的轴方向决定，不能直接套用其他机器人的符号表。
# PT2 左右肩／髋／膝 pitch 轴同为 +Y，交换左右后数值保持原符号。
_JOINT_MIRROR_SIGNS = {
  "waist_yaw_joint": -1.0,
  "shoulder_pitch_joint": 1.0,
  "shoulder_roll_joint": -1.0,
  "shoulder_yaw_joint": -1.0,
  "elbow_pitch_joint": -1.0,
  "hip_pitch_joint": 1.0,
  "hip_roll_joint": -1.0,
  "hip_yaw_joint": -1.0,
  "knee_pitch_joint": 1.0,
  "ankle_pitch_joint": 1.0,
  "ankle_roll_joint": -1.0,
}


def _counterpart_name(name: str) -> str:
  if name.startswith("left_"):
    return "right_" + name.removeprefix("left_")
  if name.startswith("right_"):
    return "left_" + name.removeprefix("right_")
  return name


def _joint_sign(name: str) -> float:
  if name in _JOINT_MIRROR_SIGNS:
    return _JOINT_MIRROR_SIGNS[name]
  for suffix, sign in _JOINT_MIRROR_SIGNS.items():
    if name.endswith(suffix):
      return sign
  raise ValueError(f"No PT2 mirror sign is defined for joint '{name}'.")


def _mirror_named_values(
  values: torch.Tensor,
  names: list[str] | tuple[str, ...],
  *,
  signs: torch.Tensor | None = None,
  axis: int = -1,
) -> torch.Tensor:
  """按名称交换左右索引，再应用各分量的镜像符号。"""
  name_to_index = {name: index for index, name in enumerate(names)}
  try:
    source_indexes = [name_to_index[_counterpart_name(name)] for name in names]
  except KeyError as error:
    raise ValueError(f"Missing PT2 mirror counterpart for '{error.args[0]}'.") from error
  mirrored = torch.index_select(
    values,
    axis,
    torch.tensor(source_indexes, device=values.device),
  )
  if signs is not None:
    mirrored = mirrored * signs
  return mirrored


def _mirror_joint_values(
  values: torch.Tensor,
  joint_names: list[str] | tuple[str, ...],
) -> torch.Tensor:
  if values.shape[-1] != len(joint_names):
    raise ValueError(
      f"Expected {len(joint_names)} joint values, got {values.shape[-1]}."
    )
  signs = values.new_tensor([_joint_sign(name) for name in joint_names])
  return _mirror_named_values(values, joint_names, signs=signs)


def _reshape_vectors(values: torch.Tensor, width: int) -> torch.Tensor:
  if values.shape[-1] % width != 0:
    raise ValueError(
      f"Observation width {values.shape[-1]} is not divisible by {width}."
    )
  return values.reshape(values.shape[0], -1, width)


def _mirror_vectors(values: torch.Tensor, signs: tuple[float, ...]) -> torch.Tensor:
  vectors = _reshape_vectors(values, len(signs))
  mirrored = vectors * values.new_tensor(signs)
  return mirrored.reshape_as(values)


def _mirror_joint_history(
  values: torch.Tensor,
  joint_names: list[str] | tuple[str, ...],
) -> torch.Tensor:
  # 每一历史帧独立交换左右关节，最后恢复原有的展平布局。
  history = _reshape_vectors(values, len(joint_names))
  return _mirror_joint_values(history, joint_names).reshape_as(values)


def _mirror_body_history(
  values: torch.Tensor,
  body_names: list[str] | tuple[str, ...],
  component_signs: tuple[float, ...],
) -> torch.Tensor:
  # 同时处理历史帧、刚体顺序和位置／旋转分量的符号。
  frame_width = len(body_names) * len(component_signs)
  history = _reshape_vectors(values, frame_width)
  history = history.reshape(
    values.shape[0], -1, len(body_names), len(component_signs)
  )
  signs = values.new_tensor(component_signs)
  mirrored = _mirror_named_values(history, body_names, axis=-2) * signs
  return mirrored.reshape_as(values)


def _term_slices(manager, group_name: str):
  # 使用 manager 的实际维度定位观测项，避免写死关节数或历史帧偏移。
  offset = 0
  for term_name, shape in zip(
    manager.active_terms[group_name],
    manager.group_obs_term_dim[group_name],
    strict=True,
  ):
    width = int(np.prod(shape))
    yield term_name, slice(offset, offset + width)
    offset += width


def _mirror_observations(
  obs: torch.Tensor,
  env: ManagerBasedRlEnv,
  obs_type: str,
) -> torch.Tensor:
  base_env = env.unwrapped
  group_name = "actor" if obs_type == "policy" else "critic"
  if obs_type not in ("policy", "critic"):
    raise ValueError(f"Unsupported PT2 symmetry observation type: {obs_type}")

  manager = base_env.observation_manager
  robot = base_env.scene["robot"]
  joint_names = list(robot.joint_names)
  mirrored = obs.clone()
  for term_name, term_slice in _term_slices(manager, group_name):
    term = obs[:, term_slice]
    if term_name == "base_ang_vel":
      # 关于 x-z 平面反射：角速度是轴向量，符号为 (-x, +y, -z)。
      transformed = _mirror_vectors(term, (-1.0, 1.0, -1.0))
    elif term_name in ("projected_gravity", "base_lin_vel"):
      # 重力和线速度是普通向量，只反转横向 y 分量。
      transformed = _mirror_vectors(term, (1.0, -1.0, 1.0))
    elif term_name == "command":
      # 命令 (vx, vy, yaw_rate)：前进不变，侧向和转向取反。
      transformed = _mirror_vectors(term, (1.0, -1.0, -1.0))
    elif term_name in ("joint_pos", "joint_vel", "actions"):
      transformed = _mirror_joint_history(term, joint_names)
    elif term_name == "gait_phase":
      # A left/right swap advances the phase by half a cycle:
      # sin(phi + pi) = -sin(phi), cos(phi + pi) = -cos(phi).
      transformed = _mirror_vectors(term, (-1.0, -1.0))
    elif term_name == "height_scan":
      # Yaw-aligned terrain heights are scalars; reflection reverses only Y.
      term_cfg = manager.get_term_cfg(group_name, term_name)
      nx = len(term_cfg.params["x_points"])
      ny = len(term_cfg.params["y_points"])
      transformed = term.reshape(term.shape[0], -1, nx, ny).flip(-1).reshape_as(term)
    elif term_name == "depth_image":
      # The watch camera sits on the sagittal plane, so mirroring the robot
      # flips a depth image along its width axis.  The term owns its own frame
      # stack, so the flat layout is (frames, height, width) without the
      # proprioceptive history that the vector terms carry.
      term_cfg = manager.get_term_cfg(group_name, term_name)
      output_shape = term_cfg.func.output_shape
      transformed = (
        term.reshape(term.shape[0], *output_shape)
        .flip(dims=[-1])
        .reshape(term.shape[0], -1)
      )
    elif term_name in ("body_pos_b", "body_ori_b"):
      term_cfg = manager.get_term_cfg(group_name, term_name)
      body_names = tuple(term_cfg.params["body_cfg"].body_names)
      component_signs = (
        # body_ori_b 是旋转矩阵前两列的 6D 表示，需要逐元素处理符号。
        (1.0, -1.0, 1.0)
        if term_name == "body_pos_b"
        else (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
      )
      transformed = _mirror_body_history(term, body_names, component_signs)
    else:
      raise ValueError(
        f"No PT2 symmetry transform is defined for {group_name}/{term_name}."
      )
    mirrored[:, term_slice] = transformed
  return mirrored


def _mirror_actions(actions: torch.Tensor, env: ManagerBasedRlEnv) -> torch.Tensor:
  base_env = env.unwrapped
  action_manager = base_env.action_manager
  if action_manager.active_terms != ["joint_pos"]:
    raise ValueError(
      "PT2 symmetry requires exactly one 'joint_pos' action term, got "
      f"{action_manager.active_terms}."
    )
  # 动作目标的排列可能不同于观测关节排列，必须使用实际 target_names。
  joint_names = action_manager.get_term("joint_pos").target_names
  return _mirror_joint_values(actions, joint_names)


@torch.no_grad()
def compute_symmetric_states(
  obs: torch.Tensor | None,
  actions: torch.Tensor | None,
  env: ManagerBasedRlEnv,
  obs_type: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
  """返回 [原始 batch, 镜像 batch]，支持只传观测或只传动作。"""
  if obs is not None:
    mirrored_obs = _mirror_observations(obs, env, obs_type)
    obs = torch.cat((obs, mirrored_obs), dim=0)
  if actions is not None:
    mirrored_actions = _mirror_actions(actions, env)
    actions = torch.cat((actions, mirrored_actions), dim=0)
  return obs, actions
