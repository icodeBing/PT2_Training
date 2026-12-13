from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import CameraSensor, ContactSensor

from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  subtract_frame_transforms,
  quat_apply_inverse,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def gait_phase(env: ManagerBasedRlEnv, command_name: str = "twist") -> torch.Tensor:
    """Return the adaptive command phase as ``(sin(phase), cos(phase))``."""
    command_term = env.command_manager.get_term(command_name)
    phase_observation = getattr(command_term, "gait_phase_observation", None)
    if phase_observation is None:
        raise ValueError(
            f"Command '{command_name}' does not have an adaptive gait phase enabled."
        )
    return phase_observation

def robot_body_pos_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    anchor_pos_w = asset.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]   # (num_envs, 3)
    anchor_quat_w = asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]  # (num_envs, 4)
    
    body_pos_w = asset.data.body_link_pos_w[:, body_cfg.body_ids]     # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 4)

    num_bodies = body_pos_w.shape[1]
    pos_b, _ = subtract_frame_transforms(
        anchor_pos_w[:, None, :].expand(-1, num_bodies, -1),
        anchor_quat_w[:, None, :].expand(-1, num_bodies, -1),
        body_pos_w,
        body_quat_w,
    )
    return pos_b.reshape(env.num_envs, -1)

def robot_body_ori_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    anchor_pos_w = asset.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]   # (num_envs, 3)
    anchor_quat_w = asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]  # (num_envs, 4)
    
    body_pos_w = asset.data.body_link_pos_w[:, body_cfg.body_ids]     # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 4)

    num_bodies = body_pos_w.shape[1]
    _, ori_b = subtract_frame_transforms(
        anchor_pos_w[:, None, :].expand(-1, num_bodies, -1),
        anchor_quat_w[:, None, :].expand(-1, num_bodies, -1),
        body_pos_w,
        body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)

def robot_body_lin_vel_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    body_lin_vel_w = asset.data.body_link_lin_vel_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]       # (num_envs, num_bodies, 4)

    num_bodies = body_lin_vel_w.shape[1]

    body_lin_vel_b = quat_apply_inverse(
        body_quat_w.reshape(-1, 4),
        body_lin_vel_w.reshape(-1, 3),
    ).reshape(env.num_envs, num_bodies, 3)

    return body_lin_vel_b.reshape(env.num_envs, -1)

def robot_body_ang_vel_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    body_ang_vel_w = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]       # (num_envs, num_bodies, 4)

    num_bodies = body_ang_vel_w.shape[1]

    body_ang_vel_b = quat_apply_inverse(
        body_quat_w.reshape(-1, 4),
        body_ang_vel_w.reshape(-1, 3),
    ).reshape(env.num_envs, num_bodies, 3)

    return body_ang_vel_b.reshape(env.num_envs, -1)


class delayed_depth_image:
  """Delayed depth-image observation for a mounted ``CameraSensor``.

  The term returns a flattened ``(num_envs, frames * height * width)`` tensor so
  it can live in the same concatenated observation group as vector terms. The
  policy splits off the final ``frames * height * width`` entries and reshapes
  them back into ``(frames, height, width)``.
  """

  def __init__(self, cfg, env):
    params = cfg.params
    self.sensor_name = params.get("sensor_name", "camera")
    self.num_output_frames = int(params.get("num_output_frames", 8))
    crop_region = params.get("crop_region", (0, 0, 0, 0))
    (
      self.crop_top,
      self.crop_bottom,
      self.crop_left,
      self.crop_right,
    ) = crop_region
    self.depth_range = tuple(params.get("depth_range", (0.0, 2.5)))
    self.output_range = tuple(params.get("output_range", (0.0, 1.0)))
    self.blur_kernel_size = int(params.get("gaussian_blur_kernel_size", 3))
    self.blur_sigma = float(params.get("gaussian_blur_sigma", 1.0))

    sensor: CameraSensor = env.scene[self.sensor_name]
    raw_height = sensor.cfg.height
    raw_width = sensor.cfg.width
    out_height = raw_height - self.crop_top - self.crop_bottom
    out_width = raw_width - self.crop_left - self.crop_right
    self.output_shape = (self.num_output_frames, out_height, out_width)
    self._history = torch.zeros(
      (env.num_envs,) + self.output_shape,
      device=env.device,
    )

  def reset(self, env_ids=None):
    if env_ids is None:
      self._history.zero_()
    else:
      self._history[env_ids] = 0.0

  def __call__(self, env, **kwargs):
    del kwargs  # Runtime params are pinned in __init__ for consistency.
    sensor: CameraSensor = env.scene[self.sensor_name]
    depth = sensor.data.depth
    if depth is None:
      return self._history.reshape(env.num_envs, -1)

    frame = self._process_frame(depth)
    self._history = torch.cat([self._history[:, 1:], frame.unsqueeze(1)], dim=1)
    return self._history.reshape(env.num_envs, -1)

  def _process_frame(self, depth: torch.Tensor) -> torch.Tensor:
    height = depth.shape[1]
    width = depth.shape[2]
    x = depth[
      :,
      self.crop_top : height - self.crop_bottom,
      self.crop_left : width - self.crop_right,
      :,
    ]
    x = x.permute(0, 3, 1, 2).float()
    x = self._gaussian_blur(x)

    min_depth, max_depth = self.depth_range
    out_min, out_max = self.output_range
    x = x.clamp(min_depth, max_depth)
    x = (x - min_depth) / (max_depth - min_depth)
    x = x * (out_max - out_min) + out_min
    return x.squeeze(1)

  def _gaussian_blur(self, x: torch.Tensor) -> torch.Tensor:
    if self.blur_kernel_size <= 1:
      return x
    axis = torch.arange(
      self.blur_kernel_size,
      dtype=x.dtype,
      device=x.device,
    ) - (self.blur_kernel_size - 1) / 2
    gaussian = torch.exp(-0.5 * (axis / self.blur_sigma) ** 2)
    gaussian = gaussian / gaussian.sum()
    kernel = gaussian[:, None] @ gaussian[None, :]
    kernel = kernel.view(1, 1, self.blur_kernel_size, self.blur_kernel_size)
    padding = self.blur_kernel_size // 2
    return F.conv2d(x, kernel, padding=padding)


class delayed_visualizable_image:
  """Delayed visual image term for the noisy GPU camera.

  The noisy camera already maintains ``data_histories``. This term samples a
  delayed stack from ``distance_to_image_plane_noised_history`` and returns it
  flattened as ``(num_envs, frames * height * width)`` so it can be concatenated
  with the vector proprioception terms.
  """

  def __init__(self, cfg, env):
    params = cfg.params
    self.sensor_cfg = params.get("sensor_cfg")
    self.sensor_name = (
      self.sensor_cfg.name if self.sensor_cfg is not None else params.get("sensor_name", "camera")
    )
    self.data_type = params["data_type"]
    self.delayed_frame_ranges = tuple(params.get("delayed_frame_ranges", (0, 0)))
    self.delayed_frame_distribution = params.get("delayed_frame_distribution", "uniform")
    self.history_skip_frames = max(int(params.get("history_skip_frames", 1)), 1)
    self.num_output_frames = max(int(params.get("num_output_frames", 0)), 1)

    sensor = env.scene[self.sensor_name]
    self.sensor = sensor
    history_data = sensor.data.output[self.data_type]
    if history_data.ndim < 5:
      raise ValueError(
        f"sensor data of type {self.data_type} should have (N, history, H, W, C) shape, "
        f"got {tuple(history_data.shape)}."
      )
    self.sensor_history_length = history_data.shape[1]
    self.output_shape = (
      self.num_output_frames,
      history_data.shape[2],
      history_data.shape[3],
    )
    self._num_delayed_frames = torch.zeros(
      env.num_envs,
      device=env.device,
    )

    self.frame_offset = torch.flip(
      torch.arange(
        0,
        self.num_output_frames * self.history_skip_frames,
        self.history_skip_frames,
        device=env.device,
      ),
      dims=(0,),
    )
    self._check_delay_bounds()

  def _check_delay_bounds(self) -> None:
    max_delayed_frames = self.delayed_frame_ranges[1]
    frames_needed = (self.num_output_frames - 1) * self.history_skip_frames + 1
    if (frames_needed + max_delayed_frames) > self.sensor_history_length:
      raise ValueError(
        "The delayed frame ranges are too large for the sensor history length. "
        f"max delayed frames={max_delayed_frames}, frames needed={frames_needed}, "
        f"history length={self.sensor_history_length}."
      )

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    else:
      env_ids = torch.as_tensor(env_ids, device=self._num_delayed_frames.device, dtype=torch.long)
    n = self._num_delayed_frames[env_ids].numel()
    low, high = self.delayed_frame_ranges
    if self.delayed_frame_distribution == "uniform":
      sampled = torch.rand(n, device=self._num_delayed_frames.device) * (high - low) + low
    elif self.delayed_frame_distribution == "log_uniform" and low > 0:
      sampled = torch.exp(
        torch.rand(n, device=self._num_delayed_frames.device) * (torch.log(torch.tensor(high)) - torch.log(torch.tensor(low)))
        + torch.log(torch.tensor(low))
      )
    else:
      sampled = torch.rand(n, device=self._num_delayed_frames.device) * (high - low) + low
    self._num_delayed_frames[env_ids] = sampled

  def __call__(self, env, **kwargs):
    del kwargs
    images = self.sensor.data.output[self.data_type].clone()
    images = images.squeeze(-1)  # (N, history, H, W)
    frame_indices = (
      self.sensor_history_length
      - self.frame_offset.unsqueeze(0)
      - self._num_delayed_frames.unsqueeze(1)
      - 1
    )
    frame_indices = frame_indices.to(dtype=torch.long)
    batch_indices = (
      torch.arange(images.shape[0], device=images.device)
      .unsqueeze(1)
      .expand(-1, frame_indices.shape[1])
      .to(dtype=torch.long)
    )
    delayed_frames = images[batch_indices, frame_indices]  # (N, frames, H, W)
    return delayed_frames.reshape(env.num_envs, -1)
