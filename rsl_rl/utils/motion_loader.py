from __future__ import annotations
import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from tqdm import tqdm

import mjlab.utils.lab_api.math as math_utils


class AMPLoader:
    def __init__(self, motion_file: str,
                 body_names: Sequence[str],
                 anchor_name: str,
                 all_body_names: Sequence[str],
                 device: str = "cuda:0"):
        """Load AMP motion data.

        Args:
            motion_file: Path to a single .npz file or a directory of .npz files.
            body_names: Names of the target bodies to track.
            anchor_name: Name of the anchor (root) body.
            all_body_names: Ordered list of *all* body names in the model.
                The index of each name in this list must match the body
                dimension in the .npz arrays.
            device: Torch device.
        """
        assert os.path.exists(motion_file), f"Invalid path: {motion_file}"
        # Resolve fallback name -> index from the live model. Individual npz files
        # may carry body_names metadata with a different body dimension order.
        all_names_list = list(all_body_names)
        fallback_body_indexes = [all_names_list.index(n) for n in body_names]
        fallback_anchor_index = all_names_list.index(anchor_name)
        self._body_names = tuple(body_names)
        self._anchor_name = anchor_name
        self._num_bodies = len(self._body_names)

        # 检查是文件还是文件夹
        if os.path.isfile(motion_file):
            # 单个文件的情况（保持向后兼容）
            motion_files = [motion_file]
            motion_names = [os.path.splitext(os.path.basename(motion_file))[0]]
        elif os.path.isdir(motion_file):
            # 文件夹的情况：递归查找所有子目录下的 .npz 文件
            motion_names = []
            motion_files = []
            for root, _dirs, files in os.walk(motion_file):
                for filename in sorted(files):
                    if filename.endswith('.npz'):
                        motion_names.append(os.path.splitext(filename)[0])
                        motion_files.append(os.path.join(root, filename))
            motion_files, motion_names = zip(*sorted(zip(motion_files, motion_names))) if motion_files else ([], [])
            motion_files, motion_names = list(motion_files), list(motion_names)
            assert len(motion_files) > 0, f"No npz files found in directory: {motion_file}"
        else:
            raise ValueError(f"Path is neither a file nor a directory: {motion_file}")
        
        # 存储所有motion的数据列表
        self.motion_names = motion_names
        self._body_pos_b_list = []
        self._body_quat_b_list = []
        self._body_ori_b_list = []
        self._body_lin_vel_b_list = []
        self._body_ang_vel_b_list = []
        
        # 处理每个motion文件
        for motion_idx, (motion_name, motion_path) in enumerate(zip(motion_names, motion_files)):
            print(f"Processing motion {motion_idx+1}/{len(motion_files)}: {motion_name}")
            data = np.load(motion_path)
            if "body_names" in data.files:
                motion_body_names = [str(name) for name in data["body_names"].tolist()]
                missing = [name for name in (*self._body_names, self._anchor_name) if name not in motion_body_names]
                if missing:
                    raise ValueError(f"{motion_path} is missing body_names required by AMP: {missing}")
                body_indexes = [motion_body_names.index(name) for name in self._body_names]
                anchor_index = motion_body_names.index(self._anchor_name)
            else:
                body_indexes = fallback_body_indexes
                anchor_index = fallback_anchor_index
            
            if motion_idx == 0:
                self.fps = data["fps"]
            
            _dof_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
            _dof_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
            _body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
            _body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
            _body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
            _body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)

            time_step_total = _dof_pos.shape[0]
            
            # 为当前motion初始化存储
            _body_pos_b = torch.zeros((time_step_total, self._num_bodies, 3), dtype=torch.float32, device=device)
            _body_quat_b = torch.zeros((time_step_total, self._num_bodies, 4), dtype=torch.float32, device=device)
            _body_ori_b = torch.zeros((time_step_total, self._num_bodies, 6), dtype=torch.float32, device=device)
            _body_lin_vel_b = torch.zeros((time_step_total, self._num_bodies, 3), dtype=torch.float32, device=device)
            _body_ang_vel_b = torch.zeros((time_step_total, self._num_bodies, 3), dtype=torch.float32, device=device)
            
            # 处理所有帧
            for frame_idx in tqdm(range(time_step_total), desc=f"Preloading AMP data for {motion_name}"):
                # 获取当前帧的anchor和body数据
                tgt_anchor_pos_w = _body_pos_w[frame_idx, anchor_index, :].squeeze().unsqueeze(0).repeat(self._num_bodies, 1)
                tgt_anchor_quat_w = _body_quat_w[frame_idx, anchor_index, :].squeeze().unsqueeze(0).repeat(self._num_bodies, 1)
                tgt_body_pos_w = _body_pos_w[frame_idx, body_indexes, :]
                tgt_body_quat_w = _body_quat_w[frame_idx, body_indexes, :]
                tgt_body_lin_vel_w = _body_lin_vel_w[frame_idx, body_indexes, :]
                tgt_body_ang_vel_w = _body_ang_vel_w[frame_idx, body_indexes, :]

                # 计算body相对于anchor的位置和姿态 (局部坐标系)
                tgt_robot_body_pos_b, tgt_robot_body_quat_b = (
                    math_utils.subtract_frame_transforms(
                        tgt_anchor_pos_w,
                        tgt_anchor_quat_w,
                        tgt_body_pos_w,
                        tgt_body_quat_w,
                    )
                )

                # 将姿态四元数转换为旋转矩阵的前两列
                mat = math_utils.matrix_from_quat(tgt_robot_body_quat_b)
                tgt_robot_body_ori_b = mat[..., :, :2].reshape(self._num_bodies, 6)

                # 将速度转换到每个body自己的局部坐标系
                tgt_body_lin_vel_b = math_utils.quat_apply_inverse(
                    tgt_body_quat_w,
                    tgt_body_lin_vel_w,
                )

                tgt_body_ang_vel_b = math_utils.quat_apply_inverse(
                    tgt_body_quat_w,
                    tgt_body_ang_vel_w,
                )

                # 存储当前帧的局部坐标系数据
                _body_pos_b[frame_idx] = tgt_robot_body_pos_b
                _body_quat_b[frame_idx] = tgt_robot_body_quat_b
                _body_ori_b[frame_idx] = tgt_robot_body_ori_b
                _body_lin_vel_b[frame_idx] = tgt_body_lin_vel_b
                _body_ang_vel_b[frame_idx] = tgt_body_ang_vel_b
            
            # 将当前motion的数据添加到列表
            self._body_pos_b_list.append(_body_pos_b)
            self._body_quat_b_list.append(_body_quat_b)
            self._body_ori_b_list.append(_body_ori_b)
            self._body_lin_vel_b_list.append(_body_lin_vel_b)
            self._body_ang_vel_b_list.append(_body_ang_vel_b)

        # 为了向后兼容，使用第一个motion的数据作为默认值
        self.time_step_total = self._body_pos_b_list[0].shape[0]
        self.motion_total_time = self.time_step_total / self.fps
        self._body_pos_b = self._body_pos_b_list[0]
        self._body_quat_b = self._body_quat_b_list[0]
        self._body_ori_b = self._body_ori_b_list[0]
        self._body_lin_vel_b = self._body_lin_vel_b_list[0]
        self._body_ang_vel_b = self._body_ang_vel_b_list[0]

        # Optional task-specific conditioning.  The default path below remains
        # the original one-motion-per-mini-batch sampler used by every existing
        # task.  A task can opt in to a scalar condition and restrict motion
        # files for each condition without changing the base AMP dataset.
        self._condition_dim = 0
        self._condition_stairs_probability = 0.0
        self._condition_parkour_probability = 0.0
        self._condition_parkour_indices: tuple[int, ...] = ()

    def configure_conditioned_sampling(
        self,
        *,
        condition_dim: int,
        stairs_probability: float,
        parkour_probability: float,
        parkour_motion_names: Sequence[str],
    ) -> None:
        """Enable optional terrain-conditioned expert sampling.

        ``condition[..., 0] == 1`` denotes a stair environment.  Stair rows
        sample the named parkour clips with ``parkour_probability``; all
        non-stair rows are restricted to the remaining clips.  This method is
        intentionally opt-in so all existing AMP tasks retain their sampler.
        """
        if condition_dim < 1:
            raise ValueError("condition_dim must be positive")
        if not 0.0 <= stairs_probability <= 1.0:
            raise ValueError("stairs_probability must be in [0, 1]")
        if not 0.0 <= parkour_probability <= 1.0:
            raise ValueError("parkour_probability must be in [0, 1]")
        parkour_names = set(parkour_motion_names)
        indices = tuple(
            idx for idx, name in enumerate(self.motion_names) if name in parkour_names
        )
        missing = parkour_names.difference(self.motion_names)
        if missing:
            raise ValueError(
                "Conditioned AMP sampling is missing parkour motions: "
                + ", ".join(sorted(missing))
            )
        if not indices or len(indices) == len(self.motion_names):
            raise ValueError("Conditioned AMP sampling needs both parkour and regular motions")
        self._condition_dim = condition_dim
        self._condition_stairs_probability = float(stairs_probability)
        self._condition_parkour_probability = float(parkour_probability)
        self._condition_parkour_indices = indices

    def _flatten_motion_rows(
        self, motion_indices: torch.Tensor, frame_indices: torch.Tensor
    ) -> torch.Tensor:
        """Gather arbitrary motion/frame pairs into a flat AMP observation."""
        batch_size = motion_indices.shape[0]
        output = torch.empty(
            (batch_size, self.base_observation_dim),
            device=self._body_pos_b_list[0].device,
            dtype=self._body_pos_b_list[0].dtype,
        )
        for motion_idx in torch.unique(motion_indices).tolist():
            rows = torch.nonzero(motion_indices == motion_idx, as_tuple=False).flatten()
            frames = frame_indices[rows]
            body_pos = self._body_pos_b_list[motion_idx][frames]
            body_ori = self._body_ori_b_list[motion_idx][frames]
            body_lin_vel = self._body_lin_vel_b_list[motion_idx][frames]
            body_ang_vel = self._body_ang_vel_b_list[motion_idx][frames]
            output[rows] = torch.cat(
                [
                    body_pos.reshape(rows.numel(), -1),
                    body_ori.reshape(rows.numel(), -1),
                    body_lin_vel.reshape(rows.numel(), -1),
                    body_ang_vel.reshape(rows.numel(), -1),
                ],
                dim=-1,
            )
        return output

    def _conditioned_batch(self, mini_batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one condition-aware expert batch and its one-step successor."""
        device = self._body_pos_b_list[0].device
        conditions = (
            torch.rand(mini_batch_size, device=device)
            < self._condition_stairs_probability
        )
        parkour_mask = conditions & (
            torch.rand(mini_batch_size, device=device)
            < self._condition_parkour_probability
        )
        regular_indices = tuple(
            idx for idx in range(len(self.motion_names))
            if idx not in self._condition_parkour_indices
        )
        parkour_choices = torch.tensor(self._condition_parkour_indices, device=device)
        regular_choices = torch.tensor(regular_indices, device=device)
        motion_indices = torch.empty(mini_batch_size, dtype=torch.long, device=device)
        if parkour_mask.any():
            choice = torch.randint(len(self._condition_parkour_indices), (int(parkour_mask.sum()),), device=device)
            motion_indices[parkour_mask] = parkour_choices[choice]
        if (~parkour_mask).any():
            choice = torch.randint(len(regular_indices), (int((~parkour_mask).sum()),), device=device)
            motion_indices[~parkour_mask] = regular_choices[choice]

        frame_indices = torch.empty(mini_batch_size, dtype=torch.long, device=device)
        for motion_idx in torch.unique(motion_indices).tolist():
            rows = torch.nonzero(motion_indices == motion_idx, as_tuple=False).flatten()
            frame_indices[rows] = torch.randint(
                self._body_pos_b_list[motion_idx].shape[0],
                (rows.numel(),),
                device=device,
            )
        next_frame_indices = torch.minimum(
            frame_indices + 1,
            torch.tensor(
                [self._body_pos_b_list[idx].shape[0] - 1 for idx in motion_indices.tolist()],
                device=device,
            ),
        )
        state = self._flatten_motion_rows(motion_indices, frame_indices)
        next_state = self._flatten_motion_rows(motion_indices, next_frame_indices)
        condition_column = conditions.to(dtype=state.dtype).unsqueeze(-1)
        if self._condition_dim > 1:
            condition_column = condition_column.expand(-1, self._condition_dim)
        return torch.cat((state, condition_column), dim=-1), torch.cat(
            (next_state, condition_column), dim=-1
        )

    @property
    def observation_dim(self) -> int:
        return self.base_observation_dim + self._condition_dim

    @property
    def base_observation_dim(self) -> int:
        num_bodies = self._num_bodies
        obs_dim = (3 + 6 + 3 + 3) * num_bodies  # pos, mat[:,:2], lin_vel, ang_vel
        return obs_dim

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        num_motions = len(self._body_pos_b_list)

        if self._condition_dim:
            for _ in range(num_mini_batch):
                yield self._conditioned_batch(mini_batch_size)
            return
        
        for batch_idx in range(num_mini_batch):
            # 按顺序循环选择motion文件
            motion_idx = batch_idx % num_motions
            
            # 获取当前motion的数据
            current_body_pos_b = self._body_pos_b_list[motion_idx]
            current_body_ori_b = self._body_ori_b_list[motion_idx]
            current_body_lin_vel_b = self._body_lin_vel_b_list[motion_idx]
            current_body_ang_vel_b = self._body_ang_vel_b_list[motion_idx]
            current_time_step_total = current_body_pos_b.shape[0]
            
            # 从当前motion中随机采样
            idxs = torch.randint(0, current_time_step_total, (mini_batch_size,), device=current_body_pos_b.device)
            idxs = torch.clamp(idxs, max=current_time_step_total - 1)
            
            batch_body_pos_b = current_body_pos_b[idxs]  # (mini_batch_size, num_bodies, 3)
            batch_body_ori_b = current_body_ori_b[idxs]  # (mini_batch_size, num_bodies, 6)
            batch_body_lin_vel_b = current_body_lin_vel_b[idxs]  # (mini_batch_size, num_bodies, 3)
            batch_body_ang_vel_b = current_body_ang_vel_b[idxs]  # (mini_batch_size, num_bodies, 3)
            s = torch.cat(
                [
                    batch_body_pos_b.reshape(mini_batch_size, -1),
                    batch_body_ori_b.reshape(mini_batch_size, -1),
                    batch_body_lin_vel_b.reshape(mini_batch_size, -1),
                    batch_body_ang_vel_b.reshape(mini_batch_size, -1),
                ],
                dim=-1,
            )  # (mini_batch_size, obs_dim)

            next_idxs = (idxs + 1)
            next_idxs = torch.clamp(next_idxs, max=current_time_step_total - 1)
            batch_next_body_pos_b = current_body_pos_b[next_idxs]  # (mini_batch_size, num_bodies, 3)
            batch_next_body_ori_b = current_body_ori_b[next_idxs]  # (mini_batch_size, num_bodies, 6)
            batch_next_body_lin_vel_b = current_body_lin_vel_b[next_idxs]  # (mini_batch_size, num_bodies, 3)
            batch_next_body_ang_vel_b = current_body_ang_vel_b[next_idxs]  # (mini_batch_size, num_bodies, 3)
            s_next = torch.cat(
                [
                    batch_next_body_pos_b.reshape(mini_batch_size, -1),
                    batch_next_body_ori_b.reshape(mini_batch_size, -1),
                    batch_next_body_lin_vel_b.reshape(mini_batch_size, -1),
                    batch_next_body_ang_vel_b.reshape(mini_batch_size, -1),
                ],
                dim=-1,
            )  # (mini_batch_size, obs_dim)
            yield s, s_next

