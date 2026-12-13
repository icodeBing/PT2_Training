from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from src.tasks.amp_loco.ampmotion_loader import MotionLoader
from src.tasks.amp_loco.mdp.terminations import DelayedTerminationManager

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

_FIXED_FRAME_CACHE: dict[tuple[str, str, int], dict[str, torch.Tensor | tuple[str, ...] | int]] = {}


def _load_fixed_motion_frame(
    motion_file: str,
    device: torch.device | str,
    frame_index: int | None,
) -> dict[str, torch.Tensor | tuple[str, ...] | int]:
    cache_key = (str(Path(motion_file).resolve()), str(device), -1 if frame_index is None else frame_index)
    cached = _FIXED_FRAME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    data = np.load(motion_file)
    num_frames = int(data["joint_pos"].shape[0])
    if frame_index is None:
        root_lin_vel = data["body_lin_vel_w"][:, 0, :]
        root_ang_vel = data["body_ang_vel_w"][:, 0, :]
        joint_vel = data["joint_vel"]
        score = (
            np.linalg.norm(root_lin_vel, axis=1)
            + np.linalg.norm(root_ang_vel, axis=1)
            + np.linalg.norm(joint_vel, axis=1)
        )
        frame_index = int(np.argmin(score))
    if frame_index < 0 or frame_index >= num_frames:
        raise ValueError(
            f"frame_index {frame_index} is out of range for {motion_file} "
            f"with {num_frames} frames."
        )

    frame = {
        "frame_index": frame_index,
        "root_pos": torch.tensor(data["body_pos_w"][frame_index, 0, :], dtype=torch.float32, device=device),
        "root_quat": torch.tensor(data["body_quat_w"][frame_index, 0, :], dtype=torch.float32, device=device),
        "root_lin_vel": torch.tensor(data["body_lin_vel_w"][frame_index, 0, :], dtype=torch.float32, device=device),
        "root_ang_vel": torch.tensor(data["body_ang_vel_w"][frame_index, 0, :], dtype=torch.float32, device=device),
        "joint_pos": torch.tensor(data["joint_pos"][frame_index], dtype=torch.float32, device=device),
        "joint_vel": torch.tensor(data["joint_vel"][frame_index], dtype=torch.float32, device=device),
        "joint_names": tuple(str(name) for name in data["joint_names"].tolist())
        if "joint_names" in data
        else (),
    }
    _FIXED_FRAME_CACHE[cache_key] = frame
    print(
        f"[FixedFrameReset] Loaded {Path(motion_file).name} frame {frame_index} "
        "for deterministic play reset."
    )
    return frame


def _motion_joint_state_in_asset_order(
    frame: dict[str, torch.Tensor | tuple[str, ...] | int],
    asset: Entity,
) -> tuple[torch.Tensor, torch.Tensor]:
    joint_pos = frame["joint_pos"]
    joint_vel = frame["joint_vel"]
    joint_names = frame["joint_names"]
    assert isinstance(joint_pos, torch.Tensor)
    assert isinstance(joint_vel, torch.Tensor)
    assert isinstance(joint_names, tuple)

    if joint_names:
        name_to_index = {name: i for i, name in enumerate(joint_names)}
        missing = [name for name in asset.joint_names if name not in name_to_index]
        if missing:
            raise ValueError(
                f"Motion frame is missing joints required by asset '{asset.name}': "
                f"{missing}"
            )
        order = torch.tensor(
            [name_to_index[name] for name in asset.joint_names],
            device=joint_pos.device,
            dtype=torch.long,
        )
        joint_pos = joint_pos.index_select(0, order)
        joint_vel = joint_vel.index_select(0, order)

    return joint_pos, joint_vel


class MotionResetManager:
    """Manages motion frame data and delayed-reset logic for AMP environments."""

    _instance: MotionResetManager | None = None

    def __init__(self) -> None:
        self.walk_run_frames: dict[str, dict[str, torch.Tensor | tuple[str, ...]]] = {}
        self.recovery_frames: dict[str, dict[str, torch.Tensor | tuple[str, ...]]] = {}
        self.motion_data: dict[str, list[dict]] = {}
        self.named_frames: dict[tuple[str, tuple[str, ...]], dict[str, torch.Tensor | tuple[str, ...]]] = {}
        self.motion_file_frames: dict[
            tuple[str, ...], dict[str, torch.Tensor | tuple[str, ...]]
        ] = {}

    @classmethod
    def get(cls) -> MotionResetManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init(
        self,
        env: ManagerBasedRlEnv,
        motion_dir: str,
        recovery_dir: str | None = None,
    ) -> None:
        if motion_dir in self.walk_run_frames:
            return

        loader = MotionLoader(
            motion_dir=motion_dir,
            tgt_body_indexes=[],
            tgt_anchor_indexes=0,
            feet_indexes=0,
            device=str(env.device),
            recovery_dir=recovery_dir,
        )

        self.motion_data[motion_dir] = loader.motion_data
        self.walk_run_frames[motion_dir] = self._concat_frames(loader.motion_data)
        motion_count = self.walk_run_frames[motion_dir]["root_pos"].shape[0]
        print(f"[MotionResetManager] Loaded {len(loader.motion_data)} clips, {motion_count} frames from {motion_dir}")

        if loader.motion_data_recovery:
            self.recovery_frames[motion_dir] = self._concat_frames(loader.motion_data_recovery)
            recovery_count = self.recovery_frames[motion_dir]["root_pos"].shape[0]
            print(f"[MotionResetManager] Loaded {len(loader.motion_data_recovery)} recovery clips, {recovery_count} frames from {recovery_dir}")

    def init_motion_files(
        self,
        env: ManagerBasedRlEnv,
        motion_files: tuple[str, ...] | list[str],
        fallback_motion_dir: str | None = None,
    ) -> tuple[str, ...]:
        """Load an explicit motion-file subset and return its cache key.

        ``MotionLoader`` works on directories, while some targeted reset
        curricula intentionally use only a small set of files.  Loading each
        file through its parent directory preserves the existing motion
        metadata conversion and lets the reset manager reuse the same frame
        writer as the regular AMP reset path.
        """
        resolved_files = self._resolve_motion_files(motion_files, fallback_motion_dir)
        cache_key = tuple(resolved_files)
        if cache_key in self.motion_file_frames:
            return cache_key

        motions_by_dir: dict[str, list[dict]] = {}
        selected_motions: list[dict] = []
        for motion_file in resolved_files:
            parent = str(Path(motion_file).parent)
            motions = motions_by_dir.get(parent)
            if motions is None:
                loader = MotionLoader(
                    motion_dir=parent,
                    tgt_body_indexes=[],
                    tgt_anchor_indexes=0,
                    feet_indexes=0,
                    device=str(env.device),
                )
                motions = loader.motion_data
                motions_by_dir[parent] = motions
            motion_name = Path(motion_file).stem
            matching = [motion for motion in motions if motion["motion_name"] == motion_name]
            if not matching:
                raise ValueError(
                    f"Motion file {motion_file} was not found in its parent directory."
                )
            selected_motions.append(matching[0])

        self.motion_file_frames[cache_key] = self._concat_frames(selected_motions)
        frame_count = self.motion_file_frames[cache_key]["root_pos"].shape[0]
        print(
            f"[MotionResetManager] Loaded {len(selected_motions)} targeted clips, "
            f"{frame_count} frames from {', '.join(resolved_files)}"
        )
        return cache_key

    @staticmethod
    def _resolve_motion_files(
        motion_files: tuple[str, ...] | list[str],
        fallback_motion_dir: str | None,
    ) -> tuple[str, ...]:
        if not motion_files:
            raise ValueError("motion_files must contain at least one .npz path.")

        resolved: list[str] = []
        fallback_dir = Path(fallback_motion_dir).expanduser() if fallback_motion_dir else None
        for motion_file in motion_files:
            path = Path(motion_file).expanduser()
            if not path.is_file() and fallback_dir is not None:
                fallback_names = [path.name]
                if path.name.startswith("AMP-mjlab-"):
                    fallback_names.append(path.name.removeprefix("AMP-mjlab-"))
                for fallback_name in fallback_names:
                    fallback_path = fallback_dir / fallback_name
                    if fallback_path.is_file():
                        path = fallback_path
                        break
            if not path.is_file():
                raise FileNotFoundError(
                    f"Targeted motion file does not exist: {motion_file}"
                )
            resolved.append(str(path.resolve()))
        return tuple(resolved)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        motion_dir: str,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        default_pose_reset_ratio: float = 0.0,
        straight_motion_names: tuple[str, ...] = (),
        straight_motion_reset_ratio: float = 0.0,
        standing_motion_names: tuple[str, ...] = (),
        standing_motion_reset_ratio: float = 0.0,
        pure_turn_motion_names: tuple[str, ...] = (),
        pure_turn_motion_reset_ratio: float = 0.0,
        pure_lateral_motion_names: tuple[str, ...] = (),
        pure_lateral_motion_reset_ratio: float = 0.0,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

        if len(env_ids) == 0:
            return

        if default_pose_reset_ratio < 0.0 or default_pose_reset_ratio > 1.0:
            raise ValueError(
                "default_pose_reset_ratio must be in [0, 1], "
                f"got {default_pose_reset_ratio}."
            )
        if straight_motion_reset_ratio < 0.0 or straight_motion_reset_ratio > 1.0:
            raise ValueError(
                "straight_motion_reset_ratio must be in [0, 1], "
                f"got {straight_motion_reset_ratio}."
            )
        if not 0.0 <= pure_turn_motion_reset_ratio <= 1.0:
            raise ValueError("pure_turn_motion_reset_ratio must be in [0, 1].")
        if not 0.0 <= pure_lateral_motion_reset_ratio <= 1.0:
            raise ValueError("pure_lateral_motion_reset_ratio must be in [0, 1].")
        if not 0.0 <= standing_motion_reset_ratio <= 1.0:
            raise ValueError("standing_motion_reset_ratio must be in [0, 1].")
        categorized_ratio = (
            default_pose_reset_ratio
            + standing_motion_reset_ratio
            + pure_turn_motion_reset_ratio
            + pure_lateral_motion_reset_ratio
        )
        if categorized_ratio > 1.0:
            raise ValueError(
                "default, standing, pure turn, and pure lateral reset ratios "
                "must sum to <= 1.0."
            )

        self._clear_force_straight_command(env, env_ids)
        self._clear_force_pure_commands(env, env_ids)
        self._clear_force_standing_command(env, env_ids)

        if default_pose_reset_ratio > 0.0:
            default_pose_mask = torch.rand(len(env_ids), device=env.device) < default_pose_reset_ratio
            default_pose_ids = env_ids[default_pose_mask]
            env_ids = env_ids[~default_pose_mask]

            if len(default_pose_ids) > 0:
                self._write_default_state(env, default_pose_ids, asset_cfg)

            if len(env_ids) == 0:
                return

        # Split into delay envs and normal envs.
        delay_mask = self._get_delay_env_mask(env)
        if delay_mask is not None:
            is_delay = delay_mask[env_ids]
            delay_ids = env_ids[is_delay]
            normal_ids = env_ids[~is_delay]
        else:
            delay_ids = env_ids[:0]  # empty
            normal_ids = env_ids

        # Reset normal envs with walk/run data.
        if len(normal_ids) > 0:
            draw = torch.rand(len(normal_ids), device=env.device)
            remaining_ratio = 1.0 - default_pose_reset_ratio
            standing_cutoff = standing_motion_reset_ratio / remaining_ratio
            turn_cutoff = standing_cutoff + pure_turn_motion_reset_ratio / remaining_ratio
            lateral_cutoff = turn_cutoff + pure_lateral_motion_reset_ratio / remaining_ratio
            standing_mask = draw < standing_cutoff
            turn_mask = (draw >= standing_cutoff) & (draw < turn_cutoff)
            lateral_mask = (
                (draw >= turn_cutoff)
                & (draw < lateral_cutoff)
            )
            straight_mask = (
                (draw >= lateral_cutoff)
                & (torch.rand(len(normal_ids), device=env.device) < straight_motion_reset_ratio)
            )
            special_mask = standing_mask | turn_mask | lateral_mask | straight_mask
            other_ids = normal_ids[~special_mask]
            if standing_mask.any():
                standing_ids = normal_ids[standing_mask]
                frames = self._get_named_frames(motion_dir, tuple(standing_motion_names))
                self._write_reset_state(env, standing_ids, frames, asset_cfg)
                self._set_force_standing_command(env, standing_ids)
            if turn_mask.any():
                turn_ids = normal_ids[turn_mask]
                frames = self._get_named_frames(motion_dir, tuple(pure_turn_motion_names))
                self._write_reset_state(env, turn_ids, frames, asset_cfg)
                self._set_force_pure_turn_command(env, turn_ids)
            if lateral_mask.any():
                lateral_ids = normal_ids[lateral_mask]
                frames = self._get_named_frames(motion_dir, tuple(pure_lateral_motion_names))
                self._write_reset_state(env, lateral_ids, frames, asset_cfg)
                self._set_force_pure_lateral_command(env, lateral_ids)
            if straight_mask.any():
                straight_ids = normal_ids[straight_mask]
                frames = self._get_named_frames(motion_dir, tuple(straight_motion_names))
                self._write_reset_state(env, straight_ids, frames, asset_cfg)
                self._set_force_straight_command(env, straight_ids)
            if len(other_ids) > 0:
                excluded_names = tuple(
                    dict.fromkeys(
                        (*standing_motion_names, *pure_turn_motion_names, *pure_lateral_motion_names)
                    )
                )
                other_motion_names = tuple(
                    motion["motion_name"]
                    for motion in self.motion_data[motion_dir]
                    if motion["motion_name"] not in excluded_names
                )
                frames = self._get_named_frames(motion_dir, other_motion_names)
                self._write_reset_state(env, other_ids, frames, asset_cfg)

        # Reset delay envs with recovery data (fallback to walk/run if unavailable).
        if len(delay_ids) > 0:
            recovery = self.recovery_frames.get(motion_dir)
            frames = recovery if recovery is not None else self.walk_run_frames[motion_dir]
            self._write_reset_state(env, delay_ids, frames, asset_cfg)

    def reset_startup_forward(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | slice | None,
        motion_files: tuple[str, ...] | list[str],
        env_ratio: float,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        fallback_motion_dir: str | None = None,
    ) -> None:
        """Reset a fraction of environments from targeted forward clips.

        The selected environments are marked for the command term, which then
        holds a pure-x startup command for the complete episode.  Frame
        selection is uniform over all frames in the requested clips, so reset
        can begin in the middle of either trajectory.
        """
        if not 0.0 <= env_ratio <= 1.0:
            raise ValueError(f"env_ratio must be in [0, 1], got {env_ratio}.")
        if env_ids is None or isinstance(env_ids, slice):
            target_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        else:
            target_ids = env_ids.to(device=env.device, dtype=torch.long)
        if len(target_ids) == 0:
            return

        startup_mask = getattr(env, "_force_startup_forward_command_env_mask", None)
        if not isinstance(startup_mask, torch.Tensor) or startup_mask.shape != (env.num_envs,):
            startup_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            env._force_startup_forward_command_env_mask = startup_mask
        startup_mask[target_ids] = False

        selected = torch.rand(len(target_ids), device=env.device) < env_ratio
        selected_ids = target_ids[selected]
        if len(selected_ids) == 0:
            return

        cache_key = self.init_motion_files(
            env,
            motion_files=motion_files,
            fallback_motion_dir=fallback_motion_dir,
        )
        self._write_reset_state(
            env,
            selected_ids,
            self.motion_file_frames[cache_key],
            asset_cfg,
        )
        startup_mask[selected_ids] = True

    def _clear_force_straight_command(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
    ) -> None:
        mask = getattr(env, "_force_straight_command_env_mask", None)
        if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
            mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            setattr(env, "_force_straight_command_env_mask", mask)
        mask[env_ids] = False

    def _set_force_straight_command(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
    ) -> None:
        mask = getattr(env, "_force_straight_command_env_mask", None)
        if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
            mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            setattr(env, "_force_straight_command_env_mask", mask)
        mask[env_ids] = True

    def _clear_force_pure_commands(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
    ) -> None:
        for attr in (
            "_force_pure_turn_command_env_mask",
            "_force_pure_lateral_command_env_mask",
        ):
            mask = getattr(env, attr, None)
            if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
                mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                setattr(env, attr, mask)
            mask[env_ids] = False

    def _clear_force_standing_command(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
    ) -> None:
        mask = getattr(env, "_force_standing_command_env_mask", None)
        if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
            mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            setattr(env, "_force_standing_command_env_mask", mask)
        mask[env_ids] = False

    def _set_force_standing_command(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
    ) -> None:
        mask = getattr(env, "_force_standing_command_env_mask", None)
        if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
            mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            setattr(env, "_force_standing_command_env_mask", mask)
        mask[env_ids] = True

    def _set_force_pure_turn_command(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
    ) -> None:
        mask = getattr(env, "_force_pure_turn_command_env_mask", None)
        if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
            mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            setattr(env, "_force_pure_turn_command_env_mask", mask)
        mask[env_ids] = True

    def _set_force_pure_lateral_command(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
    ) -> None:
        mask = getattr(env, "_force_pure_lateral_command_env_mask", None)
        if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
            mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            setattr(env, "_force_pure_lateral_command_env_mask", mask)
        mask[env_ids] = True

    def _get_named_frames(
        self,
        motion_dir: str,
        motion_names: tuple[str, ...],
    ) -> dict[str, torch.Tensor | tuple[str, ...]]:
        cache_key = (motion_dir, motion_names)
        cached = self.named_frames.get(cache_key)
        if cached is not None:
            return cached

        available = self.motion_data[motion_dir]
        selected = [motion for motion in available if motion["motion_name"] in motion_names]
        if not selected:
            available_names = ", ".join(motion["motion_name"] for motion in available)
            raise ValueError(
                f"No requested motion names {motion_names} found in {motion_dir}. "
                f"Available motions: {available_names}"
            )
        frames = self._concat_frames(selected)
        self.named_frames[cache_key] = frames
        frame_count = frames["root_pos"].shape[0]
        print(
            f"[MotionResetManager] Cached {frame_count} frames for motions "
            f"{motion_names} from {motion_dir}"
        )
        return frames

    def _get_delay_env_mask(self, env: ManagerBasedRlEnv) -> torch.Tensor | None:
        """Get delay env mask from DelayedTerminationManager if installed."""
        tm = env.termination_manager
        if isinstance(tm, DelayedTerminationManager):
            return tm._delay_env_mask
        return None

    def _write_reset_state(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        frames: dict[str, torch.Tensor | tuple[str, ...]],
        asset_cfg: SceneEntityCfg,
    ) -> None:
        total_frames = frames["root_pos"].shape[0]
        num_reset = len(env_ids)
        idx = torch.randint(0, total_frames, (num_reset,), device=env.device)

        asset: Entity = env.scene[asset_cfg.name]

        # --- Root pose ---
        root_pos = frames["root_pos"][idx]
        root_quat = frames["root_quat"][idx]
        positions = env.scene.env_origins[env_ids].clone()
        positions[:, 2] = root_pos[:, 2]

        root_pose = torch.cat([positions, root_quat], dim=-1)
        asset.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)

        # --- Root velocity ---
        root_vel = torch.cat([frames["root_lin_vel"][idx], frames["root_ang_vel"][idx]], dim=-1)
        asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

        # --- Joint state ---
        joint_pos = frames["joint_pos"][idx]
        joint_vel = frames["joint_vel"][idx]
        joint_names = frames.get("joint_names", ())
        if joint_names:
            name_to_index = {name: i for i, name in enumerate(joint_names)}
            missing = [name for name in asset.joint_names if name not in name_to_index]
            if missing:
                raise ValueError(
                    f"Motion data is missing joints required by asset '{asset.name}': "
                    f"{missing}"
                )
            order = torch.tensor(
                [name_to_index[name] for name in asset.joint_names],
                device=joint_pos.device,
                dtype=torch.long,
            )
            joint_pos = joint_pos.index_select(1, order)
            joint_vel = joint_vel.index_select(1, order)

        soft_joint_pos_limits = asset.data.soft_joint_pos_limits
        assert soft_joint_pos_limits is not None
        joint_pos_limits = soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
        joint_pos_clamped = joint_pos[:, asset_cfg.joint_ids].clamp_(
            joint_pos_limits[..., 0], joint_pos_limits[..., 1]
        )

        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, list):
            joint_ids = torch.tensor(joint_ids, device=env.device)

        asset.write_joint_state_to_sim(
            joint_pos_clamped,
            joint_vel[:, asset_cfg.joint_ids],
            env_ids=env_ids,
            joint_ids=joint_ids,
        )

    def _write_default_state(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg,
    ) -> None:
        asset: Entity = env.scene[asset_cfg.name]

        root_state = asset.data.default_root_state[env_ids].clone()
        root_state[:, :3] += env.scene.env_origins[env_ids]
        asset.write_root_link_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        asset.write_root_link_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)

        default_joint_pos = asset.data.default_joint_pos
        default_joint_vel = asset.data.default_joint_vel
        assert default_joint_pos is not None
        assert default_joint_vel is not None

        joint_pos = default_joint_pos[env_ids][:, asset_cfg.joint_ids].clone()
        joint_vel = default_joint_vel[env_ids][:, asset_cfg.joint_ids].clone()

        soft_joint_pos_limits = asset.data.soft_joint_pos_limits
        assert soft_joint_pos_limits is not None
        joint_pos_limits = soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
        joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, list):
            joint_ids = torch.tensor(joint_ids, device=env.device)

        asset.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            env_ids=env_ids,
            joint_ids=joint_ids,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _concat_frames(motions: list[dict]) -> dict[str, torch.Tensor | tuple[str, ...]]:
        root_pos_list = []
        root_quat_list = []
        root_lin_vel_list = []
        root_ang_vel_list = []
        joint_pos_list = []
        joint_vel_list = []
        joint_names: tuple[str, ...] = ()
        for motion in motions:
            root_pos_list.append(motion["body_pos_w"][:, 0, :])
            root_quat_list.append(motion["body_quat_w"][:, 0, :])
            root_lin_vel_list.append(motion["body_lin_vel_w"][:, 0, :])
            root_ang_vel_list.append(motion["body_ang_vel_w"][:, 0, :])
            joint_pos_list.append(motion["dof_pos"])
            joint_vel_list.append(motion["dof_vel"])
            motion_joint_names = tuple(motion.get("joint_names", ()))
            if motion_joint_names:
                if joint_names and motion_joint_names != joint_names:
                    raise ValueError("All motion files in a directory must use the same joint_names order.")
                joint_names = motion_joint_names
        return {
            "root_pos": torch.cat(root_pos_list, dim=0),
            "root_quat": torch.cat(root_quat_list, dim=0),
            "root_lin_vel": torch.cat(root_lin_vel_list, dim=0),
            "root_ang_vel": torch.cat(root_ang_vel_list, dim=0),
            "joint_pos": torch.cat(joint_pos_list, dim=0),
            "joint_vel": torch.cat(joint_vel_list, dim=0),
            "joint_names": joint_names,
        }


# ------------------------------------------------------------------
# Event callback wrappers (thin delegates to singleton)
# ------------------------------------------------------------------

def init_motion_loader(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_dir: str,
    recovery_dir: str | None = None,
    delay_reset_env_ratio: float = 0.0,
    max_delay_steps: int = 0,
) -> None:
    """Startup event: load motion data and optionally install delayed termination."""
    MotionResetManager.get().init(
        env=env,
        motion_dir=motion_dir,
        recovery_dir=recovery_dir,
    )

    # Install DelayedTerminationManager if requested.
    num_delay = int(env.num_envs * delay_reset_env_ratio)
    if num_delay > 0 and max_delay_steps > 0:
        delay_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        delay_indices = torch.randperm(env.num_envs, device=env.device)[:num_delay]
        delay_mask[delay_indices] = True
        env.termination_manager = DelayedTerminationManager(
            base=env.termination_manager,
            delay_env_mask=delay_mask,
            max_delay_steps=max_delay_steps,
        )
        print(
            "[init_motion_loader] DelayedTerminationManager installed: "
            f"{num_delay}/{env.num_envs} envs, max_delay_steps={max_delay_steps}"
        )


def init_motion_file_loader(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_files: tuple[str, ...] | list[str],
    fallback_motion_dir: str | None = None,
) -> None:
    """Startup event for loading a targeted subset of motion files."""
    del env_ids
    MotionResetManager.get().init_motion_files(
        env,
        motion_files=motion_files,
        fallback_motion_dir=fallback_motion_dir,
    )


def init_delayed_reset(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    delay_reset_env_ratio: float = 0.0,
    max_delay_steps: int = 0,
    immediate_termination_terms: tuple[str, ...] = (),
) -> None:
    """Install delayed termination without requiring a motion-loader event.

    ``mobo_actor_new`` uses ordinary default-pose resets, so it cannot reuse
    ``init_motion_loader`` just to install the delayed termination manager.
    This small startup event keeps that concern independent from reset pose
    selection.
    """
    del env_ids
    if not 0.0 <= delay_reset_env_ratio <= 1.0:
        raise ValueError("delay_reset_env_ratio must be in [0, 1].")
    if max_delay_steps <= 0 or delay_reset_env_ratio <= 0.0:
        # Keep the manager available for a runtime delay source such as the
        # airborne event, even when the fixed fallen subset is empty.
        if max_delay_steps > 0:
            empty_mask = torch.zeros(
                env.num_envs, dtype=torch.bool, device=env.device
            )
            env.termination_manager = DelayedTerminationManager(
                base=env.termination_manager,
                delay_env_mask=empty_mask,
                max_delay_steps=max_delay_steps,
                immediate_termination_terms=immediate_termination_terms,
            )
        env._delay_reward_mask = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        return

    num_delay = int(env.num_envs * delay_reset_env_ratio)
    delay_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if num_delay > 0:
        delay_indices = torch.randperm(env.num_envs, device=env.device)[:num_delay]
        delay_mask[delay_indices] = True
    env.termination_manager = DelayedTerminationManager(
        base=env.termination_manager,
        delay_env_mask=delay_mask,
        max_delay_steps=max_delay_steps,
        immediate_termination_terms=immediate_termination_terms,
    )
    env._delay_reward_mask = torch.zeros_like(delay_mask)
    print(
        "[init_delayed_reset] DelayedTerminationManager installed: "
        f"{num_delay}/{env.num_envs} envs, max_delay_steps={max_delay_steps}"
    )


class apply_vertical_lift:
    """Periodically lift a fixed subset of robots with a vertical force.

    The force is applied to ``waist_yaw_Link`` in world coordinates.  While it
    is active, the event exposes a runtime delay mask consumed by termination
    and reward managers.  This means the robot can be airborne without being
    reset immediately, while locomotion/contact rewards are disabled.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self._env = env
        self._asset_cfg = cfg.params["asset_cfg"]
        self._asset = env.scene[self._asset_cfg.name]
        body_ids = self._asset_cfg.body_ids
        if isinstance(body_ids, list):
            self._body_ids = body_ids
        else:
            self._body_ids = [body_ids]
        self._env_ratio = float(cfg.params.get("env_ratio", 0.25))
        self._force_range = tuple(cfg.params.get("force_range", (180.0, 260.0)))
        self._duration_s = tuple(cfg.params.get("duration_s", (0.8, 1.5)))
        self._cooldown_s = tuple(cfg.params.get("cooldown_s", (3.0, 6.0)))
        self._step_dt = env.step_dt
        self._active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._selected: torch.Tensor | None = None
        self._steps_remaining = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._cooldown_remaining = self._sample(self._cooldown_s, env.num_envs)

    def _sample(self, bounds: tuple[float, float], count: int) -> torch.Tensor:
        low, high = bounds
        return torch.rand(count, device=self._active.device) * (high - low) + low

    def _select_envs(self, env: ManagerBasedRlEnv) -> None:
        if self._selected is not None:
            return
        if not 0.0 <= self._env_ratio <= 1.0:
            raise ValueError("airborne env_ratio must be in [0, 1].")
        selected = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        fixed_delay = getattr(env.termination_manager, "_delay_env_mask", None)
        available = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        if isinstance(fixed_delay, torch.Tensor):
            available &= ~fixed_delay
        num_lift = min(int(env.num_envs * self._env_ratio), int(available.sum().item()))
        if num_lift > 0:
            candidates = available.nonzero(as_tuple=False).squeeze(-1)
            selected[candidates[torch.randperm(len(candidates), device=env.device)[:num_lift]]] = True
        self._selected = selected
        env._airborne_env_mask = selected

    def _set_runtime_mask(self, env: ManagerBasedRlEnv) -> None:
        runtime_mask = self._active.clone()
        if hasattr(env.termination_manager, "_runtime_delay_env_mask"):
            env.termination_manager._runtime_delay_env_mask = runtime_mask
        env._delay_reward_mask = runtime_mask
        env.extras["airborne_delay_mask"] = runtime_mask

    def _clear_force(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        zeros = torch.zeros(
            (len(env_ids), len(self._body_ids), 3), device=self._active.device
        )
        self._asset.write_external_wrench_to_sim(
            zeros, zeros, env_ids=env_ids, body_ids=self._body_ids
        )

    def finished_this_step(self) -> torch.Tensor:
        """Return lifts due to expire after the just-simulated control step."""
        # The termination pass runs before the step event decrements this timer.
        return self._active & (self._steps_remaining <= 1)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, **kwargs) -> None:
        del env_ids, kwargs
        self._select_envs(env)
        self._steps_remaining[self._active] -= 1
        self._cooldown_remaining -= self._step_dt

        expired = self._active & (self._steps_remaining <= 0)
        if expired.any():
            expired_ids = expired.nonzero(as_tuple=False).squeeze(-1)
            self._clear_force(expired_ids)
            self._active[expired_ids] = False
            self._steps_remaining[expired_ids] = 0
            self._cooldown_remaining[expired_ids] = self._sample(
                self._cooldown_s, len(expired_ids)
            )

        eligible = self._selected & ~self._active & (self._cooldown_remaining <= 0.0)
        if eligible.any():
            trigger_ids = eligible.nonzero(as_tuple=False).squeeze(-1)
            force = torch.zeros(
                (len(trigger_ids), len(self._body_ids), 3), device=self._active.device
            )
            force[:, :, 2] = self._sample(self._force_range, len(trigger_ids)).unsqueeze(-1)
            torque = torch.zeros_like(force)
            self._asset.write_external_wrench_to_sim(
                force, torque, env_ids=trigger_ids, body_ids=self._body_ids
            )
            self._active[trigger_ids] = True
            duration_s = self._sample(self._duration_s, len(trigger_ids))
            # Quantize once so an exact multiple of step_dt does not drift over time.
            self._steps_remaining[trigger_ids] = (duration_s / self._step_dt).ceil().long()
            self._cooldown_remaining[trigger_ids] = self._sample(
                self._cooldown_s, len(trigger_ids)
            )

        self._set_runtime_mask(env)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self._active.numel(), device=self._active.device)
        else:
            ids = env_ids
        active_ids = ids[self._active[ids]]
        self._clear_force(active_ids)
        self._active[ids] = False
        self._steps_remaining[ids] = 0
        self._cooldown_remaining[ids] = self._sample(self._cooldown_s, len(ids))
        runtime_mask = self._active.clone()
        if hasattr(self._env.termination_manager, "_runtime_delay_env_mask"):
            self._env.termination_manager._runtime_delay_env_mask = runtime_mask
        self._env._delay_reward_mask = runtime_mask


class force_delay_env_falls:
    """Periodically shove the fixed delayed-reset subset hard enough to fall.

    ``DelayedTerminationManager`` only keeps a reset suppressed while its delay
    counter is accumulating, and that counter is cleared as soon as the fall
    termination turns false.  On flat ground the robot can settle into a pose
    that satisfies neither ``bad_orientation`` nor ``bad_base_height`` (for
    example kneeling with the pelvis just above the height threshold), which
    closes the recovery window after one or two steps and leaves the robot
    standing on the ground with the full locomotion reward set.

    This event keeps the delayed-reset window honest: every ``cooldown_s`` it
    applies a strong root-velocity impulse to any fixed delayed-reset env that
    is not already inside a delay window.  The impulse is large enough to
    topple the robot, so the window is not left to chance.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self._env = env
        self._asset = env.scene[cfg.params.get("asset_name", "robot")]
        self._speed_range = tuple(cfg.params.get("speed_range", (2.0, 3.0)))
        self._angular_rate_range = tuple(
            cfg.params.get("angular_rate_range", (-1.5, 1.5))
        )
        self._cooldown_s = tuple(cfg.params.get("cooldown_s", (4.0, 8.0)))
        self._step_dt = env.step_dt
        self._cooldown_remaining = self._sample(self._cooldown_s, env.num_envs)

    def _sample(self, bounds: tuple[float, float], count: int) -> torch.Tensor:
        low, high = bounds
        return torch.rand(count, device=self._env.device) * (high - low) + low

    def _delay_state(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        manager = self._env.termination_manager
        delay_mask = getattr(manager, "_delay_env_mask", None)
        counters = getattr(manager, "_delay_counters", None)
        if not isinstance(delay_mask, torch.Tensor) or not isinstance(
            counters, torch.Tensor
        ):
            return None, None
        return delay_mask, counters

    def __call__(
        self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, **kwargs
    ) -> None:
        del env_ids, kwargs
        delay_mask, counters = self._delay_state()
        if delay_mask is None or counters is None:
            return

        self._cooldown_remaining -= self._step_dt
        eligible = delay_mask & (counters == 0) & (self._cooldown_remaining <= 0.0)
        if not eligible.any():
            return

        trigger_ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        count = len(trigger_ids)
        velocity = self._asset.data.root_link_vel_w[trigger_ids].clone()
        speed = self._sample(self._speed_range, count)
        heading = torch.rand(count, device=env.device) * (2.0 * torch.pi)
        velocity[:, 0] += speed * torch.cos(heading)
        velocity[:, 1] += speed * torch.sin(heading)
        velocity[:, 3] = self._sample(self._angular_rate_range, count)
        velocity[:, 4] = self._sample(self._angular_rate_range, count)
        velocity[:, 5] = self._sample(self._angular_rate_range, count)
        self._asset.write_root_link_velocity_to_sim(velocity, env_ids=trigger_ids)
        self._cooldown_remaining[trigger_ids] = self._sample(self._cooldown_s, count)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(
                self._cooldown_remaining.numel(), device=self._env.device
            )
        else:
            ids = env_ids
        self._cooldown_remaining[ids] = self._sample(self._cooldown_s, len(ids))


class apply_contact_yaw_torque:
    """Apply a configurable random yaw torque to selected contacting feet."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self._env = env
        params = cfg.params
        self._asset_cfg = params["asset_cfg"]
        self._asset = env.scene[self._asset_cfg.name]
        self._sensor_name = params["sensor_name"]
        self._env_ratio = float(params.get("env_ratio", 0.25))
        self._torque_range = tuple(params.get("torque_range", (-2.0, 2.0)))
        self._force_threshold = float(params.get("contact_force_threshold", 1.0))
        self._selected: torch.Tensor | None = None
        self._body_ids = self._asset_cfg.body_ids

    def _select_envs(self, env: ManagerBasedRlEnv) -> None:
        if self._selected is not None:
            return
        if not 0.0 <= self._env_ratio <= 1.0:
            raise ValueError("contact yaw torque env_ratio must be in [0, 1].")
        self._selected = torch.rand(env.num_envs, device=env.device) < self._env_ratio

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, **kwargs) -> None:
        del env_ids, kwargs
        self._select_envs(env)
        sensor = env.scene[self._sensor_name]
        assert sensor.data.found is not None
        contact = sensor.data.found > 0
        if sensor.data.force is not None:
            contact &= torch.linalg.vector_norm(sensor.data.force, dim=-1) > self._force_threshold
        body_count = len(self._body_ids)
        torque = torch.zeros((env.num_envs, body_count, 3), device=env.device)
        low, high = self._torque_range
        sampled = torch.rand((env.num_envs, body_count), device=env.device) * (high - low) + low
        torque[:, :, 2] = sampled * contact.float()
        torque *= self._selected[:, None, None].float()
        forces = torch.zeros_like(torque)
        self._asset.write_external_wrench_to_sim(
            forces, torque, env_ids=None, body_ids=self._body_ids
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        del env_ids
        self._selected = None


def reset_from_motion_data(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_dir: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    default_pose_reset_ratio: float = 0.0,
    straight_motion_names: tuple[str, ...] = (),
    straight_motion_reset_ratio: float = 0.0,
    standing_motion_names: tuple[str, ...] = (),
    standing_motion_reset_ratio: float = 0.0,
    pure_turn_motion_names: tuple[str, ...] = (),
    pure_turn_motion_reset_ratio: float = 0.0,
    pure_lateral_motion_names: tuple[str, ...] = (),
    pure_lateral_motion_reset_ratio: float = 0.0,
) -> None:
    """Reset event: reset envs from random motion frames, with optional default-pose resets."""
    MotionResetManager.get().reset(
        env=env,
        env_ids=env_ids,
        motion_dir=motion_dir,
        asset_cfg=asset_cfg,
        default_pose_reset_ratio=default_pose_reset_ratio,
        straight_motion_names=straight_motion_names,
        straight_motion_reset_ratio=straight_motion_reset_ratio,
        standing_motion_names=standing_motion_names,
        standing_motion_reset_ratio=standing_motion_reset_ratio,
        pure_turn_motion_names=pure_turn_motion_names,
        pure_turn_motion_reset_ratio=pure_turn_motion_reset_ratio,
        pure_lateral_motion_names=pure_lateral_motion_names,
        pure_lateral_motion_reset_ratio=pure_lateral_motion_reset_ratio,
    )


def reset_startup_forward_from_motion(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice | None,
    motion_files: tuple[str, ...] | list[str],
    env_ratio: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    fallback_motion_dir: str | None = None,
) -> None:
    """Reset a fixed fraction of environments into targeted forward clips."""
    MotionResetManager.get().reset_startup_forward(
        env=env,
        env_ids=env_ids,
        motion_files=motion_files,
        env_ratio=env_ratio,
        asset_cfg=asset_cfg,
        fallback_motion_dir=fallback_motion_dir,
    )


def reset_to_fixed_motion_frame(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_file: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    frame_index: int | None = None,
    zero_velocity: bool = True,
) -> None:
    """Reset to one deterministic motion frame instead of sampling a trajectory."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    if len(env_ids) == 0:
        return

    frame = _load_fixed_motion_frame(motion_file, env.device, frame_index)
    asset: Entity = env.scene[asset_cfg.name]

    root_pos_frame = frame["root_pos"]
    root_quat_frame = frame["root_quat"]
    assert isinstance(root_pos_frame, torch.Tensor)
    assert isinstance(root_quat_frame, torch.Tensor)

    root_pos = env.scene.env_origins[env_ids].clone()
    root_pos[:, 2] = root_pos_frame[2]
    root_quat = root_quat_frame.reshape(1, 4).expand(len(env_ids), 4)
    asset.write_root_link_pose_to_sim(
        torch.cat([root_pos, root_quat], dim=-1), env_ids=env_ids
    )

    if zero_velocity:
        root_vel = torch.zeros((len(env_ids), 6), device=env.device)
    else:
        root_lin_vel = frame["root_lin_vel"]
        root_ang_vel = frame["root_ang_vel"]
        assert isinstance(root_lin_vel, torch.Tensor)
        assert isinstance(root_ang_vel, torch.Tensor)
        root_vel = torch.cat([root_lin_vel, root_ang_vel], dim=-1).reshape(1, 6)
        root_vel = root_vel.expand(len(env_ids), 6).clone()
    asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

    joint_pos, joint_vel = _motion_joint_state_in_asset_order(frame, asset)
    if zero_velocity:
        joint_vel = torch.zeros_like(joint_vel)

    joint_ids = asset_cfg.joint_ids
    joint_pos = joint_pos[joint_ids].reshape(1, -1).expand(len(env_ids), -1).clone()
    joint_vel = joint_vel[joint_ids].reshape(1, -1).expand(len(env_ids), -1).clone()

    soft_joint_pos_limits = asset.data.soft_joint_pos_limits
    assert soft_joint_pos_limits is not None
    joint_pos_limits = soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
    joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

    if isinstance(joint_ids, list):
        joint_ids = torch.tensor(joint_ids, device=env.device)
    asset.write_joint_state_to_sim(
        joint_pos,
        joint_vel,
        env_ids=env_ids,
        joint_ids=joint_ids,
    )
