"""Height queries against the compiled static terrain, never the robot geometry."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import trimesh
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, yaw_quat

from src.instinct_mj.utils.warp import convert_to_warp_mesh, raycast_mesh
from src.tasks.amp_loco.mdp.rewards import _walk_style_mask

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# X-major ordering: each forward sample contains all left/right Y samples.
HEIGHT_GRID_X = tuple(index / 10.0 for index in range(-8, 9))
HEIGHT_GRID_Y = tuple(index / 10.0 for index in range(-5, 6))
HEIGHT_GRID_REFERENCE_HEIGHT = 0.417


class TerrainHeightQuery:
    """Cache the actual MuJoCo hfield triangles and finite tile/border surfaces."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, device: str):
        terrain_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
        surfaces = []
        for geom_id in np.flatnonzero(model.geom_bodyid == terrain_body):
            geom_type = model.geom_type[geom_id]
            position = data.geom_xpos[geom_id]
            if geom_type == mujoco.mjtGeom.mjGEOM_HFIELD:
                field = int(model.geom_dataid[geom_id])
                rows, cols = (
                    int(model.hfield_nrow[field]),
                    int(model.hfield_ncol[field]),
                )
                start = int(model.hfield_adr[field])
                half_x, half_y, elevation = model.hfield_size[field, :3]
                xx, yy = np.meshgrid(
                    np.linspace(-half_x, half_x, cols),
                    np.linspace(-half_y, half_y, rows),
                )
                zz = model.hfield_data[start : start + rows * cols].reshape(rows, cols)
                vertices = np.stack((xx, yy, zz * elevation), axis=-1).reshape(-1, 3)
                indices = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
                # Match MuJoCo's cell diagonal (verified against mj_ray).
                faces = np.concatenate(
                    (
                        np.stack((indices, indices + cols + 1, indices + 1), axis=1),
                        np.stack((indices, indices + cols, indices + cols + 1), axis=1),
                    )
                )
            elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                half_x, half_y, half_z = model.geom_size[geom_id]
                vertices = np.array(
                    [
                        (-half_x, -half_y, half_z),
                        (half_x, -half_y, half_z),
                        (-half_x, half_y, half_z),
                        (half_x, half_y, half_z),
                    ]
                )
                faces = np.array(((0, 1, 2), (1, 3, 2)))
            else:
                continue
            vertices = vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + position
            surfaces.append(
                trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            )
        if not surfaces:
            raise ValueError("PT2_gait_rough requires generated hfield/box terrain")
        surface = trimesh.util.concatenate(surfaces)
        self.mesh = convert_to_warp_mesh(surface.vertices, surface.faces, device=device)
        self.ray_height = float(surface.vertices[:, 2].max()) + 1.0
        self.max_distance = self.ray_height - float(surface.vertices[:, 2].min()) + 1.0

    def _raycast(self, positions: torch.Tensor, *, return_normal: bool = False):
        starts = positions.reshape(-1, 1, 3).clone()
        # Cast from above all terrain, including when the root is already below it.
        starts[..., 2] = self.ray_height
        directions = torch.zeros_like(starts)
        directions[..., 2] = -1.0
        return raycast_mesh(
            starts, directions, self.mesh, self.max_distance,
            return_normal=return_normal,
        )

    def __call__(self, positions: torch.Tensor) -> torch.Tensor:
        hits, _, _, _ = self._raycast(positions)
        return hits[..., 2].reshape(positions.shape[:-1])

    def normals(self, positions: torch.Tensor) -> torch.Tensor:
        """Upward unit normals of the terrain triangles directly below XY.

        Missing/vertical surfaces return NaN so callers can exclude them rather
        than inventing a horizontal ground target. Robot geoms are absent from
        the static mesh, including when a foot is above or below the surface.
        """
        _, _, normals, _ = self._raycast(positions, return_normal=True)
        normals = normals.reshape(positions.shape)
        valid = torch.isfinite(normals).all(dim=-1, keepdim=True)
        normals = torch.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
        length = torch.linalg.vector_norm(normals, dim=-1, keepdim=True)
        normals = normals / length.clamp_min(1e-8)
        # Heightfield mesh winding can face down; its support surface faces up.
        normals = torch.where(normals[..., 2:3] < 0.0, -normals, normals)
        valid &= (length > 1e-8) & (normals[..., 2:3] > 1e-6)
        return torch.where(valid, normals, torch.full_like(normals, torch.nan))


def init_terrain_height_query(env, env_ids=None) -> None:
    if hasattr(env, "_pt2_gait_rough_height_query"):
        return
    env._pt2_gait_rough_height_query = TerrainHeightQuery(
        env.sim.mj_model, env.sim.mj_data, device=env.device
    )


def terrain_height(env, positions: torch.Tensor) -> torch.Tensor:
    # ObservationManager probes term shapes before startup events run.
    # Build the same static terrain cache on first use, then reuse it at startup.
    init_terrain_height_query(env)
    return env._pt2_gait_rough_height_query(positions)


def terrain_normal(env, positions: torch.Tensor) -> torch.Tensor:
    """Local terrain normals under each supplied world position."""
    init_terrain_height_query(env)
    return env._pt2_gait_rough_height_query.normals(positions)


def local_terrain_height_grid(
    env,
    x_points: tuple[float, ...] = HEIGHT_GRID_X,
    y_points: tuple[float, ...] = HEIGHT_GRID_Y,
    reference_height: float = HEIGHT_GRID_REFERENCE_HEIGHT,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terrain-only heights below a yaw-aligned grid around the robot root.

    Return ``root_z - ground_z - reference_height`` in metres, flattened in
    X-major/Y-minor order. On level ground at nominal standing height this is
    zero. Clipping bounds steep drops and missed terrain rays to finite values.
    """
    asset = env.scene[asset_cfg.name]
    position = asset.data.root_link_pos_w
    key = (tuple(x_points), tuple(y_points))
    cache = getattr(env, "_pt2_gait_rough_grid_points", None)
    if cache is None:
        cache = env._pt2_gait_rough_grid_points = {}
    if key not in cache:
        x, y = torch.meshgrid(
            position.new_tensor(x_points), position.new_tensor(y_points),
            indexing="ij",
        )
        cache[key] = torch.stack((x, y, torch.zeros_like(x)), dim=-1).reshape(-1, 3)
    points = cache[key].unsqueeze(0).expand(position.shape[0], -1, -1)
    heading = yaw_quat(asset.data.root_link_quat_w)
    heading = heading.unsqueeze(1).expand(-1, points.shape[1], -1)
    samples = quat_apply(heading, points) + position.unsqueeze(1)
    height = position[:, 2:3] - terrain_height(env, samples) - reference_height
    return torch.where(torch.isfinite(height), height.clamp(-1.0, 1.0), 1.0)


def reset_root_height_on_terrain(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Place both default and motion resets above the surface at their new XY."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    # Derived xpos still describes the previous episode until sim.forward().
    pose = env.sim.data.qpos[env_ids][:, asset.indexing.free_joint_q_adr].clone()
    ground = terrain_height(env, pose[:, :3])
    if not torch.isfinite(ground).all():
        raise RuntimeError("PT2_gait_rough reset position is outside the terrain")
    reference = env.scene.env_origins[env_ids, 2].clone()
    startup_mask = getattr(env, "_force_startup_forward_command_env_mask", None)
    if isinstance(startup_mask, torch.Tensor):
        # MotionResetManager writes motion Z absolutely; uniform reset adds origin Z.
        reference[startup_mask[env_ids]] = 0.0
    pose[:, 2] += ground - reference
    asset.write_root_link_pose_to_sim(pose, env_ids=env_ids)


def root_height_below_terrain_minimum(
    env,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    position = env.scene[asset_cfg.name].data.root_link_pos_w
    ground = terrain_height(env, position)
    return (position[:, 2] - ground < minimum_height) | ~torch.isfinite(ground)


def walk_swing_foot_clearance_terrain(
    env,
    sensor_name: str,
    feet_cfg: SceneEntityCfg,
    contact_height: float,
    target_clearance: float,
    minimum_air_time: float = 0.16,
    maximum_air_time: float = 0.36,
    minimum_support_time: float = 0.04,
    command_name: str = "twist",
    minimum_command: float = 0.1,
    maximum_forward_speed: float = 0.8,
    include_turning: bool = True,
) -> torch.Tensor:
    """Preserve the gait clearance cost, subtracting ground under each foot."""
    if target_clearance <= 0 or maximum_air_time <= minimum_air_time:
        raise ValueError("Invalid swing clearance or air-time range")
    asset = env.scene[feet_cfg.name]
    feet = asset.data.body_link_pos_w[:, feet_cfg.body_ids]
    ground = terrain_height(env, feet)
    height = feet[..., 2] - torch.where(torch.isfinite(ground), ground, 0.0)
    deficit = torch.clamp(
        torch.relu(target_clearance - (height - contact_height)) / target_clearance,
        max=1.0,
    )
    contact = env.scene[sensor_name].data
    swing = (contact.current_air_time > minimum_air_time) & (
        contact.current_air_time < maximum_air_time
    )
    supported = swing & (
        torch.flip(contact.current_contact_time, dims=(1,)) > minimum_support_time
    )
    gait = _walk_style_mask(
        env, command_name, minimum_command, maximum_forward_speed, include_turning
    )
    return (deficit.square() * supported.float()).mean(dim=1) * gait.float()
