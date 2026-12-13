"""Environment configuration for the independent ``PT2_stair_v1`` task."""

from __future__ import annotations

from copy import deepcopy

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .pt2_stairs.env_cfgs import pt2_stairs_env_cfg
from src.instinct_mj.terrains.height_field import PerlinDiscreteObstaclesTerrainCfg

from .constants import PT2_STAIR_V1_TERRAIN_PROPORTIONS
from mjlab.envs.mdp.rewards import action_acc_l2

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def forward_velocity_slack(
    env: ManagerBasedRlEnv,
    command_name: str = "base_velocity",
    minimum_command: float = 0.1,
    minimum_ratio: float = 0.3,
    maximum_ratio: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward forward speeds in [0.3, 1.5] times the positive command speed."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 0]
    actual = asset.data.root_link_lin_vel_b[:, 0]
    active = command > minimum_command
    safe_command = torch.where(active, command, torch.ones_like(command))
    ratio = actual / safe_command
    return (active & (ratio >= minimum_ratio) & (ratio <= maximum_ratio)).to(
        dtype=actual.dtype
    )


def _configure_terrains(cfg, *, play: bool) -> None:
    """Replace v1's gap tiles with its low box-obstacle terrain."""
    generator = cfg.scene.terrain.terrain_generator
    gaps = generator.sub_terrains["square_gaps"]
    rough = generator.sub_terrains["perlin_rough"]
    boxes = PerlinDiscreteObstaclesTerrainCfg(
        proportion=PT2_STAIR_V1_TERRAIN_PROPORTIONS["boxes"],
        obstacle_height_mode="fixed",
        obstacle_width_range=(0.35, 0.70),
        obstacle_height_range=(0.05, 0.18),
        num_obstacles=40,
        platform_width=1.5,
        border_width=gaps.border_width,
        horizontal_scale=gaps.horizontal_scale,
        vertical_scale=gaps.vertical_scale,
        perlin_cfg=deepcopy(generator.sub_terrains["pyramid_stairs"].perlin_cfg),
        flat_patch_sampling=deepcopy(rough.flat_patch_sampling),
        wall_prob=[0.0, 0.0, 0.0, 0.0] if play else list(gaps.wall_prob),
        wall_height=gaps.wall_height,
        wall_thickness=gaps.wall_thickness,
    )
    terrains = {**generator.sub_terrains, "boxes": boxes}
    generator.sub_terrains = {
        name: terrains[name] for name in PT2_STAIR_V1_TERRAIN_PROPORTIONS
    }
    for name, proportion in PT2_STAIR_V1_TERRAIN_PROPORTIONS.items():
        generator.sub_terrains[name].proportion = proportion


def pt2_stair_v1_env_cfg(play: bool = False):
    """Clone PT2_stairs and apply the v1-only terrain, command and reward changes."""
    cfg = pt2_stairs_env_cfg(play=play)
    _configure_terrains(cfg, play=play)
    cfg.commands["base_velocity"].ranges.lin_vel_x = (0.0, 1.0)

    # Match the foot link's heel/toe bounds (-0.08142..0.12916 m), rounded
    # inward so the point centres stay within its fore/aft extent.
    for sensor in cfg.scene.sensors or ():
        if sensor.name == "leg_volume_points":
            sensor.points_generator.x_min = -0.081
            sensor.points_generator.x_max = 0.129

    for name in (
        "walk_air_time_symmetry",
        "walk_air_time_tracking",
        "walk_swing_foot_clearance",
    ):
        cfg.rewards.pop(name, None)

    cfg.rewards["dont_wait"].weight = -1.0
    # Penalize the measured second difference too; the existing action_rate_l2
    # term alone only penalizes first differences. Keep the metric unmodified.
    cfg.rewards["action_acc_l2"] = RewardTermCfg(func=action_acc_l2, weight=-0.0025)
    cfg.rewards["forward_velocity_slack"] = RewardTermCfg(
        func=forward_velocity_slack,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "minimum_command": 0.1,
            "minimum_ratio": 0.3,
            "maximum_ratio": 1.5,
        },
    )
    # The robot asset and mjlab terrain defaults contain mutable objects.
    return deepcopy(cfg)


__all__ = [
    "forward_velocity_slack",
    "pt2_stair_v1_env_cfg",
]
