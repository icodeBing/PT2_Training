"""Support filed terrain configuration with upstream mjlab 1.2."""

import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_entity import TerrainEntity

from .terrain_generator_cfg import FiledTerrainGeneratorCfg


def enable_filed_terrain() -> None:
    """Use the configured generator and its terrain weights in mjlab 1.2."""
    if hasattr(TerrainEntity, "virtual_obstacles"):
        return

    original_build_spec = TerrainEntity._build_spec

    def build_spec(entity: TerrainEntity) -> None:
        cfg = entity.cfg.terrain_generator
        if entity.cfg.terrain_type != "generator" or not isinstance(
            cfg, FiledTerrainGeneratorCfg
        ):
            original_build_spec(entity)
            return

        entity._spec = mujoco.MjSpec()
        generator = cfg.class_type(cfg, device=entity._device)
        generator.compile(entity._spec)
        entity._terrain_generator = generator
        entity._configure_env_origins(generator.terrain_origins)

        # Match the InstinctMJ curriculum's allocation by terrain proportion.
        num_envs = entity.cfg.num_envs
        weights = np.array([tile.proportion for tile in cfg.sub_terrains.values()])
        num_types = len(weights)
        counts = np.full(num_types, int(num_envs >= num_types), dtype=int)
        remaining = num_envs - counts.sum()
        quota = weights / weights.sum() * remaining
        allocated = np.floor(quota).astype(int)
        counts += allocated
        leftover = remaining - allocated.sum()
        order = np.argsort(-(quota - allocated))
        counts[order[:leftover]] += 1
        entity.terrain_types = torch.repeat_interleave(
            torch.arange(num_types, device=entity._device),
            torch.as_tensor(counts, device=entity._device),
        )
        entity.env_origins[:] = entity.terrain_origins[
            entity.terrain_levels, entity.terrain_types
        ]
        entity._flat_patches = {
            name: torch.as_tensor(patches, device=entity._device, dtype=torch.float)
            for name, patches in generator.flat_patches.items()
        }
        entity._flat_patch_radii = dict(generator.flat_patch_radii)
        entity._add_env_origin_sites()
        entity._add_terrain_origin_sites()
        entity._add_flat_patch_sites()

    def virtual_obstacles(entity: TerrainEntity) -> dict:
        generator = getattr(entity, "_terrain_generator", None)
        return dict(getattr(generator, "virtual_obstacles", {}))

    TerrainEntity._build_spec = build_spec
    TerrainEntity.virtual_obstacles = property(virtual_obstacles)
