"""RL configuration for the independent ``PT2_stair_v1`` task."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from .pt2_stairs.rl_cfg import pt2_stairs_ppo_runner_cfg
from .pt2_watch.rl_cfg import Pt2WatchAmpRunnerCfg
from .pt2_base.rl_cfg import RslRlAmpSymmetryAlgorithmCfg
from .constants import (
    PT2_STAIR_V1_PARKOUR_MOTION_NAMES,
    PT2_STAIR_V1_PARKOUR_SAMPLING_PROBABILITY,
    PT2_STAIR_V1_STAIR_TERRAIN_NAMES,
    PT2_STAIRS_MOTION_DATASET_DIR,
)


@dataclass
class Pt2StairV1AlgorithmCfg(RslRlAmpSymmetryAlgorithmCfg):
    """Keep transactional update checks local to this task."""

    update_safety: dict[str, Any] | None = None


@dataclass
class Pt2StairV1AmpRunnerCfg(Pt2WatchAmpRunnerCfg):
    """AMP config with stair-conditioned expert sampling for v1 only."""

    symmetry_in_raw_observation_space: bool = True
    normalize_initial_observations: bool = True
    amp_terrain_conditioning: bool = True
    amp_stair_terrain_names: tuple[str, ...] = PT2_STAIR_V1_STAIR_TERRAIN_NAMES
    amp_parkour_motion_names: tuple[str, ...] = PT2_STAIR_V1_PARKOUR_MOTION_NAMES
    amp_parkour_sampling_probability: float = PT2_STAIR_V1_PARKOUR_SAMPLING_PROBABILITY


def pt2_stair_v1_ppo_runner_cfg() -> Pt2StairV1AmpRunnerCfg:
    """Copy PT2_stairs' visual AMP/PPO settings into a separately named run."""
    base = pt2_stairs_ppo_runner_cfg()
    kwargs = {item.name: getattr(base, item.name) for item in fields(base)}
    kwargs["amp_motion_files"] = PT2_STAIRS_MOTION_DATASET_DIR
    kwargs["experiment_name"] = "pt2_stair_v1_amp_locomotion"
    kwargs["clip_actions"] = 20.0
    # Bound the source of the observed depth -> expert activation amplification.
    # These parameter-free operations keep historical checkpoint tensor keys.
    kwargs["policy"] = {
        **base.policy,
        "observation_bound": 10.0,
        "hidden_bound": 20.0,
        "depth_embedding_bound": 10.0,
        "action_mean_bound": 20.0,
        "noise_std_bounds": (0.05, 1.0),
    }
    algorithm = {item.name: getattr(base.algorithm, item.name) for item in fields(base.algorithm)}
    algorithm["learning_rate"] = 1.0e-4
    algorithm["update_safety"] = {
        "mean_kl_limit": 0.02,
        "max_kl_limit": 1.0,
        "learning_rate_bounds": (1.0e-6, 3.0e-4),
    }
    kwargs["algorithm"] = Pt2StairV1AlgorithmCfg(**algorithm)
    return Pt2StairV1AmpRunnerCfg(**kwargs)


__all__ = ["Pt2StairV1AmpRunnerCfg", "pt2_stair_v1_ppo_runner_cfg"]
