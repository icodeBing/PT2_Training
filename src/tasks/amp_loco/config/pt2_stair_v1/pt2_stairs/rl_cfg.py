"""RL configuration for the independent ``PT2_stairs`` task.

``PT2_watch`` keeps the PT2 AMP/PPO setup, the encoder/MoE depth policy and the
Watch-V1 edge rewards.  This module only changes the AMP motion dataset and the
experiment name; no global PT2 constant is modified.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from ..pt2_watch.rl_cfg import (
  Pt2WatchAmpRunnerCfg,
  pt2_watch_ppo_runner_cfg,
)

from .constants import PT2_STAIRS_MOTION_DATASET_DIR


@dataclass
class Pt2StairsAmpRunnerCfg(Pt2WatchAmpRunnerCfg):
  """Visual AMP runner with the ``pt2_stairs`` motion prior."""


def pt2_stairs_ppo_runner_cfg() -> Pt2StairsAmpRunnerCfg:
  """Copy PT2-Watch's runner config and swap only the AMP dataset."""
  base = pt2_watch_ppo_runner_cfg()
  kwargs = {item.name: getattr(base, item.name) for item in fields(base)}
  kwargs["amp_motion_files"] = PT2_STAIRS_MOTION_DATASET_DIR
  kwargs["experiment_name"] = "pt2_stairs_amp_locomotion"
  return Pt2StairsAmpRunnerCfg(**kwargs)


__all__ = ["Pt2StairsAmpRunnerCfg", "pt2_stairs_ppo_runner_cfg"]
