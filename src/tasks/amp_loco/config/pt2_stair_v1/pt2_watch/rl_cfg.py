"""RL configuration for PT2-Watch (depth camera + encoder/MoE visual policy).

The runner settings stay the PT2 AMP/PPO set (symmetry data augmentation,
mirror loss, AMP discriminator and motion prior); only the policy is replaced
by the ``EncoderMoEActorCritic`` used by ``yidong_watch``.
"""

from dataclasses import dataclass, field, fields

from ..pt2_base.rl_cfg import (
  RslRlAmpRunnerCfg,
  pt2_ppo_runner_cfg,
)

# Must match ``DEPTH_NUM_OUTPUT_FRAMES`` and the cropped depth image size in
# ``env_cfgs.py``: (frames, height, width).
DEPTH_IMAGE_SHAPE = (8, 18, 32)


def _watch_policy_cfg() -> dict:
  """Depth-encoder + mixture-of-experts policy from the Yidong watch task."""
  return {
    "class_name": "EncoderMoEActorCritic",
    "actor_hidden_dims": (256, 128, 64),
    "critic_hidden_dims": (256, 128, 64),
    "activation": "elu",
    "init_noise_std": 1.0,
    "noise_std_type": "scalar",
    "num_moe_experts": 4,
    "depth_image_shape": DEPTH_IMAGE_SHAPE,
    "depth_encoder_channels": (4,),
    "depth_encoder_kernel_sizes": (3,),
    "depth_encoder_strides": (1,),
    "depth_encoder_paddings": (1,),
    "depth_encoder_hidden_sizes": (256, 256),
    "depth_encoder_output_size": 128,
    "depth_encoder_nonlinearity": "ReLU",
    "depth_encoder_use_maxpool": True,
  }


@dataclass
class Pt2WatchAmpRunnerCfg(RslRlAmpRunnerCfg):
  """AMP runner whose policy is the local encoder + MoE visual network."""

  policy: dict = field(default_factory=_watch_policy_cfg)
  # The AMP runner defaults this to False for MLP policies; the watch policy
  # expects normalized observations (as in ``yidong_watch``).
  empirical_normalization: bool = True


def pt2_watch_ppo_runner_cfg() -> Pt2WatchAmpRunnerCfg:
  """Reuse the PT2 AMP/PPO settings with the visual policy and a new run name."""
  base = pt2_ppo_runner_cfg()
  base_kwargs = {item.name: getattr(base, item.name) for item in fields(base)}
  base_kwargs["experiment_name"] = "pt2_watch_amp_locomotion"
  return Pt2WatchAmpRunnerCfg(**base_kwargs)


__all__ = ["DEPTH_IMAGE_SHAPE", "Pt2WatchAmpRunnerCfg", "pt2_watch_ppo_runner_cfg"]
