"""Mirror raw observations, then apply the original observation statistics."""

from __future__ import annotations

import torch


@torch.no_grad()
def normalized_observation_symmetry(
    obs,
    actions,
    env,
    obs_type,
    *,
    data_augmentation_func,
    normalizers,
):
    """Adapt a raw-space symmetry callback to normalized rollout storage.

    Statistics belong to the original feature coordinates. A sign change or
    left/right permutation of normalized features is only correct when their
    means and variances also obey the symmetry. Invert normalization first;
    normalize the mirrored data without learning statistics from augmentation.
    Keep the original rows bit-for-bit to preserve PPO's old log probabilities.
    """
    if obs is None:
        return data_augmentation_func(
            obs=None, actions=actions, env=env, obs_type=obs_type
        )
    normalizer = normalizers[obs_type]
    raw_obs = normalizer.inverse(obs)
    augmented_obs, augmented_actions = data_augmentation_func(
        obs=raw_obs, actions=actions, env=env, obs_type=obs_type
    )
    count = obs.shape[0]
    mirrored = (augmented_obs[count:] - normalizer._mean) / (
        normalizer._std + normalizer.eps
    )
    return torch.cat((obs, mirrored), dim=0), augmented_actions
