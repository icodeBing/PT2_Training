"""Reward terms specific to rough PT2 locomotion."""

from __future__ import annotations

import torch


def feet_contact_force_excess(env, sensor_name, asset_cfg, max_force_ratio=1.5):
    """Penalize per-foot force peaks above a multiple of robot body weight.

    Read all physics samples of the current control step, including peaks that
    have already disappeared by its last substep. Both normal and tangential
    forces contribute through the magnitude of each foot's net contact force.
    """
    data = env.scene[sensor_name].data
    if data.force_history is not None:
        peak_force = torch.linalg.vector_norm(data.force_history, dim=-1).amax(dim=2)
    else:
        assert data.force is not None
        peak_force = torch.linalg.vector_norm(data.force, dim=-1)

    asset = env.scene[asset_cfg.name]
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(dim=1)
    gravity = abs(float(env.cfg.sim.mujoco.gravity[2]))
    body_weight = (mass * gravity).clamp_min(1e-6)
    force_ratio = peak_force / body_weight[:, None]
    cost = (force_ratio - max_force_ratio).clamp_min(0.0).square().sum(dim=1)
    recovery = getattr(env, "_delay_reward_mask", None)
    active = torch.ones_like(cost, dtype=torch.bool) if recovery is None else ~recovery
    cost = torch.where(active, cost, 0.0)

    log = env.extras.setdefault("log", {})
    count = active.sum().clamp_min(1)
    log["Metrics/contact_force/peak_per_foot_n"] = (
        torch.where(active, peak_force.amax(dim=1), 0.0).sum() / count
    )
    log["Metrics/contact_force/peak_body_weight_ratio"] = (
        torch.where(active, force_ratio.amax(dim=1), 0.0).sum() / count
    )
    log["Metrics/contact_force/over_threshold_fraction"] = (
        (active & (force_ratio > max_force_ratio).any(dim=1)).sum() / count
    )
    return cost
