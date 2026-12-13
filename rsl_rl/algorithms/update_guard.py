"""Opt-in transactional checks for feed-forward Gaussian PPO updates."""

from __future__ import annotations

import copy
import math

import torch


def gaussian_kl(old_mean, old_std, mean, std):
    """Per-state KL(old || new); no epsilon bias at identical distributions."""
    return (
        torch.log(std) - torch.log(old_std)
        + (old_std.square() + (old_mean - mean).square()) / (2 * std.square())
        - 0.5
    ).sum(-1).clamp_min(0)


class PolicyUpdateGuard:
    """Restore both modules and Adam moments when a proposed step is unsafe.

    The mean KL protects the batch; the maximum KL also protects rare states.
    Mirrored inputs are compared to their own pre-step distribution, since a
    mirrored rollout does not have an independently sampled behavior policy.
    """

    def __init__(self, policy, discriminator, optimizer, mean_kl: float, max_kl: float):
        if policy.is_recurrent:
            raise ValueError("The policy update guard requires a feed-forward policy.")
        if not (math.isfinite(mean_kl) and math.isfinite(max_kl) and 0 < mean_kl <= max_kl):
            raise ValueError("KL limits must satisfy 0 < mean_kl <= max_kl.")
        self.policy = policy
        self.discriminator = discriminator
        self.optimizer = optimizer
        self.mean_kl = mean_kl
        self.max_kl = max_kl

    def snapshot(self):
        # state_dict() alone aliases live tensors. Adam step/exp_avg/exp_avg_sq
        # must be restored along with parameters before another step is tried.
        return copy.deepcopy((
            self.policy.state_dict(), self.discriminator.state_dict(), self.optimizer.state_dict()
        ))

    def restore(self, snapshot):
        policy_state, discriminator_state, optimizer_state = snapshot
        self.policy.load_state_dict(policy_state)
        self.discriminator.load_state_dict(discriminator_state)
        self.optimizer.load_state_dict(optimizer_state)
        self.optimizer.zero_grad(set_to_none=True)
        self.policy.distribution = None

    @torch.no_grad()
    def check(self, observations, old_mean, old_std, augmented_mean, augmented_std):
        self.policy.update_distribution(observations)
        mean, std = self.policy.action_mean, self.policy.action_std
        original_size = old_mean.shape[0]
        kl = gaussian_kl(old_mean, old_std, mean[:original_size], std[:original_size])
        mean_kl = kl.mean()
        if observations.shape[0] > original_size:
            mirrored_kl = gaussian_kl(
                augmented_mean, augmented_std, mean[original_size:], std[original_size:]
            )
            mean_kl = torch.maximum(mean_kl, mirrored_kl.mean())
            kl = torch.cat((kl, mirrored_kl))
        finite = torch.stack([
            torch.isfinite(p).all()
            for module in (self.policy, self.discriminator) for p in module.parameters()
        ] + [
            torch.isfinite(value).all().to(mean.device)
            for state in self.optimizer.state.values() for value in state.values()
            if isinstance(value, torch.Tensor)
        ]).all()
        finite &= torch.isfinite(kl).all() & torch.isfinite(mean).all() & torch.isfinite(std).all()
        # All ranks must accept/reject the same step before the next collective.
        stats = torch.stack((mean_kl, kl.max(), (~finite).to(kl.dtype)))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.MAX)
        accepted = bool((stats[2] == 0) & (stats[0] <= self.mean_kl) & (stats[1] <= self.max_kl))
        # A rejected NaN/Inf proposal must not poison scalar logs either.
        logged_kl = torch.nan_to_num(stats[:2], nan=1.e6, posinf=1.e6, neginf=1.e6)
        return accepted, float(logged_kl[0]), float(logged_kl[1])
