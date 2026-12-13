# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import ReplayBuffer, RolloutStorage
from rsl_rl.utils import string_to_callable
from rsl_rl.algorithms.update_guard import PolicyUpdateGuard


class AMPPPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    policy: ActorCritic
    """The actor critic module."""

    def __init__(
        self,
        policy,
        discriminator,
        amp_data,
        amp_normalizer,
        amp_replay_buffer_size=100000,
        min_std=None,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        optimizer: str = "adam",
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
        share_cnn_encoders=False,
        update_safety: dict | None = None,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_cfg.get("learning_rate", 1e-3))
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # Discriminator components
        self.amploss_coef = 1.0
        self.min_std = min_std
        self.discriminator = discriminator
        self.discriminator.to(self.device)
        self.amp_transition = RolloutStorage.Transition()
        self.amp_storage = ReplayBuffer(discriminator.input_dim // 2, amp_replay_buffer_size, device)
        self.amp_data = amp_data
        self.amp_normalizer = amp_normalizer

        # PPO components
        self.policy = policy
        self.policy.to(self.device)
        # Create optimizer
        params = [
            {"params": self.policy.parameters(), "name": "policy"},
            {"params": self.discriminator.trunk.parameters(), "weight_decay": 10e-4, "name": "amp_trunk"},
            {"params": self.discriminator.amp_linear.parameters(), "weight_decay": 10e-2, "name": "amp_head"},
        ]
        self.optimizer = optim.Adam(params, lr=learning_rate)
        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.update_safety = update_safety
        self.update_guard = None
        if update_safety is not None:
            self.update_guard = PolicyUpdateGuard(
                self.policy, self.discriminator, self.optimizer,
                mean_kl=update_safety["mean_kl_limit"], max_kl=update_safety["max_kl_limit"],
            )
            lo, hi = update_safety["learning_rate_bounds"]
            if not 0 < lo <= hi:
                raise ValueError("Learning rate bounds must satisfy 0 < min <= max.")
            self.learning_rate = min(max(self.learning_rate, lo), hi)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            self.device,
        )

    @staticmethod
    def _assert_finite(name: str, tensor: torch.Tensor | None) -> None:
        """Raise before an invalid tensor can reach an optimizer step."""
        if tensor is None:
            return
        finite = torch.isfinite(tensor)
        if bool(finite.all()):
            return
        bad_count = int((~finite).sum().item())
        raise FloatingPointError(
            f"AMPPPO fail-fast: {name} contains {bad_count} non-finite values "
            f"(shape={tuple(tensor.shape)})."
        )

    def _assert_module_finite(self, module: nn.Module, name: str) -> None:
        """Check parameters before and after updates so NaNs cannot persist silently."""
        for parameter_name, parameter in module.named_parameters():
            self._assert_finite(f"{name}.{parameter_name}", parameter)

    def _assert_gradients_finite(self) -> None:
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self._assert_finite("optimizer gradient", parameter.grad)

    def _assert_rnd_gradients_finite(self) -> None:
        if self.rnd_optimizer is None:
            return
        for group in self.rnd_optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self._assert_finite("RND optimizer gradient", parameter.grad)

    def act(self, obs, critic_obs, amp_obs):
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs
        self.amp_transition.observations = amp_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, amp_obs, valid_mask=None):
        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones.clone()
        if valid_mask is None:
            valid_mask = torch.ones_like(self.transition.dones, dtype=torch.bool, device=self.device)
        else:
            valid_mask = valid_mask.to(device=self.device, dtype=torch.bool)
        valid_mask = valid_mask.reshape(-1)
        if valid_mask.numel() != self.storage.num_envs:
            raise ValueError(
                f"Expected valid_mask for {self.storage.num_envs} environments, "
                f"got {valid_mask.numel()} entries."
            )

        # Keep a final algorithm-side finite-state guard. The safe runner normally
        # supplies this mask, but filtering here also protects callers that use
        # AMPPPO directly and prevents NaN rows from reaching either replay buffer.
        finite_mask = torch.ones_like(valid_mask)
        for tensor in (
            self.transition.observations,
            self.transition.privileged_observations,
            self.transition.actions,
            self.transition.values,
            self.transition.actions_log_prob,
            self.transition.action_mean,
            self.transition.action_sigma,
            self.transition.rewards,
            self.amp_transition.observations,
            amp_obs,
        ):
            if tensor is not None:
                finite_mask &= torch.isfinite(tensor).reshape(valid_mask.shape[0], -1).all(dim=1)
        valid_mask &= finite_mask
        invalid_mask = ~valid_mask

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Obtain curiosity gates / observations from infos
            rnd_state = infos["observations"]["rnd_state"]
            rnd_state = rnd_state.clone()
            rnd_input_finite = torch.isfinite(rnd_state).reshape(
                valid_mask.shape[0], -1
            ).all(dim=1)
            valid_mask &= rnd_input_finite
            invalid_mask = ~valid_mask
            rnd_state[invalid_mask] = 0.0
            rnd_state[invalid_mask] = 0.0
            # Compute the intrinsic rewards
            # note: rnd_state is the gated_state after normalization if normalization is used
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            rnd_finite = torch.isfinite(rnd_state).reshape(valid_mask.shape[0], -1).all(dim=1)
            intrinsic_finite = torch.isfinite(self.intrinsic_rewards).reshape(
                valid_mask.shape[0], -1
            ).all(dim=1)
            valid_mask &= rnd_finite & intrinsic_finite
            invalid_mask = ~valid_mask
            # Add intrinsic rewards to extrinsic rewards
            self.intrinsic_rewards = torch.nan_to_num(
                self.intrinsic_rewards, nan=0.0, posinf=0.0, neginf=0.0
            )
            self.transition.rewards += self.intrinsic_rewards
            # Record the curiosity gates
            self.transition.rnd_state = torch.nan_to_num(
                rnd_state, nan=0.0, posinf=0.0, neginf=0.0
            ).clone()

        # Bootstrapping on time outs
        if "time_outs" in infos:
            time_outs = infos["time_outs"].to(self.device).clone()
            time_outs[invalid_mask] = False
            timeout_values = torch.where(
                valid_mask.view(-1, 1),
                torch.nan_to_num(self.transition.values, nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros_like(self.transition.values),
            )
            self.transition.rewards += self.gamma * torch.squeeze(
                timeout_values * time_outs.unsqueeze(1), 1
            )

        # Re-check the reward after timeout and intrinsic-reward processing. A
        # malformed reward row is discarded just like a malformed observation row.
        reward_finite = torch.isfinite(self.transition.rewards).reshape(
            valid_mask.shape[0], -1
        ).all(dim=1)
        valid_mask &= reward_finite
        invalid_mask = ~valid_mask
        self.transition.valid_mask = valid_mask
        self.transition.rewards = torch.nan_to_num(
            self.transition.rewards, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.transition.rewards[invalid_mask] = 0.0
        self.transition.dones[invalid_mask] = 1

        # record the transition
        if valid_mask.any():
            policy_states = self.amp_transition.observations[valid_mask]
            next_states = amp_obs[valid_mask]
            self.amp_storage.insert(
                policy_states, next_states
            )
        reset_dones = self.transition.dones.clone()
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.amp_transition.clear()
        self.policy.reset(reset_dones)

    def compute_returns(self, last_critic_obs):
        # compute value for the last step
        critic_obs_finite = torch.isfinite(last_critic_obs).reshape(last_critic_obs.shape[0], -1).all(dim=1)
        safe_critic_obs = torch.nan_to_num(last_critic_obs, nan=0.0, posinf=0.0, neginf=0.0)
        last_values = self.policy.evaluate(safe_critic_obs).detach()
        last_valid = self.storage.valid_masks[-1].view(-1)
        last_values_finite = torch.isfinite(last_values).reshape(last_valid.shape[0], -1).all(dim=1)
        invalid_bootstrap = last_valid & ~self.storage.dones[-1].view(-1).bool() & ~(
            critic_obs_finite & last_values_finite
        )
        if invalid_bootstrap.any():
            invalid_env_ids = invalid_bootstrap.nonzero(as_tuple=False).flatten()
            self.storage.valid_masks[-1, invalid_env_ids] = False
            self.storage.rewards[-1, invalid_env_ids] = 0.0
            self.storage.values[-1, invalid_env_ids] = 0.0
            self.storage.dones[-1, invalid_env_ids] = 1
        # A discarded final row must not leak NaN through masked GAE arithmetic.
        last_values = torch.nan_to_num(last_values, nan=0.0, posinf=0.0, neginf=0.0)
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update(self):  # noqa: C901
        self._assert_module_finite(self.policy, "policy")
        self._assert_module_finite(self.discriminator, "discriminator")
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_amp_loss = 0
        mean_grad_pen_loss = 0
        mean_policy_pred = 0
        mean_expert_pred = 0
        dropped_non_finite_transitions = self.storage.num_valid_transitions
        dropped_non_finite_transitions = (
            self.storage.num_envs * self.storage.num_transitions_per_env
            - dropped_non_finite_transitions
        )
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        # -- Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None
        skipped_non_finite_batches = 0
        effective_updates = 0
        rejected_updates = 0
        largest_post_kl = 0.0
        largest_post_max_kl = 0.0

        if self.storage.num_valid_transitions < self.num_mini_batches:
            raise RuntimeError(
                "AMPPPO cannot update: the rollout contains "
                f"{self.storage.num_valid_transitions} valid transitions, but "
                f"{self.num_mini_batches} mini-batches were requested."
            )
        if self.amp_storage.num_samples == 0:
            raise RuntimeError("AMPPPO cannot update: AMP replay has no valid samples.")

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        amp_policy_generator = self.amp_storage.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            max(self.storage.num_valid_transitions // self.num_mini_batches, 1),
        )
        amp_expert_generator = self.amp_data.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches,
        )

        # iterate over batches
        for batch_index, (sample, sample_amp_policy, sample_amp_expert) in enumerate(
            zip(generator, amp_policy_generator, amp_expert_generator)
        ):
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                hid_states_batch,
                masks_batch,
                rnd_state_batch,
            ) = sample

            for tensor_name, tensor in (
                ("rollout observations", obs_batch),
                ("rollout critic observations", critic_obs_batch),
                ("rollout actions", actions_batch),
                ("rollout target values", target_values_batch),
                ("rollout advantages", advantages_batch),
                ("rollout returns", returns_batch),
                ("rollout old log probabilities", old_actions_log_prob_batch),
                ("rollout old means", old_mu_batch),
                ("rollout old standard deviations", old_sigma_batch),
            ):
                self._assert_finite(tensor_name, tensor)

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)
                self._assert_finite("normalized advantages", advantages_batch)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], obs_type="policy"
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], obs_type="critic"
                )
                # compute number of augmentations per sample
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- critic
            value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            self._assert_finite("policy action log probabilities", actions_log_prob_batch)
            self._assert_finite("policy action means", self.policy.action_mean)
            self._assert_finite("policy action standard deviations", self.policy.action_std)
            self._assert_finite("critic values", value_batch)
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]
            self._assert_finite("policy entropy", entropy_batch)

            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    self._assert_finite("policy KL divergence", kl_mean)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate
                    # Perform this adaptation only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        lr_min, lr_max = (
                            self.update_safety["learning_rate_bounds"]
                            if self.update_safety is not None else (1e-5, 1e-2)
                        )
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(lr_min, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(lr_max, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            self._assert_finite("PPO surrogate loss", surrogate_loss)

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            self._assert_finite("PPO value loss", value_loss)

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
            self._assert_finite("PPO loss before auxiliary terms", loss)

            # Symmetry loss
            if self.symmetry:
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"], obs_type="policy"
                    )
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], obs_type="policy"
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()
                self._assert_finite("symmetry loss", symmetry_loss)

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)
                self._assert_finite("RND loss", rnd_loss)

            # Discriminator loss.
            policy_state, policy_next_state = sample_amp_policy
            expert_state, expert_next_state = sample_amp_expert
            raw_policy_state, raw_expert_state = policy_state, expert_state
            for tensor_name, tensor in (
                ("AMP policy state", policy_state),
                ("AMP policy next state", policy_next_state),
                ("AMP expert state", expert_state),
                ("AMP expert next state", expert_next_state),
            ):
                self._assert_finite(tensor_name, tensor)
            if self.amp_normalizer is not None:
                with torch.no_grad():
                    policy_state = self.amp_normalizer.normalize_torch(policy_state, self.device)
                    policy_next_state = self.amp_normalizer.normalize_torch(policy_next_state, self.device)
                    expert_state = self.amp_normalizer.normalize_torch(expert_state, self.device)
                    expert_next_state = self.amp_normalizer.normalize_torch(expert_next_state, self.device)
            for tensor_name, tensor in (
                ("normalized AMP policy state", policy_state),
                ("normalized AMP policy next state", policy_next_state),
                ("normalized AMP expert state", expert_state),
                ("normalized AMP expert next state", expert_next_state),
            ):
                self._assert_finite(tensor_name, tensor)
            policy_d = self.discriminator(torch.cat([policy_state, policy_next_state], dim=-1))
            expert_d = self.discriminator(torch.cat([expert_state, expert_next_state], dim=-1))
            self._assert_finite("AMP policy discriminator output", policy_d)
            self._assert_finite("AMP expert discriminator output", expert_d)
            expert_loss = torch.nn.MSELoss()(expert_d, torch.ones(expert_d.size(), device=self.device))
            policy_loss = torch.nn.MSELoss()(policy_d, -1 * torch.ones(policy_d.size(), device=self.device))
            amp_loss = 0.5 * (expert_loss + policy_loss)
            grad_pen_inputs = (
                (expert_state, expert_next_state)
                if self.update_safety is not None else sample_amp_expert
            )
            grad_pen_loss = self.discriminator.compute_grad_pen(*grad_pen_inputs, lambda_=10)
            self._assert_finite("AMP discriminator loss", amp_loss)
            self._assert_finite("AMP gradient penalty", grad_pen_loss)
            loss += self.amploss_coef * amp_loss + self.amploss_coef * grad_pen_loss
            self._assert_finite(f"total loss (batch {batch_index})", loss)

            # Compute the gradients
            # -- For PPO
            self.optimizer.zero_grad()
            loss.backward()
            try:
                self._assert_gradients_finite()
            except FloatingPointError:
                self.optimizer.zero_grad(set_to_none=True)
                raise
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()
                try:
                    self._assert_rnd_gradients_finite()
                except FloatingPointError:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.rnd_optimizer.zero_grad(set_to_none=True)  # type: ignore
                    raise

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients
            # -- For PPO
            grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self._assert_finite("clipped policy gradient norm", grad_norm)
            if self.update_guard is not None:
                snapshot = self.update_guard.snapshot()
                # Mirror-loss-only mode can augment obs_batch after the PPO
                # distribution was computed; refresh its reference explicitly.
                with torch.no_grad():
                    self.policy.update_distribution(obs_batch)
                augmented_mean = self.policy.action_mean[original_batch_size:].detach().clone()
                augmented_std = self.policy.action_std[original_batch_size:].detach().clone()
            self.optimizer.step()

            # Keep policy noise above configured floor to avoid invalid Normal std.
            if self.min_std is not None and hasattr(self.policy, "noise_std_type"):
                with torch.no_grad():
                    min_std = torch.as_tensor(self.min_std, device=self.device, dtype=torch.float32)
                    if min_std.ndim == 0:
                        min_std = min_std.unsqueeze(0)

                    if getattr(self.policy, "noise_std_type") == "scalar" and hasattr(self.policy, "std"):
                        target_std = self.policy.std
                        if min_std.numel() == 1:
                            min_std = min_std.expand_as(target_std)
                        elif min_std.numel() != target_std.numel():
                            fallback = torch.clamp_min(min_std.min(), 1.0e-6)
                            min_std = fallback.expand_as(target_std)
                        target_std.clamp_(min=min_std)
                    elif getattr(self.policy, "noise_std_type") == "log" and hasattr(self.policy, "log_std"):
                        target_log_std = self.policy.log_std
                        if min_std.numel() == 1:
                            min_std = min_std.expand_as(target_log_std)
                        elif min_std.numel() != target_log_std.numel():
                            fallback = torch.clamp_min(min_std.min(), 1.0e-6)
                            min_std = fallback.expand_as(target_log_std)
                        target_log_std.clamp_(min=torch.log(torch.clamp_min(min_std, 1.0e-6)))
            if self.update_guard is not None:
                if hasattr(self.policy, "enforce_std_bounds"):
                    self.policy.enforce_std_bounds()
                accepted, post_kl, post_max_kl = self.update_guard.check(
                    obs_batch, old_mu_batch, old_sigma_batch, augmented_mean, augmented_std
                )
                largest_post_kl = max(largest_post_kl, post_kl)
                largest_post_max_kl = max(largest_post_max_kl, post_max_kl)
                if not accepted:
                    self.update_guard.restore(snapshot)
                    with torch.no_grad():
                        self.policy.update_distribution(obs_batch)
                    rejected_updates += 1
                    self.learning_rate = max(
                        self.update_safety["learning_rate_bounds"][0], self.learning_rate / 2
                    )
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate
                    # Discard the remaining epochs on this rollout. Recollect
                    # on-policy data with the restored model at the lower LR.
                    break
                del snapshot
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            if self.amp_normalizer is not None:
                if self.update_safety is not None:
                    policy_state, expert_state = raw_policy_state, raw_expert_state
                self.amp_normalizer.update(policy_state.cpu().numpy())
                self.amp_normalizer.update(expert_state.cpu().numpy())

            # Store the losses
            effective_updates += 1
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_amp_loss += amp_loss.item()
            mean_grad_pen_loss += grad_pen_loss.item()
            mean_policy_pred += policy_d.mean().item()
            mean_expert_pred += expert_d.mean().item()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        if effective_updates > 0:
            self._assert_module_finite(self.policy, "policy after optimizer update")
            self._assert_module_finite(self.discriminator, "discriminator after optimizer update")
        elif rejected_updates == 0:
            raise RuntimeError("AMPPPO fail-fast: no finite PPO update was performed.")

        # -- For PPO
        num_updates = max(effective_updates, 1)
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- Clear the storage
        mean_amp_loss /= num_updates
        mean_grad_pen_loss /= num_updates
        mean_policy_pred /= num_updates
        mean_expert_pred /= num_updates
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "amp": mean_amp_loss,
            "amp_grad_pen": mean_grad_pen_loss,
            "amp_policy_pred": mean_policy_pred,
            "amp_expert_pred": mean_expert_pred,
            "skipped_non_finite_batches": float(skipped_non_finite_batches),
            "dropped_non_finite_transitions": float(dropped_non_finite_transitions),
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        if self.update_guard is not None:
            loss_dict.update({
                "rejected_policy_updates": float(rejected_updates),
                "accepted_policy_updates": float(effective_updates),
                "post_update_kl": largest_post_kl,
                "post_update_max_kl": largest_post_max_kl,
            })
            if hasattr(self.policy, "stability_metrics"):
                loss_dict.update(self.policy.stability_metrics(obs_batch[:original_batch_size]))

        return loss_dict

    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def get_policy(self):
        """Return the policy module."""
        return self.policy

    def save(self) -> dict:
        """Serialize algorithm state for checkpointing (v5 format)."""
        sd = self.policy.state_dict()
        actor_sd, critic_sd = {}, {}
        for k, v in sd.items():
            if k == "std":
                actor_sd["distribution.std_param"] = v
            elif k.startswith("actor."):
                actor_sd["mlp." + k[len("actor."):]] = v
            elif k.startswith("critic."):
                critic_sd["mlp." + k[len("critic."):]] = v
        result = {
            "actor_state_dict": actor_sd,
            "critic_state_dict": critic_sd,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "discriminator_state_dict": self.discriminator.state_dict(),
            "amp_normalizer": self.amp_normalizer,
        }
        return result

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Load algorithm state from a checkpoint dict (v5 format).

        Returns True if training should be considered resumed (i.e. all parts loaded).
        """
        load_cfg = load_cfg or {}
        load_actor = load_cfg.get("actor", True)
        load_critic = load_cfg.get("critic", load_actor)

        sd = self.policy.state_dict()

        if load_actor and "actor_state_dict" in loaded_dict:
            actor_sd = loaded_dict["actor_state_dict"]
            for k, v in actor_sd.items():
                if k == "distribution.std_param" and "std" in sd:
                    sd["std"] = v
                elif k.startswith("mlp."):
                    mapped = "actor." + k[len("mlp."):]
                    if mapped in sd:
                        sd[mapped] = v
                elif k.startswith("distribution.log_std_param") and "std" in sd:
                    sd["std"] = v.exp()

        if load_critic and "critic_state_dict" in loaded_dict:
            critic_sd = loaded_dict["critic_state_dict"]
            for k, v in critic_sd.items():
                if k.startswith("mlp."):
                    mapped = "critic." + k[len("mlp."):]
                    if mapped in sd:
                        sd[mapped] = v

        self.policy.load_state_dict(sd, strict=strict)

        # Load discriminator and AMP normalizer if present
        if "discriminator_state_dict" in loaded_dict:
            self.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
        if "amp_normalizer" in loaded_dict:
            self.amp_normalizer = loaded_dict["amp_normalizer"]

        return load_actor and load_critic

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
