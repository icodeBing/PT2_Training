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

import copy
import os
import statistics
import sys
import time
from collections import deque

import torch

import rsl_rl
from rsl_rl.algorithms import AMPPPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    Discriminator,
    EncoderMoEActorCritic,
    EmpiricalNormalization,
    StudentTeacher,
    StudentTeacherRecurrent,
)
from rsl_rl.utils import AMPLoader, Normalizer, store_code_state


def _migrate_train_cfg(train_cfg: dict) -> None:
    """Convert mjlab v5 actor/critic config format to legacy policy format."""
    if "policy" not in train_cfg and "actor" in train_cfg:
        actor_cfg = train_cfg.pop("actor")
        critic_cfg = train_cfg.pop("critic", {})
        # Remove the runner-level class_name (e.g. "OnPolicyRunner"); not used here.
        train_cfg.pop("class_name", None)
        policy_cfg: dict = {
            "class_name": "ActorCritic",
            "actor_hidden_dims": list(actor_cfg.get("hidden_dims", [256, 256, 256])),
            "critic_hidden_dims": list(critic_cfg.get("hidden_dims", [256, 256, 256])),
            "activation": actor_cfg.get("activation", "elu"),
        }
        dist_cfg = actor_cfg.get("distribution_cfg") or {}
        if dist_cfg:
            policy_cfg["init_noise_std"] = dist_cfg.get("init_std", 1.0)
            policy_cfg["noise_std_type"] = dist_cfg.get("std_type", "scalar")
        train_cfg["policy"] = policy_cfg
        train_cfg.setdefault("empirical_normalization", actor_cfg.get("obs_normalization", False))
    if "empirical_normalization" not in train_cfg:
        train_cfg["empirical_normalization"] = False


def _unpack_obs(result):
    """Adapt TensorDict observations to the legacy ``(obs, extras)`` format."""
    if isinstance(result, tuple):
        obs, extras = result
    else:
        obs, extras = result, {}
    if hasattr(obs, "keys"):
        actor_key = "actor" if "actor" in obs.keys() else "policy"
        plain_obs = obs[actor_key]
        extras.setdefault("observations", {})
        for k in obs.keys():
            if k != actor_key:
                extras["observations"][k] = obs[k]
        return plain_obs, extras
    return obs, extras


def _unpack_step(obs, rew, dones, infos):
    """Adapt TensorDict step output to the legacy format."""
    if hasattr(obs, "keys"):
        actor_key = "actor" if "actor" in obs.keys() else "policy"
        plain_obs = obs[actor_key]
        infos.setdefault("observations", {})
        for k in obs.keys():
            if k != actor_key:
                infos["observations"][k] = obs[k]
        return plain_obs, rew, dones, infos
    return obs, rew, dones, infos


class AmpOnPolicyRunner:
    """On-policy runner for training and evaluation."""

    # Subclasses can opt into per-environment finite-state isolation without
    # changing the behavior of existing tasks.
    drop_non_finite_transitions = False
    invalid_transition_mask_key = "non_finite_transition_mask"
    # Optional task-specific limit on sampled actions. When enabled, offending
    # environments are reset before the action is sent to the simulator.
    invalid_action_abs_limit: float | None = None
    # A finite tensor can still represent a simulator blow-up (for example a
    # 1e12 joint-acceleration penalty).  Safe runners override this limit so
    # those rows are discarded before normalization and GAE.
    invalid_transition_abs_limit: float | None = None
    # Persist which rows/fields triggered a discard under
    # ``<log_dir>/diagnostics``.  Enabled by the finite-safe runner; the record
    # is flushed on every affected rollout step, so it survives an unexpected
    # stop (fail-fast, Ctrl-C, kill).
    record_bad_data = False
    bad_data_max_records = 20000
    bad_data_max_env_ids = 32
    non_finite_physics_detail_key = "non_finite_physics_detail"

    def _prepare_amp_data(self, amp_data):
        """Task hook for optional AMP dataset preparation (identity by default)."""
        return amp_data

    def _prepare_amp_observation(self, amp_obs: torch.Tensor) -> torch.Tensor:
        """Task hook for optional AMP observation context (identity by default)."""
        return amp_obs

    def _on_learning_iteration(self, iteration: int) -> None:
        """Task hook for iteration-based reward curricula (no-op by default)."""
        del iteration

    def _apply_delayed_reset_reward(self, amp_rewards, task_rewards, infos):
        """Keep task rewards during recovery for locomotion-only datasets."""
        delay_mask = infos.get("delay_reward_mask")
        if delay_mask is None:
            return amp_rewards
        delay_mask = delay_mask.to(device=self.device, dtype=torch.bool)
        return torch.where(delay_mask, task_rewards, amp_rewards)

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        # The runner resolves callables and injects runtime objects into nested
        # configs. Keep the caller's serializable config intact for YAML logging.
        train_cfg = copy.deepcopy(train_cfg)
        _migrate_train_cfg(train_cfg)
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        if self.alg_cfg["class_name"] in ["PPO", "AMPPPO"]:
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "Distillation":
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        # resolve dimensions of observations
        obs, extras = _unpack_obs(self.env.get_observations())
        num_obs = obs.shape[1]

        # resolve type of privileged observations
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs

        # evaluate the policy class
        policy_class = eval(self.policy_cfg.pop("class_name"))
        policy: ActorCritic | ActorCriticRecurrent | StudentTeacher | StudentTeacherRecurrent = policy_class(
            num_obs, num_privileged_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # resolve dimension of rnd gated state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # init amp loader
        # Resolve all body names from the environment's robot entity
        robot_entity = self.env.unwrapped.scene["robot"]
        all_body_names = robot_entity.body_names
        amp_data = AMPLoader(
            motion_file=train_cfg["amp_motion_files"],
            body_names=train_cfg["amp_body_names"],
            anchor_name=train_cfg["amp_anchor_name"],
            all_body_names=all_body_names,
            device=self.device,
        )
        amp_data = self._prepare_amp_data(amp_data)
        amp_normalizer = Normalizer(amp_data.observation_dim)
        discriminator = Discriminator(
            amp_data.observation_dim * 2,
            train_cfg["amp_reward_coef"],
            train_cfg["amp_discr_hidden_dims"],
            device,
            train_cfg["amp_task_reward_lerp"],
        ).to(self.device)
        min_std_values = list(train_cfg["min_normalized_std"])
        num_actions = self.env.num_actions
        if len(min_std_values) == 0:
            min_std_values = [0.0] * num_actions
            print(f"[AMPPPO] Empty min_normalized_std. Falling back to {num_actions} zeros.")
        elif len(min_std_values) == 1:
            min_std_values = min_std_values * num_actions
        elif len(min_std_values) < num_actions:
            pad_value = min_std_values[-1]
            min_std_values = min_std_values + [pad_value] * (num_actions - len(min_std_values))
            print(
                f"[AMPPPO] min_normalized_std has {len(train_cfg['min_normalized_std'])} values, "
                f"padded to {num_actions} with {pad_value}."
            )
        elif len(min_std_values) > num_actions:
            min_std_values = min_std_values[:num_actions]
            print(
                f"[AMPPPO] min_normalized_std has {len(train_cfg['min_normalized_std'])} values, "
                f"truncated to {num_actions}."
            )

        min_std = torch.tensor(min_std_values, device=self.device, requires_grad=False)
        # initialize algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg: AMPPPO = alg_class(
            policy,
            discriminator,
            amp_data,
            amp_normalizer,
            device=self.device,
            min_std=min_std,
            **self.alg_cfg,
            multi_gpu_cfg=self.multi_gpu_cfg,
        )

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(shape=[num_privileged_obs], until=1.0e8).to(
                self.device
            )
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
        )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

        # Bad-data diagnostics: keep a flushed record of the rows discarded for
        # non-finite/out-of-range data so an unexpected stop can be explained.
        self.bad_data_recorder = None
        self._previous_excepthook = None
        if self.log_dir is not None and self.record_bad_data and not self.disable_logs:
            self._start_bad_data_recording(self.log_dir)

    # -- bad-data diagnostics ------------------------------------------------

    def _start_bad_data_recording(self, log_dir: str) -> None:
        import atexit

        from rsl_rl.utils.bad_data_recorder import BadDataRecorder

        self.bad_data_recorder = BadDataRecorder(
            log_dir,
            max_records=self.bad_data_max_records,
            max_env_ids=self.bad_data_max_env_ids,
        )
        atexit.register(self._finalize_bad_data)
        self._previous_excepthook = sys.excepthook
        sys.excepthook = self._bad_data_excepthook

    def _bad_data_excepthook(self, exc_type, exc, traceback) -> None:
        try:
            self._finalize_bad_data(reason="uncaught_exception", exc=exc)
        finally:
            previous = self._previous_excepthook or sys.__excepthook__
            previous(exc_type, exc, traceback)

    def _finalize_bad_data(self, reason: str = "process_exit", exc: BaseException | None = None) -> None:
        """Write the run summary once, on exit or on an uncaught exception."""
        recorder = self.bad_data_recorder
        if recorder is None:
            return
        extra = self._bad_data_snapshot()
        if exc is not None:
            extra["exception"] = f"{type(exc).__name__}: {exc}"
        recorder.write_summary(reason=reason, extra=extra)

    def _bad_data_snapshot(self) -> dict:
        """Iteration, rollout validity and non-finite parameters at this moment."""
        snapshot: dict = {
            "iteration": int(getattr(self, "current_learning_iteration", -1)),
        }
        alg = getattr(self, "alg", None)
        storage = getattr(alg, "storage", None)
        valid_masks = getattr(storage, "valid_masks", None)
        if valid_masks is not None:
            masks = valid_masks.detach().to("cpu", dtype=torch.bool)
            if masks.ndim == 2:
                invalid = ~masks
                env_ids = invalid.any(dim=0).nonzero(as_tuple=False).flatten()
                snapshot.update(
                    {
                        "rollout_shape": list(masks.shape),
                        "invalid_transitions": int(invalid.sum().item()),
                        "envs_with_invalid_rows": int(env_ids.numel()),
                        "env_ids": env_ids[: self.bad_data_max_env_ids].tolist(),
                        "steps_with_invalid_rows": invalid.any(dim=1)
                        .nonzero(as_tuple=False)
                        .flatten()
                        .tolist(),
                    }
                )
        bad_parameters: list[str] = []
        for module_name in ("policy", "discriminator"):
            module = getattr(alg, module_name, None)
            if module is None or not hasattr(module, "named_parameters"):
                continue
            for name, parameter in module.named_parameters():
                if not torch.isfinite(parameter).all():
                    bad_parameters.append(f"{module_name}.{name}")
        snapshot["non_finite_parameters"] = bad_parameters
        return snapshot

    def _drain_physics_detail(self) -> dict:
        """Read the per-field report published by ``non_finite_physics``."""
        extras = getattr(getattr(self.env, "unwrapped", None), "extras", None)
        if not isinstance(extras, dict):
            return {}
        detail = extras.pop(self.non_finite_physics_detail_key, None)
        if not detail:
            return {}
        limit = self.bad_data_max_env_ids
        return {
            "fields": {
                str(name): torch.as_tensor(ids).flatten().tolist()[:limit]
                for name, ids in (detail.get("fields") or {}).items()
            },
            "max_abs": {
                str(name): torch.as_tensor(values).flatten().tolist()[:limit]
                for name, values in (detail.get("max_abs") or {}).items()
            },
        }

    def _record_bad_data_step(
        self,
        *,
        iteration: int,
        step: int,
        invalid_mask: torch.Tensor,
        sources: dict[str, torch.Tensor | None],
        tensors: dict[str, torch.Tensor | None],
        physics: dict,
        pre_step_tensors: dict[str, dict] | None = None,
    ) -> None:
        """Append one record describing the bad rows of this rollout step."""
        recorder = self.bad_data_recorder
        if recorder is None:
            return
        env_ids = invalid_mask.nonzero(as_tuple=False).flatten()
        if env_ids.numel() == 0:
            return
        source_ids = {
            name: mask.nonzero(as_tuple=False).flatten().tolist()
            for name, mask in sources.items()
            if mask is not None and bool(mask.any())
        }
        tensor_stats = dict(pre_step_tensors or {})
        tensor_stats.update(self._bad_tensor_stats(tensors, invalid_mask))
        recorder.record_step(
            iteration=iteration,
            step=step,
            env_ids=env_ids.tolist(),
            sources=source_ids,
            tensors=tensor_stats,
            physics=physics,
        )

    def _bad_tensor_stats(
        self, tensors: dict[str, torch.Tensor | None], invalid_mask: torch.Tensor
    ) -> dict[str, dict]:
        """Capture offending fields before recovery overwrites their values."""
        env_ids = invalid_mask.nonzero(as_tuple=False).flatten()
        tensor_stats: dict[str, dict] = {}
        abs_limit = getattr(self, "invalid_transition_abs_limit", None)
        for name, tensor in tensors.items():
            if tensor is None or not hasattr(tensor, "shape"):
                continue
            rows = tensor.detach()[env_ids].reshape(env_ids.numel(), -1)
            if rows.numel() == 0:
                continue
            non_finite = ~torch.isfinite(rows).all(dim=1)
            large = torch.zeros_like(non_finite)
            if abs_limit is not None:
                large = (torch.isfinite(rows) & (rows.abs() > abs_limit)).any(dim=1)
            tensor_stats[name] = {
                "max_abs": float(rows.abs().nan_to_num(nan=0.0).amax().item()),
                "rows_with_non_finite": int(non_finite.sum().item()),
                "rows_above_limit": int(large.sum().item()),
                "env_ids": env_ids[non_finite | large][: self.bad_data_max_env_ids].tolist(),
            }
        return tensor_stats

    def _finite_rows(self, *tensors) -> torch.Tensor:
        """Return rows that are finite and within the configured magnitude limit."""
        mask = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)
        abs_limit = self.invalid_transition_abs_limit
        for tensor in tensors:
            if tensor is None:
                continue
            if not hasattr(tensor, "shape") or len(tensor.shape) == 0:
                scalar_valid = torch.isfinite(tensor)
                if abs_limit is not None:
                    scalar_valid &= torch.abs(tensor) <= abs_limit
                if not bool(scalar_valid.item()):
                    mask[:] = False
                continue
            if tensor.shape[0] != self.env.num_envs:
                raise ValueError(
                    f"Expected a batched tensor with first dimension {self.env.num_envs}, "
                    f"got shape {tuple(tensor.shape)}."
                )
            tensor_valid = torch.isfinite(tensor)
            if abs_limit is not None:
                tensor_valid &= torch.abs(tensor) <= abs_limit
            mask &= tensor_valid.reshape(self.env.num_envs, -1).all(dim=1)
        return mask

    def _policy_action_out_of_range(self, actions: torch.Tensor) -> torch.Tensor:
        """Flag sampled actions beyond an optional task-specific safety limit."""
        limit = self.invalid_action_abs_limit
        if limit is None:
            return torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        return (
            ~torch.isfinite(actions) | (actions.abs() > limit)
        ).reshape(self.env.num_envs, -1).any(dim=1)

    @staticmethod
    def _normalize_without_update(normalizer, values: torch.Tensor) -> torch.Tensor:
        """Apply a normalizer without learning from a recovery-only state."""
        was_training = normalizer.training
        if was_training:
            normalizer.eval()
        try:
            return normalizer(values)
        finally:
            if was_training:
                normalizer.train()

    def _normalize_rows(
        self,
        normalizer,
        values: torch.Tensor,
        update_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize valid rows while excluding discarded rows from statistics."""
        update_mask = update_mask.to(device=values.device, dtype=torch.bool).reshape(-1)
        if update_mask.numel() != values.shape[0]:
            raise ValueError(
                f"Normalization mask has {update_mask.numel()} rows, "
                f"but values have {values.shape[0]} rows."
            )
        if bool(update_mask.all()) or not hasattr(normalizer, "update"):
            return normalizer(values)

        safe_values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).clone()
        was_training = normalizer.training
        if was_training and bool(update_mask.any()):
            normalizer.update(safe_values[update_mask])
        if was_training:
            normalizer.eval()
        try:
            normalized = normalizer(safe_values)
        finally:
            if was_training:
                normalizer.train()
        return normalized

    def _reset_envs_for_non_finite_state(self, env_ids: torch.Tensor):
        """Reset selected environments and return their fresh observation groups."""
        reset_result = self.env.unwrapped.reset(
            env_ids=env_ids.to(self.env.device), options={"recovery": True}
        )
        reset_obs, reset_extras = _unpack_obs(reset_result)
        observation_groups = reset_extras.get("observations", {})
        if "amp" not in observation_groups:
            raise KeyError("The AMP observation group is required for finite-state recovery.")
        reset_critic = observation_groups.get(self.privileged_obs_type, reset_obs)
        return (
            reset_obs.to(self.device),
            reset_critic.to(self.device),
            self._prepare_amp_observation(
                observation_groups["amp"].to(self.device)
            ),
        )

    def _reported_invalid_rows(self, infos: dict) -> torch.Tensor:
        """Read the environment-provided per-row invalid-transition mask."""
        mask = infos.get(self.invalid_transition_mask_key)
        if mask is None:
            return torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool).reshape(-1)
        if mask.numel() != self.env.num_envs:
            raise ValueError(
                f"Expected '{self.invalid_transition_mask_key}' to contain "
                f"{self.env.num_envs} rows, got {mask.numel()}."
            )
        return mask

    def _replace_observation_rows(
        self,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor,
        amp_obs: torch.Tensor,
        env_ids: torch.Tensor,
        *,
        observations_are_normalized: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replace selected rows with a finite, per-environment reset state."""
        if env_ids.numel() == 0:
            return obs, privileged_obs, amp_obs

        env_ids = env_ids.to(self.device, dtype=torch.long)
        reset_obs, reset_critic, reset_amp_obs = self._reset_envs_for_non_finite_state(env_ids)

        # A reset should be finite. Sanitizing the returned rows keeps a malformed
        # sensor from immediately re-entering the policy or normalizer; the row is
        # still marked invalid for this transition and will be reset again if needed.
        reset_obs_rows = torch.nan_to_num(reset_obs[env_ids], nan=0.0, posinf=0.0, neginf=0.0)
        reset_critic_rows = torch.nan_to_num(reset_critic[env_ids], nan=0.0, posinf=0.0, neginf=0.0)
        reset_amp_rows = torch.nan_to_num(reset_amp_obs[env_ids], nan=0.0, posinf=0.0, neginf=0.0)

        if observations_are_normalized:
            reset_obs_rows = self._normalize_without_update(
                self.obs_normalizer, reset_obs_rows
            )
            if self.privileged_obs_type is not None:
                reset_critic_rows = self._normalize_without_update(
                    self.privileged_obs_normalizer, reset_critic_rows
                )
            else:
                reset_critic_rows = reset_obs_rows

        obs = obs.clone()
        privileged_obs = privileged_obs.clone()
        amp_obs = amp_obs.clone()
        obs[env_ids] = reset_obs_rows
        privileged_obs[env_ids] = reset_critic_rows
        amp_obs[env_ids] = reset_amp_rows
        return obs, privileged_obs, amp_obs

    def _update_observation_groups(
        self,
        infos: dict,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor,
        amp_obs: torch.Tensor,
    ) -> None:
        """Keep the legacy info observation groups aligned with replaced rows."""
        observation_groups = infos.setdefault("observations", {})
        observation_groups["amp"] = amp_obs
        if self.privileged_obs_type is not None:
            observation_groups[self.privileged_obs_type] = privileged_obs

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # check if teacher is loaded
        if self.training_type == "distillation" and not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        obs, extras = _unpack_obs(self.env.get_observations())
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        amp_obs = extras["observations"]["amp"]
        obs, privileged_obs, amp_obs = obs.to(self.device), privileged_obs.to(self.device), amp_obs.to(self.device)
        amp_obs = self._prepare_amp_observation(amp_obs)
        observations_are_normalized = False
        self.train_mode()  # switch to train mode (for dropout for example)
        if self.empirical_normalization and self.cfg.get("normalize_initial_observations", False):
            # On resume the first observation needs the same coordinate system
            # as every subsequent rollout step and the loaded policy weights.
            obs = self._normalize_without_update(self.obs_normalizer, obs)
            privileged_obs = self._normalize_without_update(
                self.privileged_obs_normalizer, privileged_obs
            )
            observations_are_normalized = True

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
            # TODO: Do we need to synchronize empirical normalizers?
            #   Right now: No, because they all should converge to the same values "asymptotically".

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            self._on_learning_iteration(it)
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for step_index in range(self.num_steps_per_env):
                    pre_step_tensors = {}
                    pre_step_invalid = torch.zeros(
                        self.env.num_envs, dtype=torch.bool, device=self.device
                    )

                    # Recover a corrupted state before asking the policy for an
                    # action. This also prevents a NaN action from being sent to
                    # the simulator on the next line.
                    if self.drop_non_finite_transitions:
                        current_valid = self._finite_rows(obs, privileged_obs, amp_obs)
                        pre_step_invalid = ~current_valid
                        if pre_step_invalid.any():
                            if self.bad_data_recorder is not None:
                                pre_step_tensors.update(self._bad_tensor_stats(
                                    {"pre_step/actor_obs": obs,
                                     "pre_step/critic_obs": privileged_obs,
                                     "pre_step/amp_obs": amp_obs}, pre_step_invalid
                                ))
                            current_bad_ids = pre_step_invalid.nonzero(as_tuple=False).flatten()
                            obs, privileged_obs, amp_obs = self._replace_observation_rows(
                                obs,
                                privileged_obs,
                                amp_obs,
                                current_bad_ids,
                                observations_are_normalized=observations_are_normalized,
                            )

                    # Sample actions
                    actions = self.alg.act(obs, privileged_obs, amp_obs)

                    if self.drop_non_finite_transitions:
                        action_limit_invalid = self._policy_action_out_of_range(actions)
                        policy_valid = self._finite_rows(
                            self.alg.transition.observations,
                            self.alg.transition.privileged_observations,
                            self.alg.transition.actions,
                            self.alg.transition.values,
                            self.alg.transition.actions_log_prob,
                            self.alg.transition.action_mean,
                            self.alg.transition.action_sigma,
                            self.alg.amp_transition.observations,
                        )
                        policy_valid &= ~action_limit_invalid
                        policy_invalid = ~policy_valid
                        new_policy_bad = policy_invalid & ~pre_step_invalid
                        if self.bad_data_recorder is not None and bool(policy_invalid.any()):
                            pre_step_tensors.update(self._bad_tensor_stats(
                                {"policy/actions": self.alg.transition.actions,
                                 "policy/values": self.alg.transition.values,
                                 "policy/log_prob": self.alg.transition.actions_log_prob,
                                 "policy/action_mean": self.alg.transition.action_mean,
                                 "policy/action_sigma": self.alg.transition.action_sigma},
                                policy_invalid,
                            ))
                        if new_policy_bad.any():
                            new_policy_bad_ids = new_policy_bad.nonzero(as_tuple=False).flatten()
                            obs, privileged_obs, amp_obs = self._replace_observation_rows(
                                obs,
                                privileged_obs,
                                amp_obs,
                                new_policy_bad_ids,
                                observations_are_normalized=observations_are_normalized,
                            )
                            # Keep the discarded row finite until storage applies
                            # its mask. It must remain invalid even after recovery.
                            self.alg.transition.observations[new_policy_bad_ids] = obs[new_policy_bad_ids]
                            self.alg.transition.privileged_observations[new_policy_bad_ids] = privileged_obs[
                                new_policy_bad_ids
                            ]
                            self.alg.amp_transition.observations[new_policy_bad_ids] = amp_obs[new_policy_bad_ids]
                        pre_step_invalid |= policy_invalid
                        actions = actions.clone()
                        actions[pre_step_invalid] = 0.0

                    # ``env.extras`` persists across steps in mjlab. Clear the
                    # previous report so a task without a fresh report cannot
                    # accidentally invalidate the next transition.
                    if self.drop_non_finite_transitions and hasattr(self.env.unwrapped, "extras"):
                        self.env.unwrapped.extras.pop(self.invalid_transition_mask_key, None)

                    # Step the environment
                    obs, rewards, dones, infos = _unpack_step(*self.env.step(actions.to(self.env.device)))
                    next_amp_obs = infos["observations"]["amp"]
                    next_privileged_obs = infos["observations"].get(self.privileged_obs_type, obs)
                    # Move to device
                    obs, rewards, dones, next_amp_obs, next_privileged_obs = (
                        obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                        next_amp_obs.to(self.device),
                        next_privileged_obs.to(self.device),
                    )
                    next_amp_obs = self._prepare_amp_observation(next_amp_obs)

                    if self.drop_non_finite_transitions:
                        reported_invalid = self._reported_invalid_rows(infos)
                        post_step_valid = self._finite_rows(
                            obs, next_privileged_obs, next_amp_obs, rewards
                        )
                        if self.invalid_transition_abs_limit is not None:
                            large_value_mask = torch.zeros_like(post_step_valid)
                            for tensor in (obs, next_privileged_obs, next_amp_obs, rewards):
                                large_value_mask |= (
                                    torch.isfinite(tensor)
                                    & (torch.abs(tensor) > self.invalid_transition_abs_limit)
                                ).reshape(self.env.num_envs, -1).any(dim=1)
                            infos.setdefault("log", {})[
                                "Metrics/large_value_transition_envs"
                            ] = large_value_mask.sum().to(dtype=torch.float32)
                        invalid_mask = pre_step_invalid | reported_invalid | ~post_step_valid

                        # Record which rows - and which physics field - forced
                        # the discard, so an unexpected stop can be explained
                        # afterwards.  The record is flushed immediately.
                        if self.bad_data_recorder is not None:
                            physics_detail = self._drain_physics_detail()
                            if bool(invalid_mask.any()):
                                self._record_bad_data_step(
                                    iteration=it,
                                    step=step_index,
                                    invalid_mask=invalid_mask,
                                    sources={
                                        "pre_step": pre_step_invalid,
                                        "action_limit": action_limit_invalid,
                                        "reported": reported_invalid,
                                        "post_step": ~post_step_valid,
                                    },
                                    tensors={"obs": obs, "critic_obs": next_privileged_obs,
                                             "amp_obs": next_amp_obs, "reward": rewards},
                                    physics=physics_detail,
                                    pre_step_tensors=pre_step_tensors,
                                )

                        # A termination term normally causes mjlab to reset the
                        # reported rows itself. Only rows that were not reset by
                        # that path need a manual single-environment reset here.
                        auto_reset = bool(getattr(self.env.unwrapped.cfg, "auto_reset", True))
                        manual_reset_mask = ~post_step_valid | (reported_invalid & (dones == 0))
                        if not auto_reset:
                            manual_reset_mask |= reported_invalid
                        if manual_reset_mask.any():
                            manual_reset_ids = manual_reset_mask.nonzero(as_tuple=False).flatten()
                            obs, next_privileged_obs, next_amp_obs = self._replace_observation_rows(
                                obs,
                                next_privileged_obs,
                                next_amp_obs,
                                manual_reset_ids,
                                observations_are_normalized=False,
                            )
                    else:
                        invalid_mask = torch.zeros(
                            self.env.num_envs, dtype=torch.bool, device=self.device
                        )

                    # Keep the legacy info observation groups synchronized with
                    # any rows recovered after env.step().
                    self._update_observation_groups(
                        infos, obs, next_privileged_obs, next_amp_obs
                    )

                    # perform normalization
                    normalization_valid = ~invalid_mask if self.drop_non_finite_transitions else torch.ones(
                        self.env.num_envs, dtype=torch.bool, device=self.device
                    )
                    obs = self._normalize_rows(
                        self.obs_normalizer, obs, normalization_valid
                    )
                    if self.privileged_obs_type is not None:
                        privileged_obs = self._normalize_rows(
                            self.privileged_obs_normalizer,
                            next_privileged_obs,
                            normalization_valid,
                        )
                    else:
                        privileged_obs = obs
                    observations_are_normalized = True

                    if self.drop_non_finite_transitions:
                        normalized_valid = self._finite_rows(obs, privileged_obs)
                        invalid_mask |= ~normalized_valid
                        if (~normalized_valid).any():
                            obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
                            privileged_obs = torch.nan_to_num(
                                privileged_obs, nan=0.0, posinf=0.0, neginf=0.0
                            )

                    # Invalid rows are terminal for PPO bookkeeping, but are not
                    # timeout bootstraps. Ordinary task terminations remain valid.
                    dones = dones.clone()
                    if self.drop_non_finite_transitions:
                        dones[invalid_mask] = 1
                        if "time_outs" in infos:
                            infos["time_outs"] = infos["time_outs"].to(self.device).clone()
                            infos["time_outs"][invalid_mask] = False

                    # Account for terminal state transitions
                    # mjlab auto-resets before computing obs, so post-reset amp obs
                    # belong to the new episode. Use pre-step amp_obs as the best
                    # approximation of the terminal amp observation.
                    next_amp_obs_with_term = torch.clone(next_amp_obs)
                    reset_env_ids = (dones > 0).nonzero(as_tuple=False).flatten()
                    if len(reset_env_ids) > 0:
                        next_amp_obs_with_term[reset_env_ids] = amp_obs[reset_env_ids]

                    if self.drop_non_finite_transitions:
                        amp_input_valid = self._finite_rows(
                            amp_obs, next_amp_obs_with_term, rewards
                        )
                        invalid_mask |= ~amp_input_valid
                        dones[~amp_input_valid] = 1
                        if "time_outs" in infos:
                            infos["time_outs"][~amp_input_valid] = False

                        amp_safe_mask = invalid_mask | ~amp_input_valid
                        if amp_safe_mask.any():
                            safe_amp_obs = amp_obs.clone()
                            safe_next_amp_obs = next_amp_obs_with_term.clone()
                            safe_rewards = rewards.clone()
                            safe_amp_obs[amp_safe_mask] = 0.0
                            safe_next_amp_obs[amp_safe_mask] = 0.0
                            safe_rewards[amp_safe_mask] = 0.0
                            amp_reward_inputs = (
                                safe_amp_obs,
                                safe_next_amp_obs,
                                safe_rewards,
                            )
                        else:
                            amp_reward_inputs = (amp_obs, next_amp_obs_with_term, rewards)
                    else:
                        amp_reward_inputs = (amp_obs, next_amp_obs_with_term, rewards)
                    task_rewards = rewards.clone()
                    rewards = self.alg.discriminator.predict_amp_reward(
                        *amp_reward_inputs, normalizer=self.alg.amp_normalizer
                    )[0]

                    # Recovery datasets can opt into AMP supervision here;
                    # locomotion-only tasks retain their task-side rewards.
                    rewards = self._apply_delayed_reset_reward(
                        rewards, task_rewards, infos
                    )

                    if self.drop_non_finite_transitions:
                        amp_reward_invalid = ~self._finite_rows(rewards)
                        invalid_mask |= amp_reward_invalid
                        dones[amp_reward_invalid] = 1
                        if "time_outs" in infos:
                            infos["time_outs"][amp_reward_invalid] = False

                        # Do not reset a row twice when the environment termination
                        # term or an earlier state check already handled it.
                        amp_reset_mask = amp_reward_invalid & ~(
                            pre_step_invalid | reported_invalid | ~post_step_valid
                        )
                        if amp_reset_mask.any():
                            amp_reset_ids = amp_reset_mask.nonzero(as_tuple=False).flatten()
                            obs, privileged_obs, next_amp_obs = self._replace_observation_rows(
                                obs,
                                privileged_obs,
                                next_amp_obs,
                                amp_reset_ids,
                                observations_are_normalized=True,
                            )
                            self._update_observation_groups(
                                infos, obs, privileged_obs, next_amp_obs
                            )

                        if invalid_mask.any():
                            rewards = torch.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
                            rewards[invalid_mask] = 0.0
                        next_amp_obs_with_term = torch.clone(next_amp_obs)
                        reset_env_ids = (dones > 0).nonzero(as_tuple=False).flatten()
                        if len(reset_env_ids) > 0:
                            next_amp_obs_with_term[reset_env_ids] = amp_obs[reset_env_ids]
                        if not torch.isfinite(next_amp_obs_with_term).all():
                            next_amp_obs_with_term = torch.nan_to_num(
                                next_amp_obs_with_term, nan=0.0, posinf=0.0, neginf=0.0
                            )

                    amp_obs = torch.clone(next_amp_obs)
                    self.alg.process_env_step(
                        rewards,
                        dones,
                        infos,
                        next_amp_obs_with_term,
                        valid_mask=(~invalid_mask if self.drop_non_finite_transitions else None),
                    )

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        # A reset caused by a discarded row can contain partial
                        # episode statistics from the corrupted state. Preserve
                        # per-step metrics, but omit aggregate Episode_* values
                        # when a mixed valid/invalid reset makes their source rows
                        # inseparable.
                        step_info = infos.get("episode", infos.get("log"))
                        if step_info is not None:
                            if self.drop_non_finite_transitions and invalid_mask.any():
                                step_info = {
                                    key: value
                                    for key, value in step_info.items()
                                    if not key.startswith("Episode_")
                                }
                            if step_info:
                                ep_infos.append(step_info)
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        episode_done_mask = dones > 0
                        if self.drop_non_finite_transitions:
                            episode_done_mask &= ~invalid_mask
                        new_ids = episode_done_mask.nonzero(as_tuple=False)
                        if new_ids.numel() > 0:
                            rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        all_done_ids = (dones > 0).nonzero(as_tuple=False).flatten()
                        cur_reward_sum[all_done_ids] = 0
                        cur_episode_length[all_done_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            if new_ids.numel() > 0:
                                erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                                irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[all_done_ids] = 0
                            cur_ireward_sum[all_done_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # compute returns
                if self.training_type == "rl":
                    self.alg.compute_returns(privileged_obs)

            # update policy
            loss_dict = self.alg.update()
            # By default (g1/instinct_rl style) keep PyTorch's cached blocks so
            # device memory stays flat.  The legacy behavior returned them to
            # the driver every iteration to give the mujoco_warp CCD temporaries
            # room to allocate, but that makes nvidia-smi memory oscillate and
            # still OOM'd at the Warp CUDA graph launch.  With a graph-pool
            # warmup before training the pool never needs to grow, so the
            # per-iteration empty_cache is unnecessary.
            if self.cfg.get("empty_cache_every_iteration", False):
                torch.cuda.empty_cache()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # separate logging for intrinsic and extrinsic rewards
            if self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            if self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time / (locs['it'] - locs['start_iter'] + 1) * (
                               locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])))}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "discriminator_state_dict": self.alg.discriminator.state_dict(),
            "amp_normalizer": self.alg.amp_normalizer,
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()

        # save model
        torch.save(saved_dict, path)

        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)

        # -- Load model (support both native and mjlab v5 checkpoint formats)
        if "model_state_dict" in loaded_dict:
            # Native rsl_rl format: single combined state dict
            resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        elif "actor_state_dict" in loaded_dict:
            # mjlab v5 format: separate actor/critic dicts with mlp.* keys
            from collections import OrderedDict
            merged = OrderedDict()
            for k, v in loaded_dict["actor_state_dict"].items():
                new_key = k.replace("mlp.", "actor.", 1) if k.startswith("mlp.") else k
                merged[new_key] = v
            if "critic_state_dict" in loaded_dict:
                for k, v in loaded_dict["critic_state_dict"].items():
                    new_key = k.replace("mlp.", "critic.", 1) if k.startswith("mlp.") else k
                    merged[new_key] = v
            # map distribution.std_param -> std
            if "distribution.std_param" in merged:
                merged["std"] = merged.pop("distribution.std_param")
            resumed_training = self.alg.policy.load_state_dict(merged, strict=False)
        else:
            raise KeyError(f"Checkpoint has no recognized model keys. Found: {list(loaded_dict.keys())}")

        # -- Load discriminator if present
        if "discriminator_state_dict" in loaded_dict:
            self.alg.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
        if "amp_normalizer" in loaded_dict:
            self.alg.amp_normalizer = loaded_dict["amp_normalizer"]
        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                # if the training is not resumed but a model is loaded, this run must be distillation training following
                # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
                # is not loaded, as the observation space could differ from the previous rl training.
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)

            def _normed_inference(x):
                if hasattr(x, "keys"):
                    actor_key = "actor" if "actor" in x.keys() else "policy"
                    x = x[actor_key]
                return self.alg.policy.act_inference(self.obs_normalizer(x))

            policy = _normed_inference
        else:

            def _plain_inference(x):
                if hasattr(x, "keys"):
                    actor_key = "actor" if "actor" in x.keys() else "policy"
                    x = x[actor_key]
                return self.alg.policy.act_inference(x)

            policy = _plain_inference
        return policy

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        self.alg.discriminator.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.privileged_obs_normalizer.train()

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        self.alg.discriminator.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.privileged_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)
