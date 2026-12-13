"""Three-stage SETTLE RL (teacher -> adapt -> finetune) on AMP-mjlab-pt2's rsl_rl."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic, EmpiricalNormalization
from rsl_rl.runners.on_policy_runner import (
  OnPolicyRunner,
  _migrate_train_cfg,
  _unpack_obs,
)
from rsl_rl.utils import resolve_nn_activation

Stage = Literal["teacher", "adapt", "finetune"]
STAGES: tuple[Stage, ...] = ("teacher", "adapt", "finetune")
TASKS: dict[Stage, str] = {
  "teacher": "PT2_settle_teacher",
  "adapt": "PT2_settle_adapt",
  "finetune": "PT2_settle_finetune",
}


def _build_mlp(
  in_dim: int,
  out_dim: int,
  hidden_dims: tuple[int, ...] | list[int],
  activation: str = "elu",
) -> nn.Sequential:
  act = resolve_nn_activation(activation)
  layers: list[nn.Module] = []
  prev = in_dim
  for h in hidden_dims:
    layers.append(nn.Linear(prev, h))
    layers.append(act)
    prev = h
  layers.append(nn.Linear(prev, out_dim))
  return nn.Sequential(*layers)


class SettleActorCritic(ActorCritic):
  """Actor-Critic with privileged teacher encoder and proprioceptive adapt encoder."""

  latent_dim = 64

  def __init__(
    self,
    num_actor_obs: int,
    num_critic_obs: int,
    num_actions: int,
    *,
    stage: Stage = "teacher",
    actor_hidden_dims=(512, 256, 128),
    critic_hidden_dims=(512, 256, 128),
    activation: str = "elu",
    init_noise_std: float = 0.8,
    noise_std_type: str = "scalar",
    **kwargs,
  ):
    # Initialize base ActorCritic with actor input = obs + latent_dim.
    super().__init__(
      num_actor_obs + self.latent_dim,
      num_critic_obs,
      num_actions,
      actor_hidden_dims=list(actor_hidden_dims),
      critic_hidden_dims=list(critic_hidden_dims),
      activation=activation,
      init_noise_std=init_noise_std,
      noise_std_type=noise_std_type,
      **kwargs,
    )
    self.stage: Stage = stage
    self.num_actor_obs = num_actor_obs
    self.num_critic_obs = num_critic_obs
    # LayerNorm prevents teacher latent collapse (learned from YiDong/GENTLE sb_mjlab).
    self.teacher_encoder = nn.Sequential(
      _build_mlp(num_critic_obs, self.latent_dim, (256, 128), activation),
      nn.LayerNorm(self.latent_dim),
    )
    self.adapt_encoder = nn.Sequential(
      _build_mlp(num_actor_obs, self.latent_dim, (256, 128), activation),
      nn.LayerNorm(self.latent_dim),
    )

  def teacher_latent(self, critic_obs: torch.Tensor) -> torch.Tensor:
    return self.teacher_encoder(critic_obs)

  def student_latent(self, obs: torch.Tensor) -> torch.Tensor:
    return self.adapt_encoder(obs)

  def _actor_input(
    self, obs: torch.Tensor, critic_obs: torch.Tensor | None = None
  ) -> torch.Tensor:
    if self.stage == "teacher":
      if critic_obs is None:
        raise ValueError("Teacher stage requires critic_obs to compute privileged latent.")
      latent = self.teacher_latent(critic_obs)
    else:
      latent = self.student_latent(obs)
    return torch.cat((obs, latent), dim=-1)

  def update_distribution(
    self, observations: torch.Tensor, critic_observations: torch.Tensor | None = None
  ) -> None:
    mean = self.actor(self._actor_input(observations, critic_observations))
    if self.noise_std_type == "scalar":
      std = torch.clamp_min(self.std, 1.0e-6).expand_as(mean)
    elif self.noise_std_type == "log":
      std = torch.clamp_min(torch.exp(self.log_std), 1.0e-6).expand_as(mean)
    else:
      raise ValueError(f"Unknown noise_std_type: {self.noise_std_type}")
    self.distribution = Normal(mean, std)

  def act(
    self,
    observations: torch.Tensor,
    critic_observations: torch.Tensor | None = None,
    **kwargs,
  ) -> torch.Tensor:
    del kwargs
    self.update_distribution(observations, critic_observations)
    return self.distribution.sample()

  def act_inference(
    self,
    observations: torch.Tensor,
    critic_observations: torch.Tensor | None = None,
  ) -> torch.Tensor:
    return self.actor(self._actor_input(observations, critic_observations))


class SettleExport(nn.Module):
  """Self-contained export module (normalizer + encoder + actor MLP)."""

  def __init__(
    self,
    policy: SettleActorCritic,
    obs_normalizer: nn.Module,
    privileged_obs_normalizer: nn.Module,
  ):
    super().__init__()
    self.is_teacher = policy.stage == "teacher"
    self.public_dim = policy.num_actor_obs
    self.private_dim = policy.num_critic_obs
    self.input_size = self.public_dim + (self.private_dim if self.is_teacher else 0)
    self.obs_normalizer = copy.deepcopy(obs_normalizer).cpu().eval()
    self.private_normalizer = (
      copy.deepcopy(privileged_obs_normalizer).cpu().eval()
      if self.is_teacher
      else nn.Identity()
    )
    self.encoder = (
      copy.deepcopy(
        policy.teacher_encoder if self.is_teacher else policy.adapt_encoder
      )
      .cpu()
      .eval()
    )
    self.actor = copy.deepcopy(policy.actor).cpu().eval()

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    proprio = self.obs_normalizer(obs[:, : self.public_dim])
    if self.is_teacher:
      enc_in = self.private_normalizer(obs[:, self.public_dim :])
    else:
      enc_in = proprio
    latent = self.encoder(enc_in)
    return self.actor(torch.cat((proprio, latent), dim=-1))


class SettlePPO(PPO):
  """Three-stage PPO + latent adaptation with action-std clamping."""

  max_action_std = 0.60
  min_action_std = 0.15

  def __init__(self, policy: SettleActorCritic, **kwargs):
    super().__init__(policy, **kwargs)
    self.settle_policy: SettleActorCritic = policy
    # Keep PPO optimizer disjoint from adapt_encoder during teacher stage.
    if policy.stage == "teacher":
      ppo_params = [
        p
        for name, p in policy.named_parameters()
        if not name.startswith("adapt_encoder.")
      ]
    elif policy.stage == "finetune":
      ppo_params = [
        p
        for name, p in policy.named_parameters()
        if not name.startswith("teacher_encoder.")
      ]
    else:
      ppo_params = list(policy.parameters())
    self.optimizer = optim.Adam(ppo_params, lr=self.learning_rate)
    self.adapt_optimizer = optim.Adam(policy.adapt_encoder.parameters(), lr=3e-4)
    if policy.stage == "adapt":
      self.learning_rate = self.adapt_optimizer.param_groups[0]["lr"]

  def _clamp_action_std(self) -> None:
    with torch.no_grad():
      if self.settle_policy.noise_std_type == "scalar":
        self.settle_policy.std.clamp_(self.min_action_std, self.max_action_std)
      else:
        lo = torch.log(torch.tensor(self.min_action_std, device=self.device)).item()
        hi = torch.log(torch.tensor(self.max_action_std, device=self.device)).item()
        self.settle_policy.log_std.clamp_(lo, hi)

  def act(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
    self.transition.actions = self.settle_policy.act(obs, critic_obs).detach()
    self.transition.values = self.settle_policy.evaluate(critic_obs).detach()
    self.transition.actions_log_prob = self.settle_policy.get_actions_log_prob(
      self.transition.actions
    ).detach()
    self.transition.action_mean = self.settle_policy.action_mean.detach()
    self.transition.action_sigma = self.settle_policy.action_std.detach()
    self.transition.observations = obs
    self.transition.privileged_observations = critic_obs
    return self.transition.actions

  def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
    if self.settle_policy.stage != "adapt":
      super().compute_returns(last_critic_obs)

  def _ppo_update(self) -> dict[str, float]:
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    generator = self.storage.mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    )
    for (
      obs_batch,
      critic_obs_batch,
      actions_batch,
      target_values_batch,
      advantages_batch,
      returns_batch,
      old_actions_log_prob_batch,
      old_mu_batch,
      old_sigma_batch,
      _hid_states_batch,
      _masks_batch,
      _rnd_state_batch,
    ) in generator:
      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          advantages_batch = (advantages_batch - advantages_batch.mean()) / (
            advantages_batch.std() + 1e-8
          )

      self.settle_policy.act(obs_batch, critic_obs_batch)
      actions_log_prob_batch = self.settle_policy.get_actions_log_prob(actions_batch)
      value_batch = self.settle_policy.evaluate(critic_obs_batch)
      mu_batch = self.settle_policy.action_mean
      sigma_batch = self.settle_policy.action_std
      entropy_batch = self.settle_policy.entropy

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = torch.sum(
            torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
            + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
            / (2.0 * torch.square(sigma_batch))
            - 0.5,
            dim=-1,
          )
          kl_mean = torch.mean(kl)
          if kl_mean > self.desired_kl * 2.0:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
          elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      ratio = torch.exp(
        actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
      )
      surrogate = -torch.squeeze(advantages_batch) * ratio
      surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      if self.use_clipped_value_loss:
        value_clipped = target_values_batch + (
          value_batch - target_values_batch
        ).clamp(-self.clip_param, self.clip_param)
        value_losses = (value_batch - returns_batch).pow(2)
        value_losses_clipped = (value_clipped - returns_batch).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (returns_batch - value_batch).pow(2).mean()

      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy_batch.mean()
      )
      self.optimizer.zero_grad()
      loss.backward()
      nn.utils.clip_grad_norm_(self.settle_policy.parameters(), self.max_grad_norm)
      self.optimizer.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy_batch.mean().item()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    self.storage.clear()
    self._clamp_action_std()
    return {
      "value_function": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
    }

  def update(self) -> dict[str, float]:
    stage = self.settle_policy.stage
    if stage == "finetune":
      return self._ppo_update()

    # Pretrain adapt_encoder on teacher rollouts (1 epoch), or distill on student
    # rollouts during adapt (num_learning_epochs) with policy/teacher/critic frozen.
    loss_sum = torch.zeros((), device=self.device)
    batches = 0
    epochs = 1 if stage == "teacher" else self.num_learning_epochs
    for batch in self.storage.mini_batch_generator(self.num_mini_batches, epochs):
      obs_batch, critic_obs_batch = batch[0], batch[1]
      with torch.no_grad():
        target = self.settle_policy.teacher_latent(critic_obs_batch)
      pred = self.settle_policy.student_latent(obs_batch)
      loss = torch.nn.functional.mse_loss(pred, target)
      self.adapt_optimizer.zero_grad()
      loss.backward()
      nn.utils.clip_grad_norm_(
        self.settle_policy.adapt_encoder.parameters(), self.max_grad_norm
      )
      self.adapt_optimizer.step()
      loss_sum += loss.detach()
      batches += 1

    stats: dict[str, float] = {"latent_mse": (loss_sum / max(batches, 1)).item()}
    if stage == "adapt":
      self.storage.clear()
    else:
      stats.update(self._ppo_update())
    return stats


class SettleRunner(OnPolicyRunner):
  """Runner for PT2 SETTLE 3-stage training, stage-checked checkpoints, and ONNX export."""

  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device="cpu"):
    train_cfg = copy.deepcopy(train_cfg)
    stage: Stage = (
      train_cfg.get("actor", {}).get("stage")
      or train_cfg.get("policy", {}).get("stage")
      or "teacher"
    )
    if "actor" in train_cfg:
      train_cfg["actor"].pop("stage", None)
    _migrate_train_cfg(train_cfg)
    self.stage: Stage = stage
    self.cfg = train_cfg
    self.alg_cfg = train_cfg["algorithm"]
    self.policy_cfg = train_cfg["policy"]
    self.policy_cfg.pop("class_name", None)
    self.policy_cfg.pop("stage", None)
    self.alg_cfg.pop("class_name", None)
    self.device = device
    self.env = env
    self._configure_multi_gpu()
    self.training_type = "rl"

    obs, extras = _unpack_obs(self.env.get_observations())
    num_obs = obs.shape[1]
    if "critic" not in extras["observations"]:
      raise ValueError("PT2 SETTLE requires 'critic' privileged observations.")
    self.privileged_obs_type = "critic"
    num_privileged_obs = extras["observations"]["critic"].shape[1]

    policy = SettleActorCritic(
      num_obs,
      num_privileged_obs,
      self.env.num_actions,
      stage=self.stage,
      **self.policy_cfg,
    ).to(self.device)

    self.alg = SettlePPO(
      policy, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg
    )
    self.num_steps_per_env = self.cfg["num_steps_per_env"]
    self.save_interval = self.cfg["save_interval"]
    self.empirical_normalization = self.cfg["empirical_normalization"]
    if self.empirical_normalization:
      self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(
        self.device
      )
      self.privileged_obs_normalizer = EmpiricalNormalization(
        shape=[num_privileged_obs], until=1.0e8
      ).to(self.device)
    else:
      self.obs_normalizer = nn.Identity().to(self.device)
      self.privileged_obs_normalizer = nn.Identity().to(self.device)

    self.alg.init_storage(
      self.training_type,
      self.env.num_envs,
      self.num_steps_per_env,
      [num_obs],
      [num_privileged_obs],
      [self.env.num_actions],
    )
    self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
    self.log_dir = log_dir
    self.writer = None
    self.tot_timesteps = 0
    self.tot_time = 0
    self.current_learning_iteration = 0
    self.git_status_repos = []

  def train_mode(self) -> None:
    super().train_mode()
    # Keep teacher's input normalization frozen in adapt & finetune.
    if self.stage != "teacher" and self.empirical_normalization:
      self.obs_normalizer.eval()
      self.privileged_obs_normalizer.eval()
    if self.stage == "adapt":
      self.alg.policy.critic.eval()

  def save(self, path: str, infos=None) -> None:
    saved_dict = {
      "model_state_dict": self.alg.policy.state_dict(),
      "optimizer_state_dict": self.alg.optimizer.state_dict(),
      "adapt_optimizer_state_dict": self.alg.adapt_optimizer.state_dict(),
      "iter": self.current_learning_iteration,
      "infos": {**(infos or {}), "settle_stage": self.stage},
    }
    if self.empirical_normalization:
      saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
      saved_dict["privileged_obs_norm_state_dict"] = (
        self.privileged_obs_normalizer.state_dict()
      )
    torch.save(saved_dict, path)

  def load(
    self,
    path: str,
    load_optimizer: bool = True,
    *,
    stage_transfer: bool = False,
  ):
    loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
    source = (loaded_dict.get("infos") or {}).get("settle_stage")
    if source != self.stage and not stage_transfer:
      raise ValueError(
        f"{self.stage} policy requires a {self.stage} checkpoint, received {source!r}"
      )
    self.alg.policy.load_state_dict(loaded_dict["model_state_dict"], strict=True)
    if self.empirical_normalization:
      self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
      self.privileged_obs_normalizer.load_state_dict(
        loaded_dict["privileged_obs_norm_state_dict"]
      )
    if load_optimizer and not stage_transfer:
      self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
      if "adapt_optimizer_state_dict" in loaded_dict:
        self.alg.adapt_optimizer.load_state_dict(
          loaded_dict["adapt_optimizer_state_dict"]
        )
      if self.stage == "adapt":
        self.alg.learning_rate = self.alg.adapt_optimizer.param_groups[0]["lr"]
    if not stage_transfer:
      self.current_learning_iteration = loaded_dict["iter"]
    return loaded_dict.get("infos")

  def get_inference_policy(self, device=None):
    self.eval_mode()
    if device is not None:
      self.alg.policy.to(device)
      self.obs_normalizer.to(device)
      self.privileged_obs_normalizer.to(device)

    def _infer(x):
      if hasattr(x, "keys"):
        actor_key = "actor" if "actor" in x.keys() else "policy"
        obs = self.obs_normalizer(x[actor_key])
        if self.stage == "teacher":
          critic_obs = self.privileged_obs_normalizer(x["critic"])
          return self.alg.policy.act_inference(obs, critic_obs)
        return self.alg.policy.act_inference(obs)
      return self.alg.policy.act_inference(self.obs_normalizer(x))

    return _infer

  def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx") -> None:
    os.makedirs(path, exist_ok=True)
    exporter = SettleExport(
      self.alg.policy, self.obs_normalizer, self.privileged_obs_normalizer
    )
    exporter.eval()
    dummy = torch.zeros(1, exporter.input_size)
    torch.onnx.export(
      exporter,
      dummy,
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      input_names=["obs"],
      output_names=["actions"],
      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    )


@dataclass
class SettleActorCfg(RslRlModelCfg):
  stage: Stage = "teacher"


def pt2_settle_ppo_cfg(stage: Stage) -> RslRlOnPolicyRunnerCfg:
  """Return PPO + latent adaptation config for one PT2 SETTLE stage."""
  return RslRlOnPolicyRunnerCfg(
    actor=SettleActorCfg(
      stage=stage,
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.8,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=1e-3 if stage == "teacher" else 3e-4,
      desired_kl=0.02,
      entropy_coef=0.0025 if stage == "teacher" else 0.001,
      gamma=0.99,
      lam=0.95,
      num_learning_epochs=5,
      num_mini_batches=4,
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      max_grad_norm=1.0,
      schedule="adaptive",
    ),
    num_steps_per_env=24,
    clip_actions=None,
    logger="tensorboard",
    experiment_name=f"pt2_settle_{stage}",
    save_interval=500,
    max_iterations=30_000 if stage == "teacher" else (10_000 if stage == "adapt" else 20_000),
    upload_model=False,
  )
