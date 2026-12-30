"""Three-stage SETTLE RL (teacher -> adapt -> finetune) with optional lower-body AMP."""

from __future__ import annotations

import copy
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from torch import nn, optim
from torch.distributions import Normal

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic, Discriminator, EmpiricalNormalization
from rsl_rl.runners.on_policy_runner import (
  OnPolicyRunner,
  _migrate_train_cfg,
  _unpack_obs,
  _unpack_step,
)
from rsl_rl.storage import ReplayBuffer
from rsl_rl.utils import AMPLoader, Normalizer, resolve_nn_activation, store_code_state
from src import SRC_PATH
from src.tasks.amp_loco.config.pt2_gait.pt2_base.constants import PT2_ANCHOR_NAME
from src.tasks.settle.amp import SettleAMPLoader
from src.tasks.settle.env_cfg import PT2_LOWER_AMP_BODY_NAMES
from src.tasks.settle.gait import step_metrics
from src.tasks.settle.symmetry import SettleMirrorHelper

# Walk-only lower-body AMP motion library (excludes 0.8-1.23 m/s running clips
# 127_04/127_06/C12_run/C17_run so AMP never rewards 2x-speed forward lunging).
PT2_SETTLE_MOTION_DIR = str(
  Path(SRC_PATH) / "assets" / "motions" / "pt2" / "pt2_settle_walk"
)

Stage = Literal["teacher", "adapt", "finetune"]
AdaptEncoderType = Literal["tcn", "mlp"]
FinetuneEncoderMode = Literal["detach", "freeze", "joint"]
STAGES: tuple[Stage, ...] = ("teacher", "adapt", "finetune")
TASKS: dict[Stage, str] = {
  "teacher": "PT2_settle_teacher",
  "adapt": "PT2_settle_adapt",
  "finetune": "PT2_settle_finetune",
}

# Explicit physics auxiliary supervision layout (10 dims):
#   [0:3] net body-frame external force [Fx, Fy, Fz] / PHYS_FORCE_SCALE (20 N)
#   [3:5] body-frame root linear velocity [vx, vy] / PHYS_VEL_SCALE (0.5 m/s)
#   [5]   over-safe binary state (follow_force norm > 0)
#   [6:10] active contact point mask [left_wrist, right_wrist, left_upper_arm, right_upper_arm]
PHYS_AUX_DIM = 10
PHYS_FORCE_SCALE = 20.0
PHYS_VEL_SCALE = 0.5
PHYS_MASK_FORCE_THRESHOLD_N = 0.5
DEFAULT_ACTOR_TERM_DIMS: tuple[int, ...] = (3, 3, 3, 21, 21, 21)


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


class TemporalAdaptEncoder(nn.Module):
  """1D-CNN temporal proprioception encoder handling mjlab's per-term history layout."""

  def __init__(
    self,
    term_dims: tuple[int, ...] | list[int],
    history_length: int,
    latent_dim: int = 64,
    activation: str = "elu",
  ):
    super().__init__()
    self.term_dims = tuple(int(d) for d in term_dims)
    self.history_length = int(history_length)
    self.latent_dim = int(latent_dim)
    self.split_sizes = tuple(d * self.history_length for d in self.term_dims)
    self.frame_dim = sum(self.term_dims)
    self.input_dim = self.frame_dim * self.history_length
    act = resolve_nn_activation(activation)
    self.convs = nn.Sequential(
      nn.Conv1d(self.frame_dim, 128, kernel_size=3, padding=1),
      act,
      nn.Conv1d(128, 128, kernel_size=3, padding=1),
      act,
      nn.Conv1d(128, 64, kernel_size=3, stride=2, padding=1),
      act,
    )
    conv_out_len = (self.history_length + 1) // 2
    head_in = 64 * conv_out_len + 2 * self.frame_dim
    self.head = nn.Sequential(
      _build_mlp(head_in, self.latent_dim, (256, 128), activation),
      nn.LayerNorm(self.latent_dim),
    )

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    chunks = torch.split(obs, self.split_sizes, dim=-1)
    seq = torch.cat(
      [
        chunk.reshape(-1, self.history_length, width)
        for chunk, width in zip(chunks, self.term_dims, strict=True)
      ],
      dim=-1,
    )
    latest = seq[:, -1, :]
    delta = latest - seq[:, 0, :]
    temporal = self.convs(seq.transpose(1, 2)).flatten(1)
    return self.head(torch.cat((temporal, latest, delta), dim=-1))


def infer_actor_term_layout(
  env, num_obs: int
) -> tuple[tuple[int, ...], int] | None:
  """Read per-term dims and history_length from mjlab's observation_manager."""
  base_env = getattr(env, "unwrapped", env)
  manager = getattr(base_env, "observation_manager", None)
  cfg = getattr(base_env, "cfg", None)
  if manager is not None and cfg is not None:
    obs_cfgs = getattr(cfg, "observations", None)
    actor_cfg = obs_cfgs.get("actor") if isinstance(obs_cfgs, dict) else None
    hist = int(getattr(actor_cfg, "history_length", 1) or 1)
    if hist >= 3 and "actor" in getattr(manager, "group_obs_term_dim", {}):
      raw_dims = [int(np.prod(s)) for s in manager.group_obs_term_dim["actor"]]
      if raw_dims and all(d % hist == 0 for d in raw_dims):
        term_dims = tuple(d // hist for d in raw_dims)
        if sum(term_dims) * hist == num_obs:
          return term_dims, hist
  frame_dim = sum(DEFAULT_ACTOR_TERM_DIMS)
  if num_obs % frame_dim == 0 and (num_obs // frame_dim) >= 3:
    return DEFAULT_ACTOR_TERM_DIMS, num_obs // frame_dim
  return None


def extract_settle_phys_targets(
  env, device: torch.device | str
) -> torch.Tensor | None:
  """Extract exact 10-dim physical supervision targets from the live SETTLE env."""
  base_env = getattr(env, "unwrapped", env)
  cmd_mgr = getattr(base_env, "command_manager", None)
  if cmd_mgr is None or "twist" not in getattr(cmd_mgr, "active_terms", ()):
    return None
  term = cmd_mgr.get_term("twist")
  robot = base_env.scene["robot"]
  yaw = yaw_quat(robot.data.root_link_quat_w)
  load_b = quat_apply_inverse(yaw[:, None, :].expand(-1, 4, -1), term.applied_load)
  net_force_b = load_b.sum(dim=1)
  lin_vel_xy_b = robot.data.root_link_lin_vel_b[:, :2]
  # Align over_safe strictly with the same-step applied_load rather than next-step follow_force.
  net_force_w_xy = term.applied_load.sum(dim=1)[:, :2]
  over_safe = (
    net_force_w_xy.norm(dim=-1, keepdim=True) > term.safe
  ).to(net_force_b.dtype)
  active_mask = (
    term.applied_load.norm(dim=-1) > PHYS_MASK_FORCE_THRESHOLD_N
  ).to(net_force_b.dtype)
  return torch.cat(
    (
      net_force_b / PHYS_FORCE_SCALE,
      lin_vel_xy_b / PHYS_VEL_SCALE,
      over_safe,
      active_mask,
    ),
    dim=-1,
  ).to(device)


def compute_phys_aux_loss(
  pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
  """Compute Huber + BCE physical auxiliary loss and Research-1 acceptance metrics."""
  loss_force = nn.functional.huber_loss(pred[:, 0:3], target[:, 0:3], delta=0.25)
  loss_vel = nn.functional.huber_loss(pred[:, 3:5], target[:, 3:5], delta=0.20)
  loss_over_safe = nn.functional.binary_cross_entropy_with_logits(
    pred[:, 5], target[:, 5]
  )
  loss_mask = nn.functional.binary_cross_entropy_with_logits(
    pred[:, 6:10], target[:, 6:10]
  )
  total = 2.0 * loss_force + 1.5 * loss_vel + 0.5 * loss_over_safe + 0.5 * loss_mask

  with torch.no_grad():
    f_err = (pred[:, 0:3] - target[:, 0:3]) * PHYS_FORCE_SCALE
    v_err = (pred[:, 3:5] - target[:, 3:5]) * PHYS_VEL_SCALE
    os_pred = pred[:, 5] > 0.0
    os_gt = target[:, 5] > 0.5
    tp = (os_pred & os_gt).sum().float()
    fp = (os_pred & ~os_gt).sum().float()
    fn = (~os_pred & os_gt).sum().float()
    denom = 2.0 * tp + fp + fn
    f1 = (2.0 * tp / denom.clamp_min(1.0)) if denom.item() > 0 else torch.tensor(1.0)
    mask_acc = ((pred[:, 6:10] > 0.0) == (target[:, 6:10] > 0.5)).float().mean()
    metrics = {
      "force_x_rmse_N": f_err[:, 0].square().mean().sqrt().item(),
      "force_y_rmse_N": f_err[:, 1].square().mean().sqrt().item(),
      "force_xy_rmse_N": f_err[:, 0:2].square().mean().sqrt().item(),
      "force_z_rmse_N": f_err[:, 2].square().mean().sqrt().item(),
      "vel_xy_rmse_m_s": v_err.square().mean().sqrt().item(),
      "over_safe_f1": f1.item(),
      "over_safe_acc": (os_pred == os_gt).float().mean().item(),
      "mask_acc": mask_acc.item(),
    }
  return total, metrics


class SettleActorCritic(ActorCritic):
  """Actor-Critic with privileged teacher encoder, temporal adapt encoder, and physics head."""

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
    adapt_encoder_type: AdaptEncoderType = "tcn",
    adapt_term_dims: tuple[int, ...] | list[int] | None = None,
    adapt_history_length: int = 1,
    adapt_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
    use_phys_head: bool = True,
    detach_student_latent: bool = False,
    **kwargs,
  ):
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
    self.activation_name = activation
    self.num_actor_obs = num_actor_obs
    self.num_critic_obs = num_critic_obs
    self.detach_student_latent = bool(detach_student_latent)
    self.teacher_encoder = nn.Sequential(
      _build_mlp(num_critic_obs, self.latent_dim, (256, 128), activation),
      nn.LayerNorm(self.latent_dim),
    )
    self.adapt_encoder_type: AdaptEncoderType = "mlp"
    self.adapt_term_dims: tuple[int, ...] | None = None
    self.adapt_history_length: int = 1
    self.adapt_hidden_dims: tuple[int, ...] = tuple(int(h) for h in adapt_hidden_dims)
    self.adapt_encoder: nn.Module = self._build_adapt_encoder(
      adapt_encoder_type=adapt_encoder_type,
      term_dims=adapt_term_dims,
      history_length=adapt_history_length,
      hidden_dims=self.adapt_hidden_dims,
    )
    self.adapt_ema: nn.Module = copy.deepcopy(self.adapt_encoder)
    for param in self.adapt_ema.parameters():
      param.requires_grad_(False)
    self.adapt_ema.eval()
    self.use_adapt_ema: bool = False
    self.phys_head: nn.Sequential | None = (
      _build_mlp(self.latent_dim, PHYS_AUX_DIM, (64,), activation)
      if use_phys_head
      else None
    )

  def _build_adapt_encoder(
    self,
    *,
    adapt_encoder_type: AdaptEncoderType,
    term_dims: tuple[int, ...] | list[int] | None,
    history_length: int,
    hidden_dims: tuple[int, ...] | list[int],
  ) -> nn.Module:
    if (
      adapt_encoder_type == "tcn"
      and term_dims is not None
      and int(history_length) >= 3
      and sum(int(d) for d in term_dims) * int(history_length) == self.num_actor_obs
    ):
      self.adapt_encoder_type = "tcn"
      self.adapt_term_dims = tuple(int(d) for d in term_dims)
      self.adapt_history_length = int(history_length)
      return TemporalAdaptEncoder(
        self.adapt_term_dims,
        self.adapt_history_length,
        self.latent_dim,
        self.activation_name,
      )
    self.adapt_encoder_type = "mlp"
    self.adapt_term_dims = None
    self.adapt_history_length = 1
    self.adapt_hidden_dims = tuple(int(h) for h in hidden_dims)
    return nn.Sequential(
      _build_mlp(
        self.num_actor_obs,
        self.latent_dim,
        self.adapt_hidden_dims,
        self.activation_name,
      ),
      nn.LayerNorm(self.latent_dim),
    )

  def rebuild_adapt_modules(
    self,
    *,
    adapt_encoder_type: AdaptEncoderType,
    term_dims: tuple[int, ...] | list[int] | None = None,
    history_length: int = 1,
    hidden_dims: tuple[int, ...] | list[int] = (256, 128),
    use_phys_head: bool = True,
  ) -> None:
    device = next(self.parameters()).device
    self.adapt_encoder = self._build_adapt_encoder(
      adapt_encoder_type=adapt_encoder_type,
      term_dims=term_dims,
      history_length=history_length,
      hidden_dims=hidden_dims,
    ).to(device)
    self.adapt_ema = copy.deepcopy(self.adapt_encoder).to(device)
    for param in self.adapt_ema.parameters():
      param.requires_grad_(False)
    self.adapt_ema.eval()
    self.phys_head = (
      _build_mlp(self.latent_dim, PHYS_AUX_DIM, (64,), self.activation_name).to(device)
      if use_phys_head
      else None
    )

  @torch.no_grad()
  def sync_adapt_ema(self, tau: float = 1.0) -> None:
    """Polyak-average ``adapt_encoder`` into ``adapt_ema`` (tau=1.0 for hard copy)."""
    tau_f = float(tau)
    for p_ema, p_src in zip(
      self.adapt_ema.parameters(), self.adapt_encoder.parameters(), strict=True
    ):
      if tau_f >= 1.0:
        p_ema.copy_(p_src)
      else:
        p_ema.mul_(1.0 - tau_f).add_(p_src, alpha=tau_f)
    for b_ema, b_src in zip(
      self.adapt_ema.buffers(), self.adapt_encoder.buffers(), strict=True
    ):
      b_ema.copy_(b_src)

  def teacher_latent(self, critic_obs: torch.Tensor) -> torch.Tensor:
    return self.teacher_encoder(critic_obs)

  def student_latent(
    self, obs: torch.Tensor, *, use_ema: bool = False
  ) -> torch.Tensor:
    encoder = self.adapt_ema if use_ema else self.adapt_encoder
    return encoder(obs)

  def predict_physics_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
    if self.phys_head is None:
      raise RuntimeError("Physics auxiliary head is disabled on this policy.")
    return self.phys_head(latent)

  def predict_physics(
    self, obs: torch.Tensor, *, use_ema: bool = False
  ) -> torch.Tensor:
    return self.predict_physics_from_latent(self.student_latent(obs, use_ema=use_ema))

  def act_with_latent(self, obs: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    return self.actor(torch.cat((obs, latent), dim=-1))

  def _actor_input(
    self,
    obs: torch.Tensor,
    critic_obs: torch.Tensor | None = None,
    *,
    detach_latent: bool | None = None,
  ) -> torch.Tensor:
    if self.stage == "teacher":
      if critic_obs is None:
        raise ValueError("Teacher stage requires critic_obs to compute privileged latent.")
      latent = self.teacher_latent(critic_obs)
    else:
      use_ema = self.use_adapt_ema and (detach_latent is not False)
      latent = self.student_latent(obs, use_ema=use_ema)
      should_detach = (
        self.detach_student_latent if detach_latent is None else detach_latent
      )
      if should_detach or use_ema:
        latent = latent.detach()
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
    *,
    export_phys_head: bool = False,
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
    student_encoder = (
      policy.adapt_ema if policy.use_adapt_ema else policy.adapt_encoder
    )
    self.encoder = (
      copy.deepcopy(
        policy.teacher_encoder if self.is_teacher else student_encoder
      )
      .cpu()
      .eval()
    )
    self.actor = copy.deepcopy(policy.actor).cpu().eval()
    self.export_phys_head = bool(
      export_phys_head and not self.is_teacher and policy.phys_head is not None
    )
    self.phys_head = (
      copy.deepcopy(policy.phys_head).cpu().eval() if self.export_phys_head else None
    )

  def forward(self, obs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    proprio = self.obs_normalizer(obs[:, : self.public_dim])
    if self.is_teacher:
      enc_in = self.private_normalizer(obs[:, self.public_dim :])
    else:
      enc_in = proprio
    latent = self.encoder(enc_in)
    actions = self.actor(torch.cat((proprio, latent), dim=-1))
    if self.export_phys_head and self.phys_head is not None:
      return actions, self.phys_head(latent)
    return actions


class SettlePPO(PPO):
  """Three-stage PPO + action/physics-supervised adaptation + gradient-isolated finetune."""

  max_action_std = 0.60
  min_action_std = 0.15

  def __init__(
    self,
    policy: SettleActorCritic,
    *,
    discriminator: Discriminator | None = None,
    amp_data: AMPLoader | None = None,
    amp_normalizer: Normalizer | None = None,
    amp_replay_buffer_size: int = 100_000,
    amploss_coef: float = 1.0,
    mirror_helper: SettleMirrorHelper | None = None,
    mirror_loss_coef: float = 0.0,
    adapt_lr: float = 3e-4,
    adapt_min_lr: float = 3e-5,
    adapt_total_iters: int = 10_000,
    adapt_action_distill_coef: float = 2.0,
    adapt_phys_aux_coef: float = 1.0,
    adapt_mirror_coef: float = 1.0,
    teacher_reg_lambda: float = 0.12,
    teacher_reg_warmup_iters: int = 4_000,
    finetune_encoder_mode: FinetuneEncoderMode = "detach",
    finetune_latent_coef: float = 1.0,
    finetune_phys_aux_coef: float = 0.5,
    finetune_phys_lr: float = 3e-5,
    finetune_ema_tau: float = 0.04,
    **kwargs,
  ):
    super().__init__(policy, **kwargs)
    self.settle_policy: SettleActorCritic = policy
    self.discriminator = discriminator
    self.amp_data = amp_data
    self.amp_normalizer = amp_normalizer
    self.amploss_coef = amploss_coef
    self.mirror_helper = mirror_helper
    self.mirror_loss_coef = float(mirror_loss_coef)
    self.adapt_lr = float(adapt_lr)
    self.adapt_min_lr = float(adapt_min_lr)
    self.adapt_total_iters = max(int(adapt_total_iters), 1)
    self.adapt_action_distill_coef = float(adapt_action_distill_coef)
    self.adapt_phys_aux_coef = float(adapt_phys_aux_coef)
    self.adapt_mirror_coef = float(adapt_mirror_coef)
    self.teacher_reg_lambda = max(float(teacher_reg_lambda), 0.0)
    self.teacher_reg_warmup_iters = max(int(teacher_reg_warmup_iters), 1)
    self.finetune_encoder_mode: FinetuneEncoderMode = finetune_encoder_mode
    self.finetune_latent_coef = max(float(finetune_latent_coef), 0.0)
    self.finetune_phys_aux_coef = max(float(finetune_phys_aux_coef), 0.0)
    self.finetune_phys_lr = float(finetune_phys_lr)
    self.finetune_ema_tau = float(finetune_ema_tau)
    self.adapt_step: int = 0
    self.teacher_step: int = 0
    self.phys_targets: torch.Tensor | None = None
    self.has_phys_targets: bool = False
    self.last_phys_metrics: dict[str, float] = {}
    self.amp_storage: ReplayBuffer | None = None
    if discriminator is not None:
      discriminator.to(self.device)
      self.amp_storage = ReplayBuffer(
        discriminator.input_dim // 2, amp_replay_buffer_size, self.device
      )

    self.settle_policy.detach_student_latent = (
      policy.stage == "finetune" and self.finetune_encoder_mode in ("detach", "freeze")
    )
    self.settle_policy.use_adapt_ema = (
      policy.stage == "finetune" and self.finetune_encoder_mode == "detach"
    )
    self._rebuild_optimizers()

  def _current_teacher_reg_lambda(self) -> float:
    if self.teacher_reg_lambda <= 0.0:
      return 0.0
    progress = min(self.teacher_step / self.teacher_reg_warmup_iters, 1.0)
    return self.teacher_reg_lambda * progress

  def _adapt_params(self) -> list[nn.Parameter]:
    return [
      p
      for name, p in self.settle_policy.named_parameters()
      if name.startswith(("adapt_encoder.", "phys_head."))
    ]

  def _rebuild_optimizers(self) -> None:
    policy = self.settle_policy
    if policy.stage == "teacher":
      ppo_params = [
        p
        for name, p in policy.named_parameters()
        if not name.startswith(("adapt_encoder.", "adapt_ema.", "phys_head."))
      ]
    elif policy.stage == "finetune":
      excluded = (
        ("teacher_encoder.", "adapt_encoder.", "adapt_ema.", "phys_head.")
        if self.finetune_encoder_mode in ("detach", "freeze")
        else ("teacher_encoder.", "adapt_ema.")
      )
      ppo_params = [
        p
        for name, p in policy.named_parameters()
        if not name.startswith(excluded)
      ]
    else:
      ppo_params = [
        p
        for name, p in policy.named_parameters()
        if not name.startswith("adapt_ema.")
      ]

    param_groups: list[dict] = [{"params": ppo_params, "name": "policy"}]
    if self.discriminator is not None:
      param_groups.extend(
        [
          {
            "params": self.discriminator.trunk.parameters(),
            "weight_decay": 1e-3,
            "name": "amp_trunk",
          },
          {
            "params": self.discriminator.amp_linear.parameters(),
            "weight_decay": 1e-2,
            "name": "amp_head",
          },
        ]
      )
    self.optimizer = optim.Adam(param_groups, lr=self.learning_rate)
    adapt_init_lr = (
      self.finetune_phys_lr if policy.stage == "finetune" else self.adapt_lr
    )
    self.adapt_optimizer = optim.Adam(self._adapt_params(), lr=adapt_init_lr)
    if policy.stage == "adapt":
      self.learning_rate = self.adapt_optimizer.param_groups[0]["lr"]

  def init_storage(
    self,
    training_type,
    num_envs,
    num_transitions_per_env,
    actor_obs_shape,
    critic_obs_shape,
    actions_shape,
  ):
    super().init_storage(
      training_type,
      num_envs,
      num_transitions_per_env,
      actor_obs_shape,
      critic_obs_shape,
      actions_shape,
    )
    self.phys_targets = torch.zeros(
      num_transitions_per_env,
      num_envs,
      PHYS_AUX_DIM,
      device=self.device,
      dtype=torch.float32,
    )
    self.has_phys_targets = False

  def record_phys_targets(self, targets: torch.Tensor | None) -> None:
    if (
      targets is not None
      and self.phys_targets is not None
      and self.storage.step < self.phys_targets.shape[0]
    ):
      self.phys_targets[self.storage.step].copy_(targets.to(self.device))
      self.has_phys_targets = True

  def _iter_mini_batches(self, num_mini_batches: int, num_epochs: int):
    storage = self.storage
    valid_indices = torch.nonzero(
      storage.valid_masks.flatten(), as_tuple=False
    ).squeeze(-1)
    batch_size = valid_indices.numel()
    if batch_size < num_mini_batches:
      raise RuntimeError(
        f"Only {batch_size} valid transitions are available for "
        f"{num_mini_batches} mini-batches."
      )
    mini_batch_size = batch_size // num_mini_batches
    permutation = torch.randperm(batch_size, requires_grad=False, device=self.device)
    indices = valid_indices[permutation[: num_mini_batches * mini_batch_size]]

    observations = storage.observations.flatten(0, 1)
    privileged_observations = (
      storage.privileged_observations.flatten(0, 1)
      if storage.privileged_observations is not None
      else observations
    )
    actions = storage.actions.flatten(0, 1)
    values = storage.values.flatten(0, 1)
    returns = storage.returns.flatten(0, 1)
    old_actions_log_prob = storage.actions_log_prob.flatten(0, 1)
    advantages = storage.advantages.flatten(0, 1)
    old_mu = storage.mu.flatten(0, 1)
    old_sigma = storage.sigma.flatten(0, 1)
    phys_targets = (
      self.phys_targets.flatten(0, 1)
      if self.has_phys_targets and self.phys_targets is not None
      else None
    )

    for _ in range(num_epochs):
      for i in range(num_mini_batches):
        start = i * mini_batch_size
        end = (i + 1) * mini_batch_size
        batch_idx = indices[start:end]
        yield (
          observations[batch_idx],
          privileged_observations[batch_idx],
          actions[batch_idx],
          values[batch_idx],
          advantages[batch_idx],
          returns[batch_idx],
          old_actions_log_prob[batch_idx],
          old_mu[batch_idx],
          old_sigma[batch_idx],
          phys_targets[batch_idx] if phys_targets is not None else None,
        )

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

  def record_amp_transition(
    self, amp_obs: torch.Tensor, next_amp_obs: torch.Tensor
  ) -> None:
    if self.amp_storage is not None:
      self.amp_storage.insert(amp_obs, next_amp_obs)

  def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
    if self.settle_policy.stage != "adapt":
      super().compute_returns(last_critic_obs)

  def _ppo_update(self) -> dict[str, float]:
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_mirror_loss = 0.0
    mean_amp_loss = 0.0
    mean_grad_pen_loss = 0.0
    mean_policy_pred = 0.0
    mean_expert_pred = 0.0
    mean_roa_reg_loss = 0.0
    mean_phys_loss = 0.0
    phys_metric_sums: dict[str, float] = {}
    phys_batches = 0
    use_mirror = self.mirror_helper is not None and self.mirror_loss_coef > 0.0
    stage = self.settle_policy.stage
    has_phys_head = self.settle_policy.phys_head is not None
    reg_lambda = self._current_teacher_reg_lambda() if stage == "teacher" else 0.0

    generator = self._iter_mini_batches(
      self.num_mini_batches, self.num_learning_epochs
    )
    use_amp = (
      self.discriminator is not None
      and self.amp_storage is not None
      and self.amp_data is not None
      and self.amp_storage.num_samples > 0
    )
    if use_amp:
      assert self.amp_storage is not None and self.amp_data is not None
      mini_batch_size = max(
        self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches,
        1,
      )
      amp_policy_gen = self.amp_storage.feed_forward_generator(
        self.num_learning_epochs * self.num_mini_batches, mini_batch_size
      )
      amp_expert_gen = self.amp_data.feed_forward_generator(
        self.num_learning_epochs * self.num_mini_batches, mini_batch_size
      )
    else:
      amp_policy_gen = None
      amp_expert_gen = None

    for batch in generator:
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
        phys_batch,
      ) = batch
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

      if use_mirror and self.mirror_helper is not None:
        mirrored_obs, mirrored_critic = self.mirror_helper.mirror_obs(
          obs_batch, critic_obs_batch
        )
        mirrored_mu = self.settle_policy.act_inference(mirrored_obs, mirrored_critic)
        expected_mirrored_mu = self.mirror_helper.mirror_actions(mu_batch)
        mirror_loss = nn.functional.mse_loss(mirrored_mu, expected_mirrored_mu)
        loss = loss + self.mirror_loss_coef * mirror_loss
        mean_mirror_loss += mirror_loss.item()

      if use_amp and amp_policy_gen is not None and amp_expert_gen is not None:
        assert self.discriminator is not None
        policy_state, policy_next_state = next(amp_policy_gen)
        expert_state, expert_next_state = next(amp_expert_gen)
        raw_policy_state, raw_expert_state = policy_state, expert_state
        if self.amp_normalizer is not None:
          with torch.no_grad():
            policy_state = self.amp_normalizer.normalize_torch(policy_state, self.device)
            policy_next_state = self.amp_normalizer.normalize_torch(
              policy_next_state, self.device
            )
            expert_state = self.amp_normalizer.normalize_torch(expert_state, self.device)
            expert_next_state = self.amp_normalizer.normalize_torch(
              expert_next_state, self.device
            )
        policy_d = self.discriminator(
          torch.cat([policy_state, policy_next_state], dim=-1)
        )
        expert_d = self.discriminator(
          torch.cat([expert_state, expert_next_state], dim=-1)
        )
        expert_loss = nn.functional.mse_loss(expert_d, torch.ones_like(expert_d))
        policy_loss = nn.functional.mse_loss(policy_d, -torch.ones_like(policy_d))
        amp_loss = 0.5 * (expert_loss + policy_loss)
        grad_pen_loss = self.discriminator.compute_grad_pen(
          expert_state, expert_next_state, lambda_=10
        )
        loss = loss + self.amploss_coef * (amp_loss + grad_pen_loss)
        if self.amp_normalizer is not None:
          self.amp_normalizer.update(raw_policy_state.cpu().numpy())
          self.amp_normalizer.update(raw_expert_state.cpu().numpy())
        mean_amp_loss += amp_loss.item()
        mean_grad_pen_loss += grad_pen_loss.item()
        mean_policy_pred += policy_d.mean().item()
        mean_expert_pred += expert_d.mean().item()

      # Optional GentleHumanoid-style ROA regularization in teacher stage: gently pulls
      # teacher_encoder toward the proprioceptively observable student subspace.
      if stage == "teacher" and reg_lambda > 0.0:
        with torch.no_grad():
          z_student_detached = self.settle_policy.student_latent(obs_batch)
        z_teacher = self.settle_policy.teacher_latent(critic_obs_batch)
        roa_reg_loss = nn.functional.mse_loss(z_teacher, z_student_detached)
        loss = loss + reg_lambda * roa_reg_loss
        mean_roa_reg_loss += roa_reg_loss.item()

      # In joint finetune mode, optionally co-train the auxiliary physics head inside RL loss.
      if (
        stage == "finetune"
        and self.finetune_encoder_mode == "joint"
        and self.finetune_phys_aux_coef > 0.0
        and phys_batch is not None
        and has_phys_head
      ):
        phys_pred = self.settle_policy.predict_physics(obs_batch)
        phys_loss, p_metrics = compute_phys_aux_loss(phys_pred, phys_batch)
        loss = loss + self.finetune_phys_aux_coef * phys_loss
        mean_phys_loss += phys_loss.item()
        for k, v in p_metrics.items():
          phys_metric_sums[k] = phys_metric_sums.get(k, 0.0) + v
        phys_batches += 1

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

    # Post-PPO FACET-style anchored distillation + EMA sync for detach finetune,
    # or diagnostic PhysAux eval for freeze / zero-coef joint finetune.
    finetune_latent_loss: float | None = None
    if stage == "finetune" and (
      self.finetune_encoder_mode in ("detach", "freeze")
      or (self.finetune_encoder_mode == "joint" and self.finetune_phys_aux_coef <= 0.0)
    ):
      finetune_latent_loss, post_phys_loss, post_phys_metrics = (
        self._post_ppo_finetune_adapt_update()
      )
      if post_phys_loss is not None:
        mean_phys_loss = post_phys_loss
        phys_batches = 1
        phys_metric_sums = post_phys_metrics

    self.storage.clear()
    self.has_phys_targets = False
    self._clamp_action_std()
    if stage == "teacher":
      self.teacher_step += 1
    stats = {
      "value_function": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
    }
    if use_mirror:
      stats["symmetry"] = mean_mirror_loss / num_updates
    if stage == "teacher" and self.teacher_reg_lambda > 0.0:
      stats["roa_reg"] = mean_roa_reg_loss / num_updates
      stats["roa_reg_lambda"] = reg_lambda
    if use_amp:
      stats["amp"] = mean_amp_loss / num_updates
      stats["grad_pen"] = mean_grad_pen_loss / num_updates
      stats["amp_policy_pred"] = mean_policy_pred / num_updates
      stats["amp_expert_pred"] = mean_expert_pred / num_updates
    if finetune_latent_loss is not None:
      stats["latent_mse"] = finetune_latent_loss
    if phys_batches > 0:
      stats["phys_aux"] = mean_phys_loss / phys_batches
      self.last_phys_metrics = {
        k: v / phys_batches for k, v in phys_metric_sums.items()
      }
    elif stage == "finetune":
      self.last_phys_metrics = {}
    return stats

  def _post_ppo_finetune_adapt_update(
    self,
  ) -> tuple[float | None, float | None, dict[str, float]]:
    """Run 1 post-PPO epoch of teacher-anchored + physics distillation & EMA sync."""
    has_phys_head = self.settle_policy.phys_head is not None
    can_phys = has_phys_head and self.has_phys_targets
    do_detach_update = self.finetune_encoder_mode == "detach" and (
      self.finetune_latent_coef > 0.0
      or (can_phys and self.finetune_phys_aux_coef > 0.0)
    )
    if not do_detach_update and not can_phys:
      return None, None, {}

    latent_sum = 0.0
    latent_batches = 0
    phys_sum = 0.0
    phys_batches = 0
    phys_metric_sums: dict[str, float] = {}

    for batch in self._iter_mini_batches(self.num_mini_batches, 1):
      obs_batch, critic_obs_batch, phys_batch = batch[0], batch[1], batch[9]
      if do_detach_update:
        pred = self.settle_policy.student_latent(obs_batch, use_ema=False)
        total_loss: torch.Tensor | None = None
        if self.finetune_latent_coef > 0.0:
          with torch.no_grad():
            target = self.settle_policy.teacher_latent(critic_obs_batch)
          loss_latent = nn.functional.mse_loss(pred, target)
          # Preserve strict left-right equivariance of the TCN encoder during finetune.
          if self.mirror_helper is not None and self.mirror_loss_coef > 0.0:
            m_obs, m_critic = self.mirror_helper.mirror_obs(obs_batch, critic_obs_batch)
            with torch.no_grad():
              target_m = self.settle_policy.teacher_latent(m_critic)
            pred_m = self.settle_policy.student_latent(m_obs, use_ema=False)
            loss_latent = 0.5 * loss_latent + 0.5 * nn.functional.mse_loss(
              pred_m, target_m
            )
          total_loss = self.finetune_latent_coef * loss_latent
          latent_sum += loss_latent.item()
          latent_batches += 1
        if can_phys and phys_batch is not None and self.finetune_phys_aux_coef > 0.0:
          phys_pred = self.settle_policy.predict_physics_from_latent(pred)
          loss_phys, p_metrics = compute_phys_aux_loss(phys_pred, phys_batch)
          term = self.finetune_phys_aux_coef * loss_phys
          total_loss = term if total_loss is None else total_loss + term
          phys_sum += loss_phys.item()
          for k, v in p_metrics.items():
            phys_metric_sums[k] = phys_metric_sums.get(k, 0.0) + v
          phys_batches += 1
        elif can_phys and phys_batch is not None:
          with torch.no_grad():
            phys_pred = self.settle_policy.predict_physics(obs_batch, use_ema=True)
            loss_phys, p_metrics = compute_phys_aux_loss(phys_pred, phys_batch)
          phys_sum += loss_phys.item()
          for k, v in p_metrics.items():
            phys_metric_sums[k] = phys_metric_sums.get(k, 0.0) + v
          phys_batches += 1
        assert total_loss is not None
        self.adapt_optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self._adapt_params(), self.max_grad_norm)
        self.adapt_optimizer.step()
      elif can_phys and phys_batch is not None:
        with torch.no_grad():
          use_ema = self.settle_policy.use_adapt_ema
          phys_pred = self.settle_policy.predict_physics(obs_batch, use_ema=use_ema)
          loss_phys, p_metrics = compute_phys_aux_loss(phys_pred, phys_batch)
        phys_sum += loss_phys.item()
        for k, v in p_metrics.items():
          phys_metric_sums[k] = phys_metric_sums.get(k, 0.0) + v
        phys_batches += 1

    if do_detach_update:
      self.settle_policy.sync_adapt_ema(tau=self.finetune_ema_tau)

    avg_latent = (latent_sum / latent_batches) if latent_batches > 0 else None
    avg_phys = (phys_sum / phys_batches) if phys_batches > 0 else None
    avg_metrics = (
      {k: v / phys_batches for k, v in phys_metric_sums.items()}
      if phys_batches > 0
      else {}
    )
    return avg_latent, avg_phys, avg_metrics

  def update(self) -> dict[str, float]:
    stage = self.settle_policy.stage
    if stage == "finetune":
      return self._ppo_update()

    if stage == "adapt":
      progress = min(self.adapt_step / self.adapt_total_iters, 1.0)
      lr = self.adapt_min_lr + 0.5 * (self.adapt_lr - self.adapt_min_lr) * (
        1.0 + math.cos(math.pi * progress)
      )
      for pg in self.adapt_optimizer.param_groups:
        pg["lr"] = lr
      self.learning_rate = lr
      self.adapt_step += 1

    latent_sum = 0.0
    action_sum = 0.0
    phys_sum = 0.0
    mirror_sum = 0.0
    phys_metric_sums: dict[str, float] = {}
    batches = 0
    phys_batches = 0
    epochs = 1 if stage == "teacher" else self.num_learning_epochs
    use_action_distill = stage == "adapt" and self.adapt_action_distill_coef > 0.0
    use_phys = (
      self.settle_policy.phys_head is not None
      and self.has_phys_targets
      and self.adapt_phys_aux_coef > 0.0
    )
    use_mirror = (
      stage == "adapt"
      and self.mirror_helper is not None
      and self.adapt_mirror_coef > 0.0
    )

    for batch in self._iter_mini_batches(self.num_mini_batches, epochs):
      obs_batch, critic_obs_batch = batch[0], batch[1]
      phys_batch = batch[9]
      with torch.no_grad():
        target = self.settle_policy.teacher_latent(critic_obs_batch)
        a_teacher = (
          self.settle_policy.act_with_latent(obs_batch, target)
          if (use_action_distill or use_mirror)
          else None
        )
      pred = self.settle_policy.student_latent(obs_batch)
      loss_latent = nn.functional.mse_loss(pred, target)
      total_loss = loss_latent

      a_student = None
      if use_action_distill or use_mirror:
        a_student = self.settle_policy.act_with_latent(obs_batch, pred)
      if use_action_distill and a_student is not None and a_teacher is not None:
        loss_action = nn.functional.mse_loss(a_student, a_teacher)
        total_loss = total_loss + self.adapt_action_distill_coef * loss_action
        action_sum += loss_action.item()

      if use_phys and phys_batch is not None:
        phys_pred = self.settle_policy.predict_physics_from_latent(pred)
        loss_phys, p_metrics = compute_phys_aux_loss(phys_pred, phys_batch)
        total_loss = total_loss + self.adapt_phys_aux_coef * loss_phys
        phys_sum += loss_phys.item()
        for k, v in p_metrics.items():
          phys_metric_sums[k] = phys_metric_sums.get(k, 0.0) + v
        phys_batches += 1

      if (
        use_mirror
        and self.mirror_helper is not None
        and a_student is not None
        and a_teacher is not None
      ):
        m_obs, _ = self.mirror_helper.mirror_obs(obs_batch, critic_obs_batch)
        z_student_m = self.settle_policy.student_latent(m_obs)
        a_student_m = self.settle_policy.act_with_latent(m_obs, z_student_m)
        loss_mirror = 0.5 * nn.functional.mse_loss(
          a_student_m, self.mirror_helper.mirror_actions(a_student)
        ) + 0.5 * nn.functional.mse_loss(
          a_student_m, self.mirror_helper.mirror_actions(a_teacher)
        )
        total_loss = total_loss + self.adapt_mirror_coef * loss_mirror
        mirror_sum += loss_mirror.item()

      self.adapt_optimizer.zero_grad()
      total_loss.backward()
      nn.utils.clip_grad_norm_(self._adapt_params(), self.max_grad_norm)
      self.adapt_optimizer.step()
      # Clear gradients accumulated on frozen actor during action/mirror distillation.
      if use_action_distill or use_mirror:
        self.settle_policy.actor.zero_grad(set_to_none=True)

      latent_sum += loss_latent.item()
      batches += 1

    denom = max(batches, 1)
    stats: dict[str, float] = {"latent_mse": latent_sum / denom}
    if use_action_distill:
      stats["action_distill"] = action_sum / denom
    if phys_batches > 0:
      stats["phys_aux"] = phys_sum / phys_batches
      self.last_phys_metrics = {
        k: v / phys_batches for k, v in phys_metric_sums.items()
      }
    else:
      self.last_phys_metrics = {}
    if use_mirror:
      stats["adapt_mirror"] = mirror_sum / denom

    self.settle_policy.sync_adapt_ema(tau=1.0)
    if stage == "adapt":
      self.storage.clear()
      self.has_phys_targets = False
    else:
      stats.update(self._ppo_update())
    return stats


def _build_critic_column_remap(
  old_width: int,
  new_width: int,
  *,
  prefix: int = 18,
  history: int = 3,
  old_cmd_dim: int = 44,
  new_cmd_dim: int = 47,
) -> tuple[list[int], list[int]] | None:
  """Map legacy 44D-command critic columns into the expanded 47D-command layout."""
  cmd_delta = new_cmd_dim - old_cmd_dim
  if (
    new_width <= old_width
    or new_width - old_width != history * cmd_delta
    or old_width < prefix + history * old_cmd_dim
  ):
    return None
  old_indices: list[int] = list(range(prefix))
  new_indices: list[int] = list(range(prefix))
  for frame in range(history):
    o_start = prefix + frame * old_cmd_dim
    n_start = prefix + frame * new_cmd_dim
    old_indices.extend(range(o_start, o_start + old_cmd_dim))
    new_indices.extend(range(n_start, n_start + old_cmd_dim))
  old_tail_start = prefix + history * old_cmd_dim
  new_tail_start = prefix + history * new_cmd_dim
  tail_len = old_width - old_tail_start
  old_indices.extend(range(old_tail_start, old_tail_start + tail_len))
  new_indices.extend(range(new_tail_start, new_tail_start + tail_len))
  return old_indices, new_indices


def _expand_critic_weight(
  src: torch.Tensor, dst_shape: torch.Size
) -> torch.Tensor | None:
  if src.ndim != 2 or len(dst_shape) != 2 or src.shape[0] != dst_shape[0]:
    return None
  remap = _build_critic_column_remap(int(src.shape[1]), int(dst_shape[1]))
  if remap is None:
    return None
  old_idx, new_idx = remap
  expanded = torch.zeros(dst_shape, dtype=src.dtype, device=src.device)
  expanded[:, new_idx] = src[:, old_idx]
  return expanded


def _expand_normalizer_state(
  state_dict: dict[str, torch.Tensor], target_width: int
) -> dict[str, torch.Tensor] | None:
  if "_mean" not in state_dict:
    return None
  old_width = int(state_dict["_mean"].shape[-1])
  remap = _build_critic_column_remap(old_width, target_width)
  if remap is None:
    return None
  old_idx, new_idx = remap
  out = dict(state_dict)
  for key, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
    if key in state_dict:
      src = state_dict[key]
      dst = torch.full(
        (*src.shape[:-1], target_width), fill, dtype=src.dtype, device=src.device
      )
      dst[..., new_idx] = src[..., old_idx]
      out[key] = dst
  return out


def _detect_checkpoint_adapt_spec(
  model_state_dict: dict[str, torch.Tensor],
  infos: dict | None,
  num_obs: int,
  fallback_layout: tuple[tuple[int, ...], int] | None,
) -> tuple[AdaptEncoderType, tuple[int, ...] | None, int, tuple[int, ...], bool]:
  """Infer adapt_encoder architecture and phys_head presence from a checkpoint."""
  has_phys_head = "phys_head.0.weight" in model_state_dict
  infos = infos or {}
  if "adapt_encoder.convs.0.weight" in model_state_dict:
    term_dims = infos.get("adapt_term_dims")
    hist = infos.get("adapt_history_length")
    if term_dims is not None and hist is not None:
      return "tcn", tuple(int(d) for d in term_dims), int(hist), (256, 128), has_phys_head
    if fallback_layout is not None:
      return "tcn", fallback_layout[0], fallback_layout[1], (256, 128), has_phys_head
    frame_dim = sum(DEFAULT_ACTOR_TERM_DIMS)
    if num_obs % frame_dim == 0:
      return "tcn", DEFAULT_ACTOR_TERM_DIMS, num_obs // frame_dim, (256, 128), has_phys_head
    raise ValueError("Cannot infer TCN actor term layout for checkpoint.")

  hidden: list[int] = []
  idx = 0
  while f"adapt_encoder.0.{idx}.weight" in model_state_dict:
    hidden.append(int(model_state_dict[f"adapt_encoder.0.{idx}.weight"].shape[0]))
    idx += 2
  # Last linear maps to latent_dim; preceding linears are hidden dims.
  hidden_dims = tuple(hidden[:-1]) if len(hidden) >= 2 else (256, 128)
  return "mlp", None, 1, hidden_dims, has_phys_head


class SettleRunner(OnPolicyRunner):
  """Runner for PT2 SETTLE 3-stage training with lower-body AMP & ONNX export."""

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

    self._actor_layout = infer_actor_term_layout(self.env, num_obs)
    adapt_encoder_type: AdaptEncoderType = train_cfg.get("adapt_encoder_type", "tcn")
    adapt_hidden_dims = tuple(train_cfg.get("adapt_hidden_dims", (256, 128)))
    use_phys_head = bool(train_cfg.get("use_phys_head", True))
    term_dims = self._actor_layout[0] if self._actor_layout is not None else None
    hist_len = self._actor_layout[1] if self._actor_layout is not None else 1

    policy = SettleActorCritic(
      num_obs,
      num_privileged_obs,
      self.env.num_actions,
      stage=self.stage,
      adapt_encoder_type=adapt_encoder_type,
      adapt_term_dims=term_dims,
      adapt_history_length=hist_len,
      adapt_hidden_dims=adapt_hidden_dims,
      use_phys_head=use_phys_head,
      **self.policy_cfg,
    ).to(self.device)

    # Lower-body AMP discriminator is enabled during teacher/finetune training
    # (skipped during adapt and during log_dir=None playback for fast startup).
    discriminator: Discriminator | None = None
    amp_data: AMPLoader | None = None
    amp_normalizer: Normalizer | None = None
    amp_motion_files = train_cfg.get("amp_motion_files", "")
    self.use_amp = (
      log_dir is not None
      and self.stage != "adapt"
      and bool(amp_motion_files)
      and "amp" in extras["observations"]
    )
    if self.use_amp:
      robot_entity = self.env.unwrapped.scene["robot"]
      amp_data = SettleAMPLoader(
        mirror_probability=train_cfg.get("amp_expert_mirror_probability", 0.5),
        motion_file=amp_motion_files,
        body_names=tuple(train_cfg["amp_body_names"]),
        anchor_name=train_cfg["amp_anchor_name"],
        all_body_names=robot_entity.body_names,
        device=self.device,
      )
      amp_obs_dim = extras["observations"]["amp"].shape[1]
      if amp_data.observation_dim != amp_obs_dim:
        raise ValueError(
          f"Lower-body AMP dim mismatch: loader={amp_data.observation_dim}, env={amp_obs_dim}"
        )
      amp_normalizer = Normalizer(amp_obs_dim)
      discriminator = Discriminator(
        amp_obs_dim * 2,
        train_cfg.get("amp_reward_coef", 0.3),
        list(train_cfg.get("amp_discr_hidden_dims", (512, 256))),
        self.device,
        train_cfg.get("amp_task_reward_lerp", 0.75),
      ).to(self.device)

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

    mirror_loss_coef = float(train_cfg.get("mirror_loss_coef", 1.0))
    adapt_mirror_coef = float(train_cfg.get("adapt_mirror_coef", 1.0))
    need_mirror = (
      log_dir is not None
      and (
        (self.stage != "adapt" and mirror_loss_coef > 0.0)
        or (self.stage == "adapt" and adapt_mirror_coef > 0.0)
      )
    )
    mirror_helper = (
      SettleMirrorHelper(
        self.env,
        obs_normalizer=self.obs_normalizer,
        privileged_obs_normalizer=self.privileged_obs_normalizer,
      )
      if need_mirror
      else None
    )
    self.alg = SettlePPO(
      policy,
      discriminator=discriminator,
      amp_data=amp_data,
      amp_normalizer=amp_normalizer,
      amp_replay_buffer_size=int(train_cfg.get("amp_replay_buffer_size", 100_000)),
      mirror_helper=mirror_helper,
      mirror_loss_coef=mirror_loss_coef,
      adapt_lr=float(train_cfg.get("adapt_lr", 3e-4)),
      adapt_min_lr=float(train_cfg.get("adapt_min_lr", 3e-5)),
      adapt_total_iters=int(train_cfg.get("max_iterations", 10_000)),
      adapt_action_distill_coef=float(train_cfg.get("adapt_action_distill_coef", 2.0)),
      adapt_phys_aux_coef=float(train_cfg.get("adapt_phys_aux_coef", 1.0)),
      adapt_mirror_coef=adapt_mirror_coef,
      teacher_reg_lambda=float(train_cfg.get("teacher_reg_lambda", 0.12)),
      teacher_reg_warmup_iters=max(int(train_cfg.get("max_iterations", 8_000)) // 2, 1),
      finetune_encoder_mode=train_cfg.get("finetune_encoder_mode", "detach"),
      finetune_latent_coef=float(train_cfg.get("finetune_latent_coef", 1.0)),
      finetune_phys_aux_coef=float(train_cfg.get("finetune_phys_aux_coef", 0.5)),
      finetune_phys_lr=float(train_cfg.get("finetune_phys_lr", 3e-5)),
      finetune_ema_tau=float(train_cfg.get("finetune_ema_tau", 0.04)),
      device=self.device,
      **self.alg_cfg,
      multi_gpu_cfg=self.multi_gpu_cfg,
    )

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
    self._carried_amp_state: dict | None = None

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
    if self.log_dir is not None and self.writer is None and not self.disable_logs:
      from torch.utils.tensorboard import SummaryWriter

      self.logger_type = "tensorboard"
      self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

    if init_at_random_ep_len:
      self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf, high=int(self.env.max_episode_length)
      )

    self.train_mode()
    obs, extras = _unpack_obs(self.env.get_observations())
    obs = self.obs_normalizer(obs.to(self.device))
    privileged_obs = self.privileged_obs_normalizer(
      extras["observations"][self.privileged_obs_type].to(self.device)
    )
    amp_obs = (
      extras["observations"]["amp"].to(self.device) if self.use_amp else None
    )
    phys_targets = extract_settle_phys_targets(self.env, self.device)

    ep_infos = []
    rewbuffer = deque(maxlen=500)
    lenbuffer = deque(maxlen=500)
    cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
    cur_episode_length = torch.zeros(
      self.env.num_envs, dtype=torch.float, device=self.device
    )

    start_iter = self.current_learning_iteration
    tot_iter = start_iter + num_learning_iterations
    for it in range(start_iter, tot_iter):
      step_counts = []
      start = time.time()
      with torch.inference_mode():
        for _ in range(self.num_steps_per_env):
          actions = self.alg.act(obs, privileged_obs)
          self.alg.record_phys_targets(phys_targets)
          obs, rewards, dones, infos = _unpack_step(
            *self.env.step(actions.to(self.env.device))
          )
          obs = self.obs_normalizer(obs.to(self.device))
          privileged_obs = self.privileged_obs_normalizer(
            infos["observations"][self.privileged_obs_type].to(self.device)
          )
          phys_targets = extract_settle_phys_targets(self.env, self.device)
          rewards = rewards.to(self.device)
          dones = dones.to(self.device)

          if self.use_amp and self.alg.discriminator is not None and amp_obs is not None:
            next_amp_obs = infos["observations"]["amp"].to(self.device)
            valid = dones == 0
            rewards = self.alg.discriminator.predict_amp_reward(
              amp_obs, next_amp_obs, rewards, normalizer=self.alg.amp_normalizer
            )[0]
            if valid.any():
              self.alg.record_amp_transition(amp_obs[valid], next_amp_obs[valid])
            amp_obs = next_amp_obs

          self.alg.process_env_step(rewards, dones, infos)

          if self.log_dir is not None:
            if "settle_steps" in infos:
              step_counts.append(infos["settle_steps"])
            if "episode" in infos:
              ep_infos.append(infos["episode"])
            elif "log" in infos:
              ep_infos.append(infos["log"])
            cur_reward_sum += rewards
            cur_episode_length += 1
            new_ids = (dones > 0).nonzero(as_tuple=False)
            rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
            lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
            cur_reward_sum[new_ids] = 0
            cur_episode_length[new_ids] = 0

        stop = time.time()
        collection_time = stop - start
        start = stop
        self.alg.compute_returns(privileged_obs)

      loss_dict = self.alg.update()
      stop = time.time()
      learn_time = stop - start
      self.current_learning_iteration = it
      if self.log_dir is not None and not self.disable_logs:
        self.log(locals())
        if step_counts:
          for key, value in step_metrics(torch.stack(step_counts).sum(0)).items():
            self.writer.add_scalar(key, value, it)
        for key, value in self.alg.last_phys_metrics.items():
          self.writer.add_scalar(f"PhysAux/{key}", value, it)
        if it % self.save_interval == 0:
          self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
      ep_infos.clear()
      if it == start_iter and not self.disable_logs and self.git_status_repos:
        store_code_state(self.log_dir, self.git_status_repos)

    if self.log_dir is not None and not self.disable_logs:
      self.save(
        os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt")
      )

  def train_mode(self) -> None:
    super().train_mode()
    self.alg.settle_policy.adapt_ema.eval()
    if self.stage != "teacher" and self.empirical_normalization:
      self.obs_normalizer.eval()
      self.privileged_obs_normalizer.eval()
    if self.stage == "adapt":
      self.alg.policy.critic.eval()
    if self.alg.discriminator is not None:
      self.alg.discriminator.train()

  def save(self, path: str, infos=None) -> None:
    pol = self.alg.settle_policy
    meta = {
      **(infos or {}),
      "settle_stage": self.stage,
      "adapt_encoder_type": pol.adapt_encoder_type,
      "adapt_term_dims": list(pol.adapt_term_dims) if pol.adapt_term_dims else None,
      "adapt_history_length": pol.adapt_history_length,
      "adapt_hidden_dims": list(pol.adapt_hidden_dims),
      "use_phys_head": pol.phys_head is not None,
      "finetune_encoder_mode": self.alg.finetune_encoder_mode,
      "adapt_step": self.alg.adapt_step,
      "teacher_step": self.alg.teacher_step,
    }
    saved_dict = {
      "model_state_dict": self.alg.policy.state_dict(),
      "optimizer_state_dict": self.alg.optimizer.state_dict(),
      "adapt_optimizer_state_dict": self.alg.adapt_optimizer.state_dict(),
      "iter": self.current_learning_iteration,
      "infos": meta,
    }
    if self.alg.discriminator is not None:
      saved_dict["discriminator_state_dict"] = self.alg.discriminator.state_dict()
      saved_dict["amp_normalizer"] = self.alg.amp_normalizer
    elif self._carried_amp_state is not None:
      saved_dict["discriminator_state_dict"] = self._carried_amp_state[
        "discriminator_state_dict"
      ]
      if self._carried_amp_state.get("amp_normalizer") is not None:
        saved_dict["amp_normalizer"] = self._carried_amp_state["amp_normalizer"]
    if self.empirical_normalization:
      saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
      saved_dict["privileged_obs_norm_state_dict"] = (
        self.privileged_obs_normalizer.state_dict()
      )
    torch.save(saved_dict, path)

  def _load_policy_weights(
    self,
    model_state_dict: dict[str, torch.Tensor],
    infos: dict | None,
    *,
    stage_transfer: bool,
  ) -> None:
    pol = self.alg.settle_policy
    if stage_transfer and self.stage in ("teacher", "adapt"):
      # Reuse teacher actor/critic/teacher_encoder strictly (with exact zero-padded
      # column remap when expanding legacy 44D critic commands to 47D); initialize
      # fresh upgraded adapt_encoder / phys_head when transferring from legacy layout.
      target_sd = pol.state_dict()
      merged = dict(target_sd)
      adapt_keys = [k for k in target_sd if k.startswith("adapt_encoder.")]
      phys_keys = [k for k in target_sd if k.startswith("phys_head.")]
      core_keys = [
        k
        for k in target_sd
        if not k.startswith(("adapt_encoder.", "adapt_ema.", "phys_head."))
      ]
      remapped_critic = False
      for k in core_keys:
        if k not in model_state_dict:
          raise RuntimeError(
            f"Incompatible teacher checkpoint parameter {k!r} for {self.stage} transfer."
          )
        src = model_state_dict[k]
        if src.shape == target_sd[k].shape:
          merged[k] = src
        elif (
          self.stage == "teacher"
          and k in ("teacher_encoder.0.0.weight", "critic.0.weight")
        ):
          expanded = _expand_critic_weight(src, target_sd[k].shape)
          if expanded is None:
            raise RuntimeError(
              f"Incompatible teacher checkpoint parameter {k!r} shape "
              f"{tuple(src.shape)} vs {tuple(target_sd[k].shape)}."
            )
          merged[k] = expanded
          remapped_critic = True
        else:
          raise RuntimeError(
            f"Incompatible teacher checkpoint parameter {k!r} for {self.stage} transfer."
          )
      if remapped_critic:
        print(
          "[INFO] Zero-padded legacy 44D critic command columns -> 47D "
          "(safe_norm, target_yaw_rate, rc_yaw_rate_active) for warm-start.",
          flush=True,
        )
      adapt_compat = all(
        k in model_state_dict and model_state_dict[k].shape == target_sd[k].shape
        for k in adapt_keys
      )
      if adapt_compat:
        for k in adapt_keys:
          merged[k] = model_state_dict[k]
      else:
        print(
          f"[INFO] Initialized fresh {pol.adapt_encoder_type} adapt_encoder "
          f"(source teacher used a different adapt_encoder layout).",
          flush=True,
        )
      phys_compat = bool(phys_keys) and all(
        k in model_state_dict and model_state_dict[k].shape == target_sd[k].shape
        for k in phys_keys
      )
      if phys_compat:
        for k in phys_keys:
          merged[k] = model_state_dict[k]
      elif phys_keys:
        print(
          "[INFO] Initialized fresh explicit physics auxiliary head for adapt stage.",
          flush=True,
        )
      pol.load_state_dict(merged, strict=True)
      pol.sync_adapt_ema(tau=1.0)
      return

    enc_type, term_dims, hist_len, hidden_dims, ckpt_has_phys = (
      _detect_checkpoint_adapt_spec(
        model_state_dict, infos, pol.num_actor_obs, self._actor_layout
      )
    )
    want_phys = ckpt_has_phys or (
      stage_transfer
      and self.stage == "finetune"
      and self.alg.finetune_phys_aux_coef > 0.0
    )
    layout_changed = (
      pol.adapt_encoder_type != enc_type
      or pol.adapt_term_dims != term_dims
      or pol.adapt_history_length != hist_len
      or (enc_type == "mlp" and pol.adapt_hidden_dims != hidden_dims)
      or ((pol.phys_head is not None) != want_phys)
    )
    if layout_changed:
      pol.rebuild_adapt_modules(
        adapt_encoder_type=enc_type,
        term_dims=term_dims,
        history_length=hist_len,
        hidden_dims=hidden_dims,
        use_phys_head=want_phys,
      )
      self.alg._rebuild_optimizers()

    target_sd = pol.state_dict()
    merged = dict(target_sd)
    has_ema_in_ckpt = any(k.startswith("adapt_ema.") for k in model_state_dict)
    for k, v in model_state_dict.items():
      if k not in target_sd:
        raise RuntimeError(f"Unexpected checkpoint parameter {k!r}.")
      if target_sd[k].shape == v.shape:
        merged[k] = v
      elif k in ("teacher_encoder.0.0.weight", "critic.0.weight"):
        expanded = _expand_critic_weight(v, target_sd[k].shape)
        if expanded is None:
          raise RuntimeError(f"Checkpoint parameter mismatch for {k!r}.")
        merged[k] = expanded
      else:
        raise RuntimeError(f"Checkpoint parameter mismatch for {k!r}.")
    pol.load_state_dict(merged, strict=True)
    if not has_ema_in_ckpt or (stage_transfer and self.stage == "finetune"):
      pol.sync_adapt_ema(tau=1.0)

  def load(
    self,
    path: str,
    load_optimizer: bool = True,
    *,
    stage_transfer: bool = False,
  ):
    loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
    infos = loaded_dict.get("infos") or {}
    source = infos.get("settle_stage")
    if source != self.stage and not stage_transfer:
      raise ValueError(
        f"{self.stage} policy requires a {self.stage} checkpoint, received {source!r}"
      )
    self._load_policy_weights(
      loaded_dict["model_state_dict"], infos, stage_transfer=stage_transfer
    )
    if "discriminator_state_dict" in loaded_dict:
      if self.alg.discriminator is not None:
        self.alg.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
        if "amp_normalizer" in loaded_dict and loaded_dict["amp_normalizer"] is not None:
          self.alg.amp_normalizer = loaded_dict["amp_normalizer"]
      else:
        self._carried_amp_state = {
          "discriminator_state_dict": copy.deepcopy(
            loaded_dict["discriminator_state_dict"]
          ),
          "amp_normalizer": copy.deepcopy(loaded_dict.get("amp_normalizer")),
        }
    if self.empirical_normalization:
      self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
      priv_norm_sd = loaded_dict["privileged_obs_norm_state_dict"]
      target_priv_width = int(self.privileged_obs_normalizer._mean.shape[-1])
      if int(priv_norm_sd["_mean"].shape[-1]) != target_priv_width:
        expanded_norm = _expand_normalizer_state(priv_norm_sd, target_priv_width)
        if expanded_norm is None:
          raise RuntimeError(
            f"Incompatible privileged_obs_norm width {priv_norm_sd['_mean'].shape[-1]} "
            f"vs {target_priv_width}."
          )
        priv_norm_sd = expanded_norm
      self.privileged_obs_normalizer.load_state_dict(priv_norm_sd)
    if not stage_transfer and self.stage == "finetune":
      loaded_mode = infos.get("finetune_encoder_mode", self.alg.finetune_encoder_mode)
      has_ema = any(
        k.startswith("adapt_ema.") for k in loaded_dict["model_state_dict"]
      )
      self.alg.settle_policy.use_adapt_ema = (loaded_mode == "detach") and has_ema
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
      self.alg.adapt_step = int(infos.get("adapt_step", loaded_dict["iter"]))
      self.alg.teacher_step = int(infos.get("teacher_step", loaded_dict["iter"]))
    else:
      self.alg.adapt_step = 0
      self.alg.teacher_step = 0
    return loaded_dict.get("infos")

  def get_inference_policy(self, device=None):
    self.eval_mode()
    if device is not None:
      self.alg.policy.to(device)
      self.obs_normalizer.to(device)
      self.privileged_obs_normalizer.to(device)

    def _infer(x):
      if hasattr(x, "keys"):
        actor_key = "actor" if "actor" in x else "policy"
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


@dataclass
class SettleRunnerCfg(RslRlOnPolicyRunnerCfg):
  """Runner config carrying lower-body AMP, temporal adapt, and physics aux settings."""

  amp_motion_files: str = PT2_SETTLE_MOTION_DIR
  amp_body_names: tuple[str, ...] = PT2_LOWER_AMP_BODY_NAMES
  amp_anchor_name: str = PT2_ANCHOR_NAME
  amp_reward_coef: float = 0.45
  amp_task_reward_lerp: float = 0.70
  amp_expert_mirror_probability: float = 0.5
  amp_discr_hidden_dims: tuple[int, ...] = (512, 256)
  amp_replay_buffer_size: int = 100_000
  mirror_loss_coef: float = 1.5
  # Upgraded Research-1 student adaptation & FACET-style finetune gradient isolation defaults:
  adapt_encoder_type: AdaptEncoderType = "tcn"
  adapt_hidden_dims: tuple[int, ...] = (256, 128)
  use_phys_head: bool = True
  adapt_lr: float = 3e-4
  adapt_min_lr: float = 3e-5
  adapt_action_distill_coef: float = 2.0
  adapt_phys_aux_coef: float = 1.0
  adapt_mirror_coef: float = 1.0
  teacher_reg_lambda: float = 0.12
  finetune_encoder_mode: FinetuneEncoderMode = "detach"
  finetune_latent_coef: float = 1.0
  finetune_phys_aux_coef: float = 0.5
  finetune_phys_lr: float = 3e-5
  finetune_ema_tau: float = 0.04


def pt2_settle_ppo_cfg(stage: Stage) -> SettleRunnerCfg:
  """Return PPO + latent adaptation + lower-body AMP config for one PT2 SETTLE stage."""
  return SettleRunnerCfg(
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
    max_iterations=30_000
    if stage == "teacher"
    else (10_000 if stage == "adapt" else 20_000),
    upload_model=False,
    amp_motion_files=PT2_SETTLE_MOTION_DIR,
    amp_body_names=PT2_LOWER_AMP_BODY_NAMES,
    amp_anchor_name=PT2_ANCHOR_NAME,
    amp_reward_coef=0.45,
    amp_task_reward_lerp=0.70,
    amp_discr_hidden_dims=(512, 256),
    amp_replay_buffer_size=100_000,
  )
