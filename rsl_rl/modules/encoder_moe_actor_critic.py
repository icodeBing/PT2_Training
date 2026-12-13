from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


class _SoftBound(nn.Module):
  """Parameter-free smooth bound, also included in actor-only ONNX exports."""

  def __init__(self, limit: float):
    super().__init__()
    if not math.isfinite(limit) or limit <= 0:
      raise ValueError("Network bounds must be finite and positive.")
    self.limit = float(limit)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Preserve the ordinary operating range exactly. The tail joins it with
    # derivative 1 and approaches the limit smoothly, unlike a hard clamp.
    knee = self.limit / 2
    tail = knee + knee * torch.tanh((x.abs() - knee) / knee)
    return torch.where(x.abs() <= knee, x, x.sign() * tail)


def _activation(act_name: str) -> nn.Module:
  if act_name == "ReLU":
    return nn.ReLU()
  if act_name == "LeakyReLU":
    return nn.LeakyReLU()
  return resolve_nn_activation(act_name.lower())


def _conv_output_resolution(
  h: int,
  w: int,
  kernel_size: int,
  stride: int,
  padding: int,
  maxpool_stride: int,
) -> tuple[int, int]:
  h = (h + 2 * padding - kernel_size) // stride + 1
  w = (w + 2 * padding - kernel_size) // stride + 1
  if maxpool_stride > 1:
    h = (h - maxpool_stride) // maxpool_stride + 1
    w = (w - maxpool_stride) // maxpool_stride + 1
  return h, w


class _Conv2dHead(nn.Module):
  """Compact convolutional depth encoder used by the local watch policy."""

  def __init__(
    self,
    image_shape: tuple[int, int, int],
    channels: tuple[int, ...] | list[int],
    kernel_sizes: tuple[int, ...] | list[int],
    strides: tuple[int, ...] | list[int],
    paddings: tuple[int, ...] | list[int],
    hidden_sizes: tuple[int, ...] | list[int],
    output_size: int,
    nonlinearity: str = "ReLU",
    use_maxpool: bool = False,
    hidden_bound: float | None = None,
    output_bound: float | None = None,
  ):
    super().__init__()
    channels = list(channels)
    kernel_sizes = list(kernel_sizes)
    strides = list(strides)
    paddings = list(paddings)
    hidden_sizes = list(hidden_sizes)
    self._image_shape_tuple = image_shape

    in_channels, h, w = image_shape
    if len(paddings) == 0:
      paddings = [0] * len(channels)
    if len(channels) != len(kernel_sizes) or len(channels) != len(strides) or len(channels) != len(paddings):
      raise ValueError("Depth encoder channel/kernel/stride/padding lengths must match.")

    activation = _activation(nonlinearity)
    if hidden_bound is not None:
      activation = nn.Sequential(activation, _SoftBound(hidden_bound))
    conv_layers: list[nn.Module] = []
    current_in = in_channels
    for out_channels, kernel_size, stride, padding in zip(
      channels, kernel_sizes, strides, paddings
    ):
      if use_maxpool:
        conv_stride = 1
        pool_stride = stride
      else:
        conv_stride = stride
        pool_stride = 1
      conv_layers.append(
        nn.Conv2d(
          in_channels=current_in,
          out_channels=out_channels,
          kernel_size=kernel_size,
          stride=conv_stride,
          padding=padding,
        )
      )
      conv_layers.append(activation)
      if pool_stride > 1:
        conv_layers.append(nn.MaxPool2d(kernel_size=pool_stride, stride=pool_stride))
      h, w = _conv_output_resolution(h, w, kernel_size, conv_stride, padding, pool_stride)
      current_in = out_channels

    self.conv = nn.Sequential(*conv_layers)
    conv_out_size = current_in * h * w

    head_layers: list[nn.Module] = []
    current_dim = conv_out_size
    for hidden_size in hidden_sizes:
      head_layers.append(nn.Linear(current_dim, hidden_size))
      head_layers.append(activation)
      current_dim = hidden_size
    head_layers.append(nn.Linear(current_dim, output_size))
    self.head = nn.Sequential(*head_layers)
    self.output_size = output_size
    self.output_bound = _SoftBound(output_bound) if output_bound is not None else nn.Identity()

  def forward(self, depth_flat: torch.Tensor) -> torch.Tensor:
    c, h, w = self._image_shape_tuple
    x = depth_flat.reshape(depth_flat.shape[0], c, h, w)
    x = self.conv(x)
    x = x.reshape(x.shape[0], -1)
    return self.output_bound(self.head(x))


class _MoE(nn.Module):
  def __init__(
    self,
    input_dim: int,
    output_dim: int,
    num_experts: int,
    expert_hidden_dims: list[int],
    activation: nn.Module,
    output_bound: float | None = None,
  ):
    super().__init__()
    self.output_bound = _SoftBound(output_bound) if output_bound is not None else nn.Identity()
    self.gate = self._build_gate(input_dim, num_experts, activation)
    self.experts = nn.ModuleList(
      [
        self._build_expert(input_dim, output_dim, expert_hidden_dims, activation)
        for _ in range(num_experts)
      ]
    )

  @staticmethod
  def _build_gate(input_dim: int, num_experts: int, activation: nn.Module) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, num_experts))

  @staticmethod
  def _build_expert(
    input_dim: int,
    output_dim: int,
    hidden_dims: list[int],
    activation: nn.Module,
  ) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = input_dim
    for hidden_dim in hidden_dims:
      layers.append(nn.Linear(current_dim, hidden_dim))
      layers.append(activation)
      current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    gate_scores = torch.softmax(self.gate(x), dim=-1)
    expert_outputs = torch.stack([self.output_bound(expert(x)) for expert in self.experts], dim=1)
    return torch.einsum("be,beo->bo", gate_scores, expert_outputs)


class _EncoderMoEBlock(nn.Module):
  def __init__(
    self,
    num_obs: int,
    depth_image_shape: tuple[int, int, int],
    depth_encoder_channels: tuple[int, ...] | list[int],
    depth_encoder_kernel_sizes: tuple[int, ...] | list[int],
    depth_encoder_strides: tuple[int, ...] | list[int],
    depth_encoder_paddings: tuple[int, ...] | list[int],
    depth_encoder_hidden_sizes: tuple[int, ...] | list[int],
    depth_encoder_output_size: int,
    depth_encoder_nonlinearity: str,
    depth_encoder_use_maxpool: bool,
    num_moe_experts: int,
    expert_hidden_dims: list[int],
    output_dim: int,
    activation: nn.Module,
    observation_bound: float | None = None,
    hidden_bound: float | None = None,
    depth_embedding_bound: float | None = None,
    output_bound: float | None = None,
  ):
    super().__init__()
    self.observation_bound = observation_bound
    if observation_bound is not None and (not math.isfinite(observation_bound) or observation_bound <= 0):
      raise ValueError("Observation bound must be finite and positive.")
    if hidden_bound is not None:
      activation = nn.Sequential(activation, _SoftBound(hidden_bound))
    self.depth_numel = math.prod(depth_image_shape)
    self.proprio_dim = num_obs - self.depth_numel
    if self.proprio_dim < 0:
      raise ValueError(
        f"Observation dim {num_obs} is smaller than depth image dim {self.depth_numel}."
      )

    self.depth_head = _Conv2dHead(
      image_shape=depth_image_shape,
      channels=depth_encoder_channels,
      kernel_sizes=depth_encoder_kernel_sizes,
      strides=depth_encoder_strides,
      paddings=depth_encoder_paddings,
      hidden_sizes=depth_encoder_hidden_sizes,
      output_size=depth_encoder_output_size,
      nonlinearity=depth_encoder_nonlinearity,
      use_maxpool=depth_encoder_use_maxpool,
      hidden_bound=hidden_bound,
      output_bound=depth_embedding_bound,
    )
    self.moe = _MoE(
      input_dim=self.proprio_dim + depth_encoder_output_size,
      output_dim=output_dim,
      num_experts=num_moe_experts,
      expert_hidden_dims=expert_hidden_dims,
      activation=activation,
      output_bound=output_bound,
    )

  def forward(self, observations: torch.Tensor) -> torch.Tensor:
    if self.observation_bound is not None:
      observations = observations.clamp(-self.observation_bound, self.observation_bound)
    if self.depth_numel == 0:
      return self.moe(observations)
    depth = observations[:, self.proprio_dim :]
    proprio = observations[:, : self.proprio_dim]
    depth_embedding = self.depth_head(depth)
    fused = torch.cat([proprio, depth_embedding], dim=-1)
    return self.moe(fused)


class EncoderMoEActorCritic(nn.Module):
  """Local encoder + MoE actor-critic for the Yidong parkour policy.

  The flattened observation is interpreted as ``[proprioception..., depth_image...]``.
  ``depth_image`` must be the last concatenated observation term and have shape
  ``(frames, height, width)`` before flattening.
  """

  is_recurrent = False

  def __init__(
    self,
    num_actor_obs: int,
    num_critic_obs: int,
    num_actions: int,
    actor_hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
    critic_hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
    activation: str = "elu",
    init_noise_std: float = 1.0,
    noise_std_type: str = "scalar",
    num_moe_experts: int = 4,
    depth_image_shape: tuple[int, int, int] = (8, 18, 32),
    depth_encoder_channels: tuple[int, ...] | list[int] = (4,),
    depth_encoder_kernel_sizes: tuple[int, ...] | list[int] = (3,),
    depth_encoder_strides: tuple[int, ...] | list[int] = (1,),
    depth_encoder_paddings: tuple[int, ...] | list[int] = (1,),
    depth_encoder_hidden_sizes: tuple[int, ...] | list[int] = (256, 256),
    depth_encoder_output_size: int = 128,
    depth_encoder_nonlinearity: str = "ReLU",
    depth_encoder_use_maxpool: bool = True,
    observation_bound: float | None = None,
    hidden_bound: float | None = None,
    depth_embedding_bound: float | None = None,
    action_mean_bound: float | None = None,
    noise_std_bounds: tuple[float, float] | None = None,
    **kwargs,
  ):
    if kwargs:
      print(
        "EncoderMoEActorCritic.__init__ got unexpected arguments, which will be ignored: "
        + str([key for key in kwargs.keys()])
      )
    super().__init__()

    self.num_actor_obs = num_actor_obs
    self.num_critic_obs = num_critic_obs
    self.num_actions = num_actions
    activation_module = resolve_nn_activation(activation)

    self.actor = _EncoderMoEBlock(
      num_obs=num_actor_obs,
      depth_image_shape=depth_image_shape,
      depth_encoder_channels=depth_encoder_channels,
      depth_encoder_kernel_sizes=depth_encoder_kernel_sizes,
      depth_encoder_strides=depth_encoder_strides,
      depth_encoder_paddings=depth_encoder_paddings,
      depth_encoder_hidden_sizes=depth_encoder_hidden_sizes,
      depth_encoder_output_size=depth_encoder_output_size,
      depth_encoder_nonlinearity=depth_encoder_nonlinearity,
      depth_encoder_use_maxpool=depth_encoder_use_maxpool,
      num_moe_experts=num_moe_experts,
      expert_hidden_dims=list(actor_hidden_dims),
      output_dim=num_actions,
      activation=activation_module,
      observation_bound=observation_bound,
      hidden_bound=hidden_bound,
      depth_embedding_bound=depth_embedding_bound,
      output_bound=action_mean_bound,
    )
    self.critic = _EncoderMoEBlock(
      num_obs=num_critic_obs,
      depth_image_shape=depth_image_shape,
      depth_encoder_channels=depth_encoder_channels,
      depth_encoder_kernel_sizes=depth_encoder_kernel_sizes,
      depth_encoder_strides=depth_encoder_strides,
      depth_encoder_paddings=depth_encoder_paddings,
      depth_encoder_hidden_sizes=depth_encoder_hidden_sizes,
      depth_encoder_output_size=depth_encoder_output_size,
      depth_encoder_nonlinearity=depth_encoder_nonlinearity,
      depth_encoder_use_maxpool=depth_encoder_use_maxpool,
      num_moe_experts=num_moe_experts,
      expert_hidden_dims=list(critic_hidden_dims),
      output_dim=1,
      activation=activation_module,
      observation_bound=observation_bound,
      hidden_bound=hidden_bound,
      depth_embedding_bound=depth_embedding_bound,
    )

    self.noise_std_type = noise_std_type
    if noise_std_bounds is not None:
      lo, hi = noise_std_bounds
      if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
        raise ValueError("Noise standard deviation bounds must satisfy 0 < min <= max.")
    self.noise_std_bounds = noise_std_bounds
    if self.noise_std_type == "scalar":
      self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
    elif self.noise_std_type == "log":
      self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
    else:
      raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}.")

    self.enforce_std_bounds()

    self.distribution: Normal | None = None
    Normal.set_default_validate_args(False)

  def reset(self, dones=None):
    pass

  def forward(self):
    raise NotImplementedError

  @property
  def action_mean(self):
    return self.distribution.mean

  @property
  def action_std(self):
    return self.distribution.stddev

  @property
  def entropy(self):
    return self.distribution.entropy().sum(dim=-1)

  def update_distribution(self, observations):
    mean = self.actor(observations)
    if self.noise_std_type == "scalar":
      std = torch.clamp_min(self.std, 1.0e-6).expand_as(mean)
    elif self.noise_std_type == "log":
      log_std = self.log_std
      if self.noise_std_bounds is not None:
        log_std = log_std.clamp(math.log(self.noise_std_bounds[0]), math.log(self.noise_std_bounds[1]))
      std = torch.clamp_min(torch.exp(log_std), 1.0e-6).expand_as(mean)
    else:
      raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}.")
    if self.noise_std_bounds is not None:
      std = std.clamp(*self.noise_std_bounds)
    self.distribution = Normal(mean, std)

  @torch.no_grad()
  def enforce_std_bounds(self):
    """Project the learned parameter too, so optimizer momentum cannot wind it up."""
    if self.noise_std_bounds is not None:
      if self.noise_std_type == "scalar":
        self.std.clamp_(*self.noise_std_bounds)
      else:
        self.log_std.clamp_(*(math.log(v) for v in self.noise_std_bounds))

  def act(self, observations, **kwargs):
    self.update_distribution(observations)
    return self.distribution.sample()

  def get_actions_log_prob(self, actions):
    return self.distribution.log_prob(actions).sum(dim=-1)

  def act_inference(self, observations):
    return self.actor(observations)

  def evaluate(self, critic_observations, **kwargs):
    return self.critic(critic_observations)

  @torch.no_grad()
  def stability_metrics(self, observations):
    """Report the unbounded activations too, so saturation cannot hide drift."""
    actor = self.actor
    if actor.observation_bound is None:
      return {}
    x = observations.clamp(-actor.observation_bound, actor.observation_bound)
    depth = x[:, actor.proprio_dim:].reshape(-1, *actor.depth_head._image_shape_tuple)
    conv = actor.depth_head.conv(depth).flatten(1)
    raw_embedding = actor.depth_head.head(conv)
    embedding = actor.depth_head.output_bound(raw_embedding)
    fused = torch.cat((x[:, :actor.proprio_dim], embedding), dim=-1)
    raw_experts = torch.stack([expert(fused) for expert in actor.moe.experts], dim=1)
    output_bound = actor.moe.output_bound
    metrics = {
      "depth_embedding_raw_abs_max": float(raw_embedding.abs().max()),
      "depth_embedding_abs_max": float(embedding.abs().max()),
      "expert_output_raw_abs_max": float(raw_experts.abs().max()),
      "action_mean_abs_max": float(actor(observations).abs().max()),
    }
    if isinstance(output_bound, _SoftBound):
      metrics["expert_saturation_fraction"] = float(
        (raw_experts.abs() > output_bound.limit).float().mean()
      )
    return metrics
