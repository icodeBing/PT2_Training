"""Export a trained feed-forward policy to ONNX without creating an environment."""

from __future__ import annotations

import argparse
import inspect
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from _mjlab_compat import patch_warp_context_for_mjlab

patch_warp_context_for_mjlab()

import torch


_LINEAR_PARAMETER_RE = re.compile(r"^(\d+)\.(weight|bias)$")


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Export an RSL-RL actor checkpoint to ONNX without starting MuJoCo, "
      "Warp, a renderer, or a viewer."
    )
  )
  parser.add_argument(
    "task",
    nargs="?",
    help="Registered mjlab task, for example Mobo-Symmetry-AMP-Flat.",
  )
  parser.add_argument(
    "--checkpoint-file",
    required=True,
    type=Path,
    help="Path to model_*.pt.",
  )
  parser.add_argument(
    "--output-file",
    type=Path,
    help=(
      "Output ONNX path. By default it is written to "
      "<checkpoint-dir>/export/<task>_<checkpoint>.onnx."
    ),
  )
  parser.add_argument(
    "--activation",
    choices=("elu", "selu", "relu", "crelu", "lrelu", "tanh", "sigmoid", "identity"),
    help="Actor activation override. Normally this is read from the task RL config.",
  )
  parser.add_argument(
    "--opset-version",
    type=int,
    default=18,
    help="ONNX opset version (default: 18, the same as play.py).",
  )
  parser.add_argument(
    "--allow-missing-normalizer",
    action="store_true",
    help=(
      "Export without observation normalization even when the task config enables it. "
      "Only use this for checkpoints trained without empirical normalization."
    ),
  )
  return parser.parse_args()


def _get_config_value(value: Any, name: str, default: Any = None) -> Any:
  if isinstance(value, Mapping):
    return value.get(name, default)
  return getattr(value, name, default)


def _load_task_policy_settings(task_id: str) -> tuple[str, bool | None]:
  """Read actor-only settings from the registry without constructing an env."""
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from mjlab.tasks.registry import load_rl_cfg

  agent_cfg = load_rl_cfg(task_id)
  actor_cfg = _get_config_value(agent_cfg, "actor")
  if actor_cfg is not None:
    activation = _get_config_value(actor_cfg, "activation")
    normalization = _get_config_value(actor_cfg, "obs_normalization")
  else:
    policy_cfg = _get_config_value(agent_cfg, "policy")
    activation = _get_config_value(policy_cfg, "activation")
    normalization = _get_config_value(agent_cfg, "empirical_normalization")

  if not isinstance(activation, str):
    raise ValueError(f"Task {task_id!r} does not define an actor activation.")
  return activation, bool(normalization) if normalization is not None else None


def _load_run_policy_settings(checkpoint_path: Path) -> tuple[str, bool | None] | None:
  """Read actor settings from the ``params/agent.yaml`` saved beside a run.

  rsl_rl snapshots the exact runner configuration in the run directory, so this
  still works when the task is no longer registered (or its config module was
  removed from the checkout).
  """
  import yaml

  agent_path = checkpoint_path.parent / "params" / "agent.yaml"
  if not agent_path.is_file():
    return None
  try:
    # The snapshot uses rsl_rl's ``!!python/tuple`` tags, so a safe loader fails.
    agent_cfg = yaml.unsafe_load(agent_path.read_text())
  except Exception:
    return None
  if not isinstance(agent_cfg, Mapping):
    return None

  actor_cfg = _get_config_value(agent_cfg, "actor")
  policy_cfg = _get_config_value(agent_cfg, "policy")
  source = actor_cfg if actor_cfg is not None else policy_cfg
  activation = _get_config_value(source, "activation")
  normalization = _get_config_value(source, "obs_normalization")
  if normalization is None:
    normalization = _get_config_value(agent_cfg, "empirical_normalization")
  if not isinstance(activation, str):
    return None
  return activation, bool(normalization) if normalization is not None else None


def _resolve_policy_settings(
  args: argparse.Namespace,
  checkpoint_path: Path,
) -> tuple[str, bool | None]:
  if args.activation is not None:
    return args.activation, None
  if args.task is None:
    raise ValueError("Provide TASK or pass --activation explicitly.")
  try:
    return _load_task_policy_settings(args.task)
  except Exception as exc:
    fallback = _load_run_policy_settings(checkpoint_path)
    if fallback is not None:
      print(
        f"[WARN]: Could not load task {args.task!r} from the registry "
        f"({type(exc).__name__}: {exc}); using the run's params/agent.yaml instead."
      )
      return fallback
    raise RuntimeError(
      f"Could not load RL config for task {args.task!r}. "
      "Run this command from the repository root, or pass --activation explicitly. "
      f"Underlying error: {type(exc).__name__}: {exc}"
    ) from exc


def _strip_prefix(value: str, prefix: str) -> str:
  while value.startswith(prefix):
    value = value[len(prefix) :]
  return value


def _extract_actor_state(checkpoint: Mapping[str, Any]) -> dict[str, torch.Tensor]:
  """Return actor Sequential parameters with keys such as ``0.weight``."""
  if isinstance(checkpoint.get("model_state_dict"), Mapping):
    source = checkpoint["model_state_dict"]
    source_name = "model_state_dict"
    accepted_prefixes = ("actor.",)
  elif isinstance(checkpoint.get("actor_state_dict"), Mapping):
    source = checkpoint["actor_state_dict"]
    source_name = "actor_state_dict"
    accepted_prefixes = ("mlp.", "actor.")
  else:
    raise KeyError(
      "Checkpoint contains neither model_state_dict nor actor_state_dict. "
      f"Available keys: {sorted(str(key) for key in checkpoint.keys())}"
    )

  actor_state: dict[str, torch.Tensor] = {}
  for original_key, value in source.items():
    if not isinstance(original_key, str) or not isinstance(value, torch.Tensor):
      continue
    key = _strip_prefix(original_key, "module.")
    for prefix in accepted_prefixes:
      if key.startswith(prefix):
        actor_state[key[len(prefix) :]] = value.detach().cpu()
        break

  if not actor_state:
    raise KeyError(f"No actor MLP tensors were found in {source_name}.")
  return actor_state


def _find_normalizer_state(checkpoint: Mapping[str, Any]) -> Mapping[str, Any] | None:
  for key in ("obs_norm_state_dict", "actor_obs_normalizer_state_dict"):
    value = checkpoint.get(key)
    if isinstance(value, Mapping):
      return value

  # Some newer runner checkpoints group normalizers below one top-level key.
  grouped = checkpoint.get("normalizers_state_dict")
  if isinstance(grouped, Mapping):
    for key in ("actor", "policy", "obs", "observation"):
      value = grouped.get(key)
      if isinstance(value, Mapping):
        return value
    if "_mean" in grouped and "_std" in grouped:
      return grouped
  return None


def _normalizer_tensors(
  state: Mapping[str, Any] | None,
  num_obs: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
  if state is None:
    return None

  mean = state.get("_mean", state.get("mean"))
  std = state.get("_std", state.get("std"))
  if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
    raise KeyError("Observation normalizer state has no tensor _mean/_std values.")

  mean = mean.detach().cpu().to(dtype=torch.float32).reshape(1, -1)
  std = std.detach().cpu().to(dtype=torch.float32).reshape(1, -1)
  if mean.shape[1] != num_obs or std.shape[1] != num_obs:
    raise ValueError(
      "Observation normalizer dimension does not match actor input: "
      f"mean={mean.shape[1]}, std={std.shape[1]}, actor={num_obs}."
    )
  return mean, std


def _make_activation(name: str) -> torch.nn.Module:
  activations: dict[str, type[torch.nn.Module]] = {
    "elu": torch.nn.ELU,
    "selu": torch.nn.SELU,
    "relu": torch.nn.ReLU,
    "crelu": torch.nn.CELU,
    "lrelu": torch.nn.LeakyReLU,
    "tanh": torch.nn.Tanh,
    "sigmoid": torch.nn.Sigmoid,
    "identity": torch.nn.Identity,
  }
  return activations[name]()


def _build_actor(actor_state: Mapping[str, torch.Tensor], activation: str) -> torch.nn.Sequential:
  indices = sorted(
    {
      int(match.group(1))
      for key in actor_state
      if (match := _LINEAR_PARAMETER_RE.fullmatch(key)) and match.group(2) == "weight"
    }
  )
  if not indices:
    raise ValueError("Actor state contains no numbered Linear layer weights.")

  layers: list[torch.nn.Module] = []
  previous_output: int | None = None
  for position, index in enumerate(indices):
    weight_key = f"{index}.weight"
    bias_key = f"{index}.bias"
    weight = actor_state[weight_key]
    bias = actor_state.get(bias_key)
    if weight.ndim != 2 or bias is None or bias.ndim != 1:
      raise ValueError(f"Actor layer {index} is not a Linear weight/bias pair.")
    out_features, in_features = weight.shape
    if bias.numel() != out_features:
      raise ValueError(f"Actor layer {index} has an incompatible bias shape.")
    if previous_output is not None and in_features != previous_output:
      raise ValueError(
        f"Actor layer {index} expects {in_features} inputs after a {previous_output}-D layer."
      )

    linear = torch.nn.Linear(in_features, out_features)
    with torch.no_grad():
      linear.weight.copy_(weight.to(dtype=torch.float32))
      linear.bias.copy_(bias.to(dtype=torch.float32))
    layers.append(linear)
    previous_output = out_features
    if position != len(indices) - 1:
      layers.append(_make_activation(activation))

  return torch.nn.Sequential(*layers)


class _OnnxPolicy(torch.nn.Module):
  def __init__(
    self,
    actor: torch.nn.Module,
    normalizer: tuple[torch.Tensor, torch.Tensor] | None,
  ) -> None:
    super().__init__()
    self.actor = actor
    if normalizer is None:
      self.normalization_enabled = False
      self.register_buffer("obs_mean", torch.empty(0))
      self.register_buffer("obs_std", torch.empty(0))
    else:
      self.normalization_enabled = True
      self.register_buffer("obs_mean", normalizer[0])
      self.register_buffer("obs_std", normalizer[1])

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    if self.normalization_enabled:
      # Matches rsl_rl.modules.EmpiricalNormalization.forward exactly.
      obs = (obs - self.obs_mean) / (self.obs_std + 1.0e-2)
    return self.actor(obs)


def _onnx_export_kwargs() -> dict[str, Any]:
  try:
    parameters = inspect.signature(torch.onnx.export).parameters
  except (TypeError, ValueError):
    return {}
  kwargs: dict[str, Any] = {}
  # PyTorch 2.9 changes the default to the dynamo exporter, which also needs
  # onnxscript. The legacy exporter matches the path currently used by play.py.
  if "dynamo" in parameters:
    kwargs["dynamo"] = False
  if "external_data" in parameters:
    kwargs["external_data"] = False
  elif "use_external_data_format" in parameters:
    kwargs["use_external_data_format"] = False
  return kwargs


def _inline_external_data(output_path: Path) -> None:
  data_path = Path(str(output_path) + ".data")
  if not data_path.exists():
    return
  try:
    import onnx
  except ImportError as exc:
    raise RuntimeError(
      f"Exporter created {data_path.name}; install onnx so it can be merged into one file."
    ) from exc

  model = onnx.load(str(output_path), load_external_data=True)
  onnx.save_model(model, str(output_path), save_as_external_data=False)
  data_path.unlink(missing_ok=True)


def _check_onnx(output_path: Path) -> None:
  try:
    import onnx
  except ImportError:
    print("[WARN]: onnx is not installed; skipped ONNX checker validation.")
    return
  model = onnx.load(str(output_path), load_external_data=False)
  onnx.checker.check_model(model)


def _default_output_path(task_id: str | None, checkpoint_path: Path) -> Path:
  safe_task = (task_id or "policy").replace("/", "_").replace(":", "_")
  return checkpoint_path.parent / "export" / f"{safe_task}_{checkpoint_path.stem}.onnx"


def main() -> None:
  args = _parse_args()
  checkpoint_path = args.checkpoint_file.expanduser().resolve()
  if not checkpoint_path.is_file():
    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

  activation, task_uses_normalizer = _resolve_policy_settings(args, checkpoint_path)
  output_path = (
    args.output_file.expanduser().resolve()
    if args.output_file is not None
    else _default_output_path(args.task, checkpoint_path).resolve()
  )

  print(f"[INFO]: Loading checkpoint on CPU: {checkpoint_path}")
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
  if not isinstance(checkpoint, Mapping):
    raise TypeError(f"Expected a checkpoint dictionary, got {type(checkpoint).__name__}.")

  actor_state = _extract_actor_state(checkpoint)
  actor = _build_actor(actor_state, activation)
  linear_layers = [module for module in actor if isinstance(module, torch.nn.Linear)]
  first_linear = linear_layers[0]
  last_linear = linear_layers[-1]
  normalizer = _normalizer_tensors(_find_normalizer_state(checkpoint), first_linear.in_features)
  if task_uses_normalizer and normalizer is None and not args.allow_missing_normalizer:
    raise RuntimeError(
      "The task enables actor observation normalization, but the checkpoint has no "
      "obs_norm_state_dict. Refusing to export a behaviorally different policy. "
      "Use --allow-missing-normalizer only if this checkpoint was trained without it."
    )

  policy = _OnnxPolicy(actor, normalizer).eval()
  dummy_obs = torch.zeros(1, first_linear.in_features, dtype=torch.float32)
  with torch.inference_mode():
    actions = policy(dummy_obs)
  if actions.shape != (1, last_linear.out_features):
    raise RuntimeError(f"Unexpected actor output shape: {tuple(actions.shape)}")
  if not torch.isfinite(actions).all():
    raise RuntimeError("Actor produced non-finite actions before export.")

  output_path.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(
    policy,
    dummy_obs,
    str(output_path),
    export_params=True,
    opset_version=args.opset_version,
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    **_onnx_export_kwargs(),
  )
  _inline_external_data(output_path)
  _check_onnx(output_path)

  linear_dims = [f"{module.in_features}->{module.out_features}" for module in linear_layers]
  print(f"[INFO]: Actor layers: {', '.join(linear_dims)}; activation={activation}")
  print(f"[INFO]: Observation normalization included: {normalizer is not None}")
  print(
    f"[INFO]: ONNX input/output: obs[batch,{first_linear.in_features}] "
    f"-> actions[batch,{last_linear.out_features}]"
  )
  print(f"[INFO]: Exported ONNX policy to: {output_path}")


if __name__ == "__main__":
  main()
