import copy
import inspect
import os
import tempfile
from functools import partial

import numpy as np
import torch
import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from rsl_rl.runners.amp_on_policy_runner import AmpOnPolicyRunner


class _OnnxPolicyWrapper(torch.nn.Module):
  """Wrap an independent actor and its normalization for ONNX export.
  
  Includes the obs normalizer so the exported ONNX model expects raw observations
  and C++ deployment does not need to implement normalization separately.
  """

  def __init__(self, actor, obs_normalizer=None):
    super().__init__()
    self.actor = actor
    self.obs_normalizer = obs_normalizer

  def forward(self, obs):
    if self.obs_normalizer is not None:
      obs = self.obs_normalizer(obs)
    return self.actor(obs)


def _onnx_export_kwargs_single_file() -> dict:
  """Build kwargs that request single-file ONNX export across torch versions."""
  try:
    params = inspect.signature(torch.onnx.export).parameters
  except (TypeError, ValueError):
    return {}

  if "external_data" in params:
    return {"external_data": False}
  if "use_external_data_format" in params:
    return {"use_external_data_format": False}
  return {}


def _inline_external_onnx_data(onnx_path: str) -> None:
  """Merge external tensor data back into a single ONNX file if needed."""
  data_path = f"{onnx_path}.data"
  if not os.path.exists(data_path):
    return

  try:
    import onnx

    model = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(model, onnx_path, save_as_external_data=False)
    if os.path.exists(data_path):
      os.remove(data_path)
    print(f"[INFO]: Inlined external ONNX data into single file: {onnx_path}")
  except Exception as exc:
    print(f"[WARN]: Failed to inline ONNX external data for {onnx_path}: {exc}")


class AMPOnPolicyRunner(AmpOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def _export_policy_to_onnx(self, path: str, filename: str = "policy.onnx"):
    """Export the actor network to ONNX using the local ActorCritic model.
    
    The exported model includes the obs normalizer (if empirical_normalization
    is enabled) so that the ONNX model expects raw observations directly.
    """
    policy = self.alg.policy
    # Export independent modules: eval()/cpu() must never mutate the live model.
    # Copy just the actor, since the policy's cached distribution can hold a graph.
    obs_normalizer = (
      copy.deepcopy(self.obs_normalizer) if self.empirical_normalization else None
    )
    wrapper = _OnnxPolicyWrapper(copy.deepcopy(policy.actor), obs_normalizer)
    wrapper.cpu().eval()
    num_obs = getattr(policy, "num_actor_obs", None)
    if num_obs is None:
      num_obs = policy.actor[0].in_features
    dummy_input = torch.zeros(1, num_obs)
    os.makedirs(path, exist_ok=True)
    torch.onnx.export(
      wrapper,
      dummy_input,
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      input_names=["obs"],
      output_names=["actions"],
      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
      **_onnx_export_kwargs_single_file(),
    )
    _inline_external_onnx_data(os.path.join(path, filename))

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = "policy.onnx"
    self._export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    _inline_external_onnx_data(onnx_path)
    if self.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))


class FiniteSafeAMPOnPolicyRunner(AMPOnPolicyRunner):
  """AMP runner that isolates non-finite or numerically unstable rows."""

  drop_non_finite_transitions = True
  # Prevent large-but-finite simulator values from contaminating observation
  # normalization and PPO returns before they eventually overflow to Inf.
  invalid_transition_abs_limit = 1.0e4
  # Write ``<run>/diagnostics/bad_data.jsonl`` plus a summary on exit/failure,
  # so an unexpected stop still says which env/field/value was bad.
  record_bad_data = True


class PT2StairV1AMPOnPolicyRunner(FiniteSafeAMPOnPolicyRunner):
  """Finite-safe AMP runner with PT2_stair_v1-only terrain conditioning."""

  # A sampled action outside the environment's clip range is an early signal
  # that this policy row is unstable. Reset that environment before the sample
  # reaches MuJoCo, and keep the transition out of the learning buffers.
  invalid_action_abs_limit = 20.0

  def _stability_config(self):
    return {
      "version": 1,
      "policy": {key: self.cfg.get("policy", {}).get(key) for key in (
        "observation_bound", "hidden_bound", "depth_embedding_bound",
        "action_mean_bound", "noise_std_bounds",
      )},
      "update_safety": self.cfg.get("algorithm", {}).get("update_safety"),
      "normalize_initial_observations": self.cfg.get("normalize_initial_observations", False),
      "invalid_action_abs_limit": self.invalid_action_abs_limit,
    }

  def save(self, path: str, infos=None):
    infos = dict(infos or {})
    infos["pt2_stair_v1_stability"] = self._stability_config()
    return super().save(path, infos)

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    if (
      self.cfg.get("symmetry_in_raw_observation_space", False)
      and self.empirical_normalization
      and self.alg.symmetry is not None
    ):
      from .symmetry import normalized_observation_symmetry

      self.alg.symmetry["data_augmentation_func"] = partial(
        normalized_observation_symmetry,
        data_augmentation_func=self.alg.symmetry["data_augmentation_func"],
        normalizers={
          "policy": self.obs_normalizer,
          "critic": self.privileged_obs_normalizer,
        },
      )

  def _prepare_amp_data(self, amp_data):
    if not self.cfg.get("amp_terrain_conditioning", False):
      return amp_data

    env = self.env.unwrapped
    terrain = env.scene["terrain"]
    generator = env.cfg.scene.terrain.terrain_generator
    terrain_names = tuple(generator.sub_terrains)
    stair_names = tuple(self.cfg["amp_stair_terrain_names"])
    missing = set(stair_names).difference(terrain_names)
    if missing:
      raise ValueError(
        "PT2_stair_v1 terrain conditioning is missing terrain types: "
        + ", ".join(sorted(missing))
      )

    stair_type_ids = torch.tensor(
      [terrain_names.index(name) for name in stair_names],
      device=terrain.terrain_types.device,
    )
    self._amp_terrain_condition = torch.isin(
      terrain.terrain_types, stair_type_ids
    ).to(device=self.device, dtype=torch.float32).unsqueeze(-1)
    stairs_probability = float(self._amp_terrain_condition.mean().item())
    if not 0.0 < stairs_probability < 1.0:
      raise ValueError(
        "Terrain-conditioned AMP requires both stair and non-stair environments"
      )

    amp_data.configure_conditioned_sampling(
      condition_dim=1,
      stairs_probability=stairs_probability,
      parkour_probability=float(
        self.cfg["amp_parkour_sampling_probability"]
      ),
      parkour_motion_names=tuple(self.cfg["amp_parkour_motion_names"]),
    )
    self._amp_base_observation_dim = amp_data.base_observation_dim
    self._amp_observation_extra_dim = 1
    return amp_data

  def _prepare_amp_observation(self, amp_obs: torch.Tensor) -> torch.Tensor:
    if not hasattr(self, "_amp_terrain_condition"):
      return amp_obs
    expected_dim = self._amp_base_observation_dim + 1
    if amp_obs.shape[-1] == expected_dim:
      return amp_obs
    if amp_obs.shape[-1] != self._amp_base_observation_dim:
      raise ValueError(
        f"Expected PT2_stair_v1 AMP observations with width "
        f"{self._amp_base_observation_dim} or {expected_dim}, got "
        f"{amp_obs.shape[-1]}"
      )
    condition = self._amp_terrain_condition.to(
      device=amp_obs.device, dtype=amp_obs.dtype
    )
    return torch.cat((amp_obs, condition), dim=-1)

  def _migrate_unconditioned_checkpoint(self, checkpoint: dict) -> bool:
    """Pad a PT2_stairs discriminator and normalizer with a zero context bit."""
    if not self.cfg.get("amp_terrain_conditioning", False):
      return False
    discriminator_state = checkpoint.get("discriminator_state_dict")
    if discriminator_state is None:
      return False

    target_state = self.alg.discriminator.state_dict()
    migrated = False
    for name, source_value in tuple(discriminator_state.items()):
      target_value = target_state.get(name)
      if target_value is None or source_value.shape == target_value.shape:
        continue
      if (
        source_value.ndim == target_value.ndim == 2
        and source_value.shape[0] == target_value.shape[0]
        and target_value.shape[1] - source_value.shape[1] == 2
      ):
        discriminator_state[name] = torch.nn.functional.pad(
          source_value, (0, 2)
        )
        migrated = True
      else:
        raise ValueError(
          f"Cannot migrate discriminator tensor {name!r} from "
          f"{tuple(source_value.shape)} to {tuple(target_value.shape)}"
        )

    amp_normalizer = checkpoint.get("amp_normalizer")
    if amp_normalizer is not None:
      target_dim = self.alg.amp_normalizer.mean.shape[0]
      if amp_normalizer.mean.shape[0] == target_dim - 1:
        amp_normalizer.mean = np.concatenate(
          (amp_normalizer.mean, np.zeros(1, dtype=amp_normalizer.mean.dtype))
        )
        amp_normalizer.var = np.concatenate(
          (amp_normalizer.var, np.ones(1, dtype=amp_normalizer.var.dtype))
        )
        migrated = True
      elif amp_normalizer.mean.shape[0] != target_dim:
        raise ValueError(
          "Cannot migrate AMP normalizer from width "
          f"{amp_normalizer.mean.shape[0]} to {target_dim}"
        )
    return migrated

  def load(self, path: str, load_optimizer: bool = True):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    migrated = self._migrate_unconditioned_checkpoint(checkpoint)
    safety = self._stability_config()
    old_safety = (checkpoint.get("infos") or {}).get("pt2_stair_v1_stability")
    changed_safety = safety["update_safety"] is not None and old_safety != safety
    if changed_safety:
      load_optimizer = False
      print("[PT2_stair_v1] Stability configuration changed: restarting optimizer moments.")
    if not migrated:
      result = super().load(path, load_optimizer=load_optimizer)
      if hasattr(self.alg.policy, "enforce_std_bounds"):
        self.alg.policy.enforce_std_bounds()
      # Loading moments must not restore the previous run's excessive LR.
      if load_optimizer and safety["update_safety"] is not None:
        lo, hi = safety["update_safety"]["learning_rate_bounds"]
        self.alg.learning_rate = min(max(self.alg.optimizer.param_groups[0]["lr"], lo), hi)
      for group in self.alg.optimizer.param_groups:
        group["lr"] = self.alg.learning_rate
      return result

    # The old optimizer has moments with the old discriminator width.  Keep the
    # actor, discriminator, AMP statistics and iteration, but start fresh
    # optimizer moments for the widened discriminator.
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as temp_file:
      temp_path = temp_file.name
    try:
      torch.save(checkpoint, temp_path)
      result = super().load(temp_path, load_optimizer=False)
      if hasattr(self.alg.policy, "enforce_std_bounds"):
        self.alg.policy.enforce_std_bounds()
      return result
    finally:
      os.unlink(temp_path)
