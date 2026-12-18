"""Script to play RL agent with RSL-RL."""

import os
import inspect
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from _mjlab_compat import patch_warp_context_for_mjlab

patch_warp_context_for_mjlab()

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as env_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  checkpoint_file: str | None = None
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  viser_port: int | None = None
  no_terminations: bool = False
  export_onnx: bool = True
  export_only: bool = False
  use_motion_reset: bool = False
  keyboard_control: bool = True
  """Export loaded trained policy to ONNX under current run directory/export."""
  """Exit after exporting ONNX instead of launching a viewer."""
  """Disable all termination conditions (useful for viewing motions with dummy agents)."""
  """Use motion-frame reset during play instead of resetting from the default pose."""
  """Enable WSADQE velocity command control for tasks with a twist command."""

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


def run_play(task_id: str, cfg: PlayConfig, *, open_local_viewer: bool = False):
  def configure_default_pose_reset(env_cfg: Any) -> None:
    """Use a deterministic play reset instead of sampled motion frames."""
    if "reset_from_motion" not in env_cfg.events:
      return

    reset_from_motion_cfg = env_cfg.events["reset_from_motion"]
    reset_asset_cfg = reset_from_motion_cfg.params.get("asset_cfg")
    motion_dir = reset_from_motion_cfg.params.get("motion_dir")
    fixed_stand_file = Path(motion_dir) / "stand.npz" if motion_dir else None

    kept_events = {
      name: event_cfg
      for name, event_cfg in env_cfg.events.items()
      if name not in {"init_motion_loader", "reset_from_motion"}
    }
    if fixed_stand_file is not None and fixed_stand_file.exists():
      from src.tasks.amp_loco import mdp as amp_mdp

      reset_event = EventTermCfg(
        func=amp_mdp.reset_to_fixed_motion_frame,
        mode="reset",
        params={
          "motion_file": str(fixed_stand_file),
          "asset_cfg": reset_asset_cfg,
          "frame_index": None,
          "zero_velocity": True,
        },
      )
      reset_event_name = "reset_to_fixed_stand_frame"
      print(
        "[INFO]: Play reset uses one fixed standing frame, not random motion frames."
      )
    else:
      reset_event = EventTermCfg(
        func=env_mdp.reset_scene_to_default,
        mode="reset",
        params={},
      )
      reset_event_name = "reset_scene_to_default"
      print("[INFO]: Play reset uses default robot pose, not motion frames.")

    if "randomize_terrain" in kept_events:
      ordered_events: dict[str, EventTermCfg] = {}
      for name, event_cfg in kept_events.items():
        ordered_events[name] = event_cfg
        if name == "randomize_terrain":
          ordered_events[reset_event_name] = reset_event
      env_cfg.events = ordered_events
    else:
      kept_events[reset_event_name] = reset_event
      env_cfg.events = kept_events

  def get_twist_command_term(env: Any) -> Any | None:
    command_manager = getattr(env.unwrapped, "command_manager", None)
    if command_manager is None or "twist" not in command_manager.active_terms:
      return None
    term = command_manager.get_term("twist")
    if not hasattr(term, "adjust_manual_command"):
      return None
    return term

  def refresh_observation_history(env: Any) -> None:
    """Rebuild cached observations after changing play-time commands by hand."""
    unwrapped = env.unwrapped
    env_ids = torch.arange(unwrapped.num_envs, device=unwrapped.device, dtype=torch.int64)
    unwrapped.observation_manager.reset(env_ids)
    unwrapped.obs_buf = unwrapped.observation_manager.compute(update_history=True)

  def zero_twist_command_for_play(env: Any, *, refresh_obs: bool = True) -> None:
    twist_cmd = get_twist_command_term(env)
    if twist_cmd is not None:
      twist_cmd.zero_manual_command()
      if refresh_obs:
        refresh_observation_history(env)
      print("[INFO]: Initial twist command set to zero for keyboard control.")

  def make_keyboard_control_callback(env: Any):
    from mjlab.viewer.native.keys import (
      KEY_A,
      KEY_D,
      KEY_E,
      KEY_Q,
      KEY_R,
      KEY_S,
      KEY_W,
      KEY_X,
    )

    key_to_delta = {
      KEY_W: (0.15, 0.0, 0.0),
      KEY_S: (-0.15, 0.0, 0.0),
      KEY_A: (0.0, 0.1, 0.0),
      KEY_D: (0.0, -0.1, 0.0),
      KEY_Q: (0.0, 0.0, 0.2),
      KEY_E: (0.0, 0.0, -0.2),
      KEY_X: (0.0, 0.0, 0.0),
    }

    def _callback(key: int) -> None:
      if key == KEY_R:
        return
      twist_cmd = get_twist_command_term(env)
      if twist_cmd is None or key not in key_to_delta:
        return
      if key == KEY_X:
        twist_cmd.zero_manual_command()
      else:
        twist_cmd.adjust_manual_command(key_to_delta[key])
      current = twist_cmd.command[0].detach().cpu().tolist()
      print(
        "[INFO]: twist command "
        f"vx={current[0]:+.2f}, vy={current[1]:+.2f}, wz={current[2]:+.2f}"
      )

    return _callback

  class KeyboardControlNativeViewer(NativeMujocoViewer):
    """Native viewer variant that reserves WSADQE for twist command control."""

    _TWIST_KEYS: set[int] | None = None

    @classmethod
    def _twist_keys(cls) -> set[int]:
      if cls._TWIST_KEYS is None:
        from mjlab.viewer.native.keys import (
          KEY_A,
          KEY_D,
          KEY_E,
          KEY_Q,
          KEY_S,
          KEY_W,
          KEY_X,
        )

        cls._TWIST_KEYS = {KEY_W, KEY_S, KEY_A, KEY_D, KEY_Q, KEY_E, KEY_X}
      return cls._TWIST_KEYS

    def _safe_key_callback(self, key: int) -> None:
      from mjlab.viewer.native.keys import KEY_R

      # R is reserved for interactive MP4 recording in play mode.
      if key == KEY_R:
        self.request_action("CUSTOM", "TOGGLE_RECORDING")
        return
      if key in self._twist_keys():
        self.request_action("TWIST_COMMAND_KEY", key)
        return
      super()._safe_key_callback(key)

    def _handle_custom_action(self, action: Any, payload: object | None) -> bool:
      if getattr(action, "name", None) == "CUSTOM" and payload == "TOGGLE_RECORDING":
        toggle_video_recording()
        return True
      if isinstance(payload, int) and payload in self._twist_keys():
        if self.user_key_callback:
          self.user_key_callback(payload)
        return True
      return super()._handle_custom_action(action, payload)

    def reset_environment(self) -> None:
      super().reset_environment()
      zero_twist_command_for_play(self.env)

  def onnx_export_kwargs_single_file() -> dict:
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

  def inline_external_onnx_data(onnx_path: Path) -> None:
    """Merge external tensor data back into a single ONNX file if needed."""
    data_path = Path(str(onnx_path) + ".data")
    if not data_path.exists():
      return

    try:
      import onnx

      model = onnx.load(str(onnx_path), load_external_data=True)
      onnx.save_model(model, str(onnx_path), save_as_external_data=False)
      if data_path.exists():
        data_path.unlink()
      print(f"[INFO]: Inlined external ONNX data into single file: {onnx_path}")
    except Exception as exc:
      print(f"[WARN]: Failed to inline ONNX external data for {onnx_path}: {exc}")

  class _OnnxPolicyWrapper(torch.nn.Module):
    """Expose act_inference as forward and optionally include obs normalizer."""

    def __init__(self, actor_critic: torch.nn.Module, obs_normalizer: Any = None):
      super().__init__()
      self.actor_critic = actor_critic
      self.obs_normalizer = obs_normalizer

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
      if self.obs_normalizer is not None:
        obs = self.obs_normalizer(obs)
      return self.actor_critic.act_inference(obs)

  def export_runner_policy_to_onnx(runner: Any, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prefer runner-provided exporters to keep behavior consistent with training.
    if hasattr(runner, "export_policy_to_onnx"):
      runner.export_policy_to_onnx(str(output_path.parent), output_path.name)
      inline_external_onnx_data(output_path)
      return
    if hasattr(runner, "_export_policy_to_onnx"):
      runner._export_policy_to_onnx(str(output_path.parent), output_path.name)
      inline_external_onnx_data(output_path)
      return

    # Fallback exporter for runners without explicit ONNX export helper.
    policy = runner.alg.policy
    obs_normalizer = None
    if getattr(runner, "empirical_normalization", False) and hasattr(
      runner, "obs_normalizer"
    ):
      obs_normalizer = runner.obs_normalizer
      obs_normalizer.to("cpu")
      obs_normalizer.eval()

    wrapper = _OnnxPolicyWrapper(policy, obs_normalizer)
    wrapper.to("cpu")
    wrapper.eval()
    num_obs = policy.actor[0].in_features
    dummy_input = torch.zeros(1, num_obs)
    torch.onnx.export(
      wrapper,
      dummy_input,
      str(output_path),
      export_params=True,
      opset_version=18,
      input_names=["obs"],
      output_names=["actions"],
      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
      **onnx_export_kwargs_single_file(),
    )
    inline_external_onnx_data(output_path)

    runner_device = getattr(runner, "device", None)
    if runner_device is not None:
      policy.to(runner_device)
      if obs_normalizer is not None:
        obs_normalizer.to(runner_device)

  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")
  if not cfg.use_motion_reset:
    configure_default_pose_reset(env_cfg)

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None and Path(cfg.motion_file).exists():
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.wandb_run_path is None:
        raise ValueError(
          "`wandb_run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path)
      )
      # Extract run_id and checkpoint name from path for display.
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  # Keep an RGB render stream available so recording can be toggled at runtime.
  render_mode = "rgb_array"
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  video_recorder: VideoRecorder | None = None
  automatic_video = TRAINED_MODE and cfg.video
  if automatic_video or cfg.keyboard_control:
    video_folder = (log_dir / "videos" / "play") if log_dir is not None else Path("logs") / "play"
    if automatic_video:
      print("[INFO] Recording videos during play")
    env = VideoRecorder(
      env,
      video_folder=video_folder,
      step_trigger=(lambda step: step == 0) if automatic_video else None,
      video_length=cfg.video_length if automatic_video else None,
      disable_logger=True,
    )
    video_recorder = env

  def toggle_video_recording() -> None:
    if video_recorder is None:
      print("[WARN] Recording is unavailable for this play session.")
      return
    if video_recorder.is_recording:
      video_recorder._finish_recording()
      print("[INFO] MP4 recording stopped.")
      return
    video_recorder.trigger_type = "step"
    video_recorder._start_recording()
    # A manual toggle can happen at the same simulation step as a previous clip;
    # avoid replacing an existing file in that case.
    if video_recorder.current_video_path is not None and video_recorder.current_video_path.exists():
      video_recorder.current_video_path = (
        video_recorder.video_folder / f"rl-video-manual-{video_recorder.video_count}.mp4"
      )
    print(f"[INFO] MP4 recording started: {video_recorder.current_video_path}")

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if cfg.keyboard_control:
    zero_twist_command_for_play(env)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(resume_path), load_optimizer=False)
    policy = runner.get_inference_policy(device=device)

    if cfg.export_onnx:
      safe_task_name = task_id.replace("/", "_").replace(":", "_")
      checkpoint_stem = resume_path.stem if resume_path is not None else "policy"
      export_root = log_dir if log_dir is not None else Path("logs")
      onnx_path = (export_root / "export" / f"{safe_task_name}_{checkpoint_stem}.onnx").resolve()
      export_runner_policy_to_onnx(runner, onnx_path)
      print(f"[INFO]: Exported ONNX policy to: {onnx_path}")
      if cfg.export_only:
        env.close()
        return
  if DUMMY_MODE and cfg.export_onnx:
    print("[WARN]: ONNX export is only available for trained agents.")

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    if cfg.keyboard_control:
      print("[INFO]: Keyboard controls enabled: W/S vx, A/D vy, Q/E yaw, X zero, R start/stop MP4 recording.")
      KeyboardControlNativeViewer(
        env,
        policy,
        key_callback=make_keyboard_control_callback(env),
      ).run()
    else:
      NativeMujocoViewer(env, policy).run()
  elif resolved_viewer == "viser":
    if cfg.viser_port is not None:
      os.environ["VISER_PORT"] = str(cfg.viser_port)
    if cfg.keyboard_control and get_twist_command_term(env) is not None:
      print("[INFO]: Viser command hotkeys enabled: W/S vx, A/D vy, Q/E yaw.")
    if video_recorder is not None:
      print("[WARN]: Interactive R recording is only available with --viewer native.")
    if open_local_viewer:
      import webbrowser

      import viser

      server = viser.ViserServer(host="127.0.0.1", port=cfg.viser_port or 8088, label=task_id)
      try:
        viewer = ViserPlayViewer(env, policy, viser_server=server)
        url = f"http://127.0.0.1:{server.get_port()}/"
        print(f"[INFO] Local Viser: {url}", flush=True)
        webbrowser.open_new_tab(url)
        viewer.run()
      finally:
        server.stop()
    else:
      ViserPlayViewer(env, policy).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list(src.tasks.TASK_IDS)
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
