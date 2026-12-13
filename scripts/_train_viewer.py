"""Live viewer wrapper for training-time visualization."""

from __future__ import annotations

import os
import time
from typing import Any, Literal

import torch


ViewerBackend = Literal["none", "auto", "native", "viser"]


class _UnusedPolicy:
  def __call__(self, obs: Any) -> torch.Tensor:
    del obs
    raise RuntimeError("The training live viewer does not step the policy.")


class TrainingLiveViewerWrapper:
  """Synchronize a viewer with an environment while RSL-RL owns stepping."""

  def __init__(
    self,
    env: Any,
    viewer: ViewerBackend = "none",
    sync_interval: int = 1,
    rank: int = 0,
  ):
    self._wrapped_env = env
    self._requested_backend = viewer
    self._backend = self._resolve_backend(viewer)
    self._enabled = viewer != "none" and rank == 0
    self._sync_interval = max(1, int(sync_interval))
    self._viewer: Any | None = None
    self._last_sync_time: float | None = None
    self._last_sync_step = 0
    self._disabled_reason: str | None = None

  def __getattr__(self, name: str) -> Any:
    return getattr(self._wrapped_env, name)

  @property
  def unwrapped(self) -> Any:
    return self._wrapped_env.unwrapped

  def reset(self, **kwargs: Any) -> Any:
    result = self._wrapped_env.reset(**kwargs)
    self._ensure_viewer()
    self._sync_viewer(force=True)
    return result

  def step(self, action: torch.Tensor) -> Any:
    self._sync_viewer_to_env()
    result = self._wrapped_env.step(action)
    self._sync_viewer()
    return result

  def close(self) -> None:
    if self._viewer is not None:
      self._viewer.close()
      self._viewer = None
    self._wrapped_env.close()

  @staticmethod
  def _resolve_backend(
    viewer: ViewerBackend,
  ) -> Literal["none", "native", "viser"]:
    if viewer == "auto":
      has_display = bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
      )
      return "native" if has_display else "viser"
    return viewer

  def _ensure_viewer(self) -> None:
    if not self._enabled or self._viewer is not None:
      return

    from mjlab.viewer import (
      NativeMujocoViewer,
      VerbosityLevel,
      ViserPlayViewer,
    )

    if self._backend == "native":
      self._viewer = NativeMujocoViewer(
        self,
        _UnusedPolicy(),
        verbosity=VerbosityLevel.INFO,
      )
    elif self._backend == "viser":
      self._viewer = ViserPlayViewer(
        self,
        _UnusedPolicy(),
        verbosity=VerbosityLevel.INFO,
      )
    else:
      return

    try:
      self._viewer.setup()
    except Exception as exc:
      self._viewer = None
      self._enabled = False
      self._disabled_reason = str(exc)
      raise RuntimeError(
        f"Failed to start training live viewer '{self._backend}': {exc}"
      ) from exc

    print(
      f"[INFO] Training live viewer started: backend={self._backend}, "
      f"sync_interval={self._sync_interval}"
    )

  def _sync_viewer_to_env(self) -> None:
    if self._viewer is None or not self._enabled:
      return
    if not self._viewer.is_running():
      self._disable_closed_viewer()
      return
    self._viewer.sync_viewer_to_env()

  def _sync_viewer(self, force: bool = False) -> None:
    if self._viewer is None or not self._enabled:
      return
    if not self._viewer.is_running():
      self._disable_closed_viewer()
      return

    step = int(
      getattr(self.unwrapped, "common_step_counter", self._last_sync_step)
    )
    if not force and step % self._sync_interval != 0:
      return

    self._update_viewer_stats(step)
    self._viewer.sync_env_to_viewer()

  def _update_viewer_stats(self, step: int) -> None:
    assert self._viewer is not None
    now = time.perf_counter()
    if self._last_sync_time is not None:
      dt = max(now - self._last_sync_time, 1e-9)
      step_delta = max(step - self._last_sync_step, 0)
      self._viewer._fps = 1.0 / dt
      self._viewer._sps = step_delta / dt
    self._viewer._step_count = step
    self._last_sync_time = now
    self._last_sync_step = step

  def _disable_closed_viewer(self) -> None:
    self._enabled = False
    self._disabled_reason = "viewer closed"
    if self._viewer is not None:
      self._viewer.close()
      self._viewer = None
    print("[INFO] Training live viewer closed; continuing training headless.")
