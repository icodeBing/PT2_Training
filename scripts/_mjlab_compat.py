"""Compatibility helpers for running this repo with installed mjlab versions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


class _WarpRuntimeCompat:
  @property
  def driver_version(self):
    import warp as wp

    return wp.get_cuda_driver_version()


def _update_assets_compat(
  assets: dict,
  path: str | Path,
  meshdir: str | None = None,
  glob: str = "*",
  recursive: bool = False,
) -> None:
  """Reimplement mjlab 1.2.0's ``mjlab.utils.os.update_assets``."""
  for file in Path(path).glob(glob):
    if file.is_file():
      key = f"{meshdir}/{file.name}" if meshdir else file.name
      assets[key] = file.read_bytes()
    elif file.is_dir() and recursive:
      _update_assets_compat(assets, file, meshdir, glob, recursive)


def _patch_os_update_assets() -> None:
  import mjlab.utils.os as os_module

  if not hasattr(os_module, "update_assets"):
    os_module.update_assets = _update_assets_compat


def patch_warp_context_for_mjlab() -> None:
  """Apply compatibility shims required by the installed mjlab version."""
  _patch_os_update_assets()

  import os

  warp_cache = Path(__file__).resolve().parents[1] / ".warp_cache_edges"
  os.environ.setdefault("WARP_CACHE_PATH", str(warp_cache))
  import warp as wp

  wp.config.kernel_cache_dir = str(warp_cache)

  if hasattr(wp, "context"):
    return

  wp.context = SimpleNamespace(runtime=_WarpRuntimeCompat())  # type: ignore[attr-defined]
