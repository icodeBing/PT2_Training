"""Persist a diagnostic record of transitions discarded for bad data.

The finite-safe AMP runner drops rollout rows whose physics state,
observations or rewards are non-finite or exceed the configured magnitude
limits.  Without a record, an *unexpected* stop (the fail-fast ``RuntimeError``
in ``AMPPPO.update``, a ``KeyboardInterrupt``, an OOM kill) leaves no trace of
which environment, which field, or which value was responsible.

``BadDataRecorder`` writes two artefacts next to the run:

* ``<log_dir>/diagnostics/bad_data.jsonl`` - one JSON object per rollout step
  that contained bad rows, flushed immediately so even ``SIGKILL`` keeps the
  rows already observed;
* ``<log_dir>/diagnostics/bad_data_summary.json`` - written once when the
  process fails or exits, with the iteration, the rollout validity breakdown
  and any non-finite module parameters.

The recorder deliberately has no torch dependency: the runner converts masks
and tensors into plain Python values before calling :meth:`record_step`.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Iterable, Mapping


def _json_safe(value: Any) -> Any:
  """Convert tensors/arrays and non-finite floats into JSON-safe values."""
  if isinstance(value, Mapping):
    return {str(k): _json_safe(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json_safe(v) for v in value]
  if isinstance(value, bool) or value is None or isinstance(value, str):
    return value
  if isinstance(value, int):
    return value
  if isinstance(value, float):
    if math.isnan(value):
      return "nan"
    if math.isinf(value):
      return "inf" if value > 0 else "-inf"
    return value
  # torch.Tensor / numpy scalar / ndarray and anything else with tolist().
  tolist = getattr(value, "tolist", None)
  if callable(tolist):
    return _json_safe(tolist())
  return str(value)


class BadDataRecorder:
  """Append-only record of the rollout rows discarded for bad data."""

  def __init__(
    self,
    log_dir: str,
    *,
    max_records: int = 20000,
    max_env_ids: int = 32,
  ) -> None:
    self.log_dir = os.path.join(log_dir, "diagnostics")
    os.makedirs(self.log_dir, exist_ok=True)
    self.jsonl_path = os.path.join(self.log_dir, "bad_data.jsonl")
    self.summary_path = os.path.join(self.log_dir, "bad_data_summary.json")
    self.max_records = int(max_records)
    self.max_env_ids = int(max_env_ids)
    # Counters are kept even after the per-step records are truncated.
    self.records = 0
    self.steps_with_bad_rows = 0
    self.bad_rows = 0
    self.truncated = False
    self._summary_written = False

  def record_step(
    self,
    *,
    iteration: int,
    step: int,
    env_ids: Iterable[int],
    sources: Mapping[str, Iterable[int]] | None = None,
    physics: Mapping[str, Any] | None = None,
    tensors: Mapping[str, Any] | None = None,
  ) -> None:
    """Record one rollout step that contained bad rows."""
    env_ids = list(env_ids)
    self.steps_with_bad_rows += 1
    self.bad_rows += len(env_ids)
    if self.records >= self.max_records:
      if not self.truncated:
        self.truncated = True
        self._append(
          {
            "event": "truncated",
            "time": self._now(),
            "reason": f"max_records={self.max_records} reached",
          }
        )
      return

    self._append(
      {
        "event": "bad_step",
        "time": self._now(),
        "iteration": int(iteration),
        "step": int(step),
        "num_bad_rows": len(env_ids),
        "env_ids": env_ids[: self.max_env_ids],
        "sources": {
          str(name): list(ids)[: self.max_env_ids]
          for name, ids in (sources or {}).items()
        },
        "tensors": dict(tensors or {}),
        "physics": physics or {},
      }
    )
    self.records += 1

  def write_summary(
    self,
    *,
    reason: str,
    extra: Mapping[str, Any] | None = None,
    force: bool = False,
  ) -> None:
    """Write the final summary once (later calls are ignored unless forced)."""
    if self._summary_written and not force:
      return
    self._summary_written = True
    payload = {
      "reason": str(reason),
      "time": self._now(),
      "records": self.records,
      "steps_with_bad_rows": self.steps_with_bad_rows,
      "bad_rows": self.bad_rows,
      "truncated": self.truncated,
      "jsonl": self.jsonl_path,
      "extra": _json_safe(dict(extra or {})),
    }
    tmp_path = self.summary_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
      json.dump(payload, handle, indent=2, sort_keys=True)
      handle.write("\n")
    os.replace(tmp_path, self.summary_path)

  # -- internals ---------------------------------------------------------

  def _append(self, payload: Mapping[str, Any]) -> None:
    with open(self.jsonl_path, "a", encoding="utf-8") as handle:
      handle.write(json.dumps(_json_safe(dict(payload)), sort_keys=True) + "\n")
      handle.flush()

  @staticmethod
  def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


__all__ = ["BadDataRecorder"]
