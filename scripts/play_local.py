#!/usr/bin/env python3
"""Download a trusted SETTLE checkpoint over SSH and run Viser locally."""

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "logs" / "local_play"


def checkpoint_stage(path: Path) -> str:
  import torch

  # Like SettleRunner.load, support the AMP normalizer in teacher/finetune files.
  data = torch.load(path, map_location="cpu", weights_only=False)
  stage = (data.get("infos") or {}).get("settle_stage")
  if stage not in ("teacher", "adapt", "finetune"):
    raise ValueError(f"{path} 缺少有效的 SETTLE 训练阶段信息")
  return stage


def fetch(source: str) -> tuple[Path, str]:
  local = Path(source).expanduser()
  if local.is_file():
    return local.resolve(), checkpoint_stage(local)

  host, sep, remote = source.partition(":")
  if not sep:
    host, remote = os.getenv("PT2_SSH_HOST", "zjutrobot706"), source
  if not host or host.startswith("-") or not remote.startswith("/"):
    raise ValueError("请传入本地文件、服务器绝对路径或 SSH别名:/绝对路径")
  path = Path(remote)
  candidates = [path]
  if path.name == "checkpoint_final.pt" and path.parent.name not in (
    "adapt", "teacher", "finetune"
  ):
    candidates.append(path.parent / "adapt" / path.name)

  CACHE.mkdir(parents=True, exist_ok=True)
  key = hashlib.sha256(f"{host}:{remote}".encode()).hexdigest()[:12]
  target = CACHE / f"{path.stem}_{key}.pt"
  # Keep stdout binary-only. Never replace a good checkpoint with a partial file.
  command = f"""for f in {shlex.join(list(map(str, candidates)))}; do
    if test -f "$f"; then
      echo "下载 $f" >&2
      exec cat -- "$f"
    fi
  done
  echo "未找到远端 checkpoint" >&2
  exit 1"""
  with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
    partial = Path(tmp) / "download.pt"
    with partial.open("wb") as out:
      subprocess.run(
        ["ssh", "-T", "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=12",
         host, command], stdout=out, check=True,
      )
    stage = checkpoint_stage(partial)
    partial.replace(target)
  return target, stage


def main():
  parser = argparse.ArgumentParser(description="本地交互回放可信的 PT2 SETTLE 模型")
  parser.add_argument("checkpoint", help="远端绝对路径、SSH别名:/路径或本地 .pt 文件")
  args = parser.parse_args()
  if not args.checkpoint.endswith(".pt"):
    parser.error("需要一个 .pt 文件路径")
  sys.path.insert(0, str(ROOT))
  path, stage = fetch(args.checkpoint)
  print(f"PT2_settle_{stage} | 本地文件 {path}", flush=True)
  from play import PlayConfig, run_play
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  run_play(f"PT2_settle_{stage}", PlayConfig(
    checkpoint_file=str(path), num_envs=1, viewer="viser", viser_port=8088,
    export_onnx=False, keyboard_control=False,
  ), open_local_viewer=True)


if __name__ == "__main__":
  python = ROOT / ".venv-cu128" / "bin" / "python"
  if python.exists() and Path(sys.prefix) != python.parent.parent:
    os.execv(python, [str(python), __file__, *sys.argv[1:]])
  try:
    main()
  except KeyboardInterrupt:
    pass
  except (ValueError, OSError, subprocess.CalledProcessError) as exc:
    sys.exit(f"回放失败，{exc}")
