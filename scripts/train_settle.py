"""Train PT2 SETTLE threshold following in three consecutive stages (teacher -> adapt -> finetune)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))


def _set_gpu_from_cli() -> None:
  """Set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES before importing Warp/mjlab."""
  os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
  for idx, arg in enumerate(sys.argv[1:]):
    if arg == "--gpu-id" and idx + 1 < len(sys.argv[1:]):
      os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[idx + 2]
      return
    if arg.startswith("--gpu-id="):
      os.environ["CUDA_VISIBLE_DEVICES"] = arg.split("=", 1)[1]
      return


_set_gpu_from_cli()

from _mjlab_compat import patch_warp_context_for_mjlab

patch_warp_context_for_mjlab()

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from src.tasks.settle.command import SettleCommandCfg
from src.tasks.settle.env_cfg import pt2_settle_env_cfg
from src.tasks.settle.rl import (
  STAGES,
  SettleRunner,
  Stage,
  pt2_settle_ppo_cfg,
)


def checkpoint_stage(path: Path) -> Stage:
  checkpoint = torch.load(path, weights_only=False, map_location="cpu")
  stage = (checkpoint.get("infos") or {}).get("settle_stage")
  if stage not in STAGES:
    raise ValueError(f"{path} is missing the PT2 settle stage metadata")
  return stage


def launch_tensorboard(log_root: Path, port: int, host: str) -> subprocess.Popen | None:
  venv_tb = Path(sys.executable).with_name("tensorboard")
  tb_bin = str(venv_tb) if venv_tb.is_file() else shutil.which("tensorboard")
  cmd = (
    [tb_bin, "--logdir", str(log_root), "--port", str(port), "--host", host]
    if tb_bin
    else [sys.executable, "-m", "tensorboard.main", "--logdir", str(log_root), "--port", str(port), "--host", host]
  )
  log_root.mkdir(parents=True, exist_ok=True)
  tb_log_file = log_root / "tensorboard.log"
  try:
    tb_log = tb_log_file.open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=tb_log, stderr=subprocess.STDOUT, start_new_session=True)
  except OSError as exc:
    print(f"[WARN] Failed to start TensorBoard: {exc}", flush=True)
    return None
  print(f"[INFO] TensorBoard URL: http://127.0.0.1:{port} (logdir={log_root})", flush=True)
  return proc


def train_stage(
  stage: Stage,
  args: argparse.Namespace,
  run_dir: Path,
  previous: Path | None,
) -> Path:
  stage_dir = run_dir / stage
  stage_dir.mkdir(parents=True, exist_ok=True)
  final = stage_dir / "checkpoint_final.pt"
  if final.exists():
    if checkpoint_stage(final) != stage:
      raise ValueError(f"Wrong stage in {final}")
    print(f"{stage} already completed: {final}", flush=True)
    return final

  cfg = pt2_settle_env_cfg()
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed + STAGES.index(stage)
  rl_cfg = pt2_settle_ppo_cfg(stage)
  rl_cfg.seed = cfg.seed
  rl_cfg.max_iterations = getattr(args, f"{stage}_iters")
  rl_cfg.save_interval = args.save_interval
  rl_cfg.adapt_encoder_type = args.adapt_encoder
  rl_cfg.use_phys_head = not args.no_phys_head
  rl_cfg.adapt_lr = args.adapt_lr
  rl_cfg.adapt_min_lr = args.adapt_min_lr
  rl_cfg.adapt_action_distill_coef = args.adapt_action_distill_coef
  rl_cfg.adapt_phys_aux_coef = 0.0 if args.no_phys_head else args.adapt_phys_aux_coef
  rl_cfg.adapt_mirror_coef = args.adapt_mirror_coef
  rl_cfg.teacher_reg_lambda = args.teacher_reg_lambda
  rl_cfg.finetune_encoder_mode = args.finetune_encoder_mode
  rl_cfg.finetune_latent_coef = args.finetune_latent_coef
  rl_cfg.finetune_phys_aux_coef = (
    0.0 if args.no_phys_head else args.finetune_phys_aux_coef
  )
  rl_cfg.finetune_phys_lr = args.finetune_phys_lr
  rl_cfg.finetune_ema_tau = args.finetune_ema_tau
  if args.learning_rate is not None:
    rl_cfg.algorithm.learning_rate = args.learning_rate
  if args.desired_kl is not None:
    rl_cfg.algorithm.desired_kl = args.desired_kl
  warm_start = args.warm_start if stage == args.stage or stage == "teacher" else None
  if stage == "teacher":
    command = cast(SettleCommandCfg, cfg.commands["twist"])
    # Keep full admittance velocity range from iter 0 while ramping physical
    # tipping wrench 20% -> 100% over the first 3,000 iters so PT2 masters clean
    # omnidirectional high-clearance stepping before full external loads.
    command.curriculum_steps = 0
    command.physical_force_curriculum_steps = (
      0
      if args.warm_start is not None
      else min(3_000, max(1, rl_cfg.max_iterations // 4)) * rl_cfg.num_steps_per_env
    )

  snapshots = sorted(
    stage_dir.glob("model_[0-9]*.pt"),
    key=lambda path: int(path.stem.removeprefix("model_")),
  )
  if snapshots and checkpoint_stage(snapshots[-1]) != stage:
    raise ValueError(f"Wrong stage in {snapshots[-1]}")
  if not snapshots and stage == "finetune" and warm_start is not None:
    if checkpoint_stage(warm_start) != "finetune":
      raise ValueError("Finetune warm-start requires a finetune checkpoint")
  elif not snapshots and stage != "teacher":
    required = STAGES[STAGES.index(stage) - 1]
    if previous is None or checkpoint_stage(previous) != required:
      raise ValueError(f"{stage} needs a {required} checkpoint")

  print(f"Starting PT2 SETTLE {stage} in {stage_dir}", flush=True)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=cfg, device=args.device), clip_actions=rl_cfg.clip_actions
  )
  try:
    dump_yaml(stage_dir / "env.yaml", asdict(cfg))
    dump_yaml(stage_dir / "agent.yaml", asdict(rl_cfg))
    runner = SettleRunner(
      env, asdict(rl_cfg), log_dir=str(stage_dir), device=args.device
    )
    if snapshots:
      runner.load(str(snapshots[-1]))
      runner.current_learning_iteration += 1
    elif warm_start is not None:
      runner.load(str(warm_start), load_optimizer=False, stage_transfer=True)
      runner.current_learning_iteration = 0
      env.unwrapped.common_step_counter = 0
      if stage == "teacher" and args.warm_start_std is not None and args.warm_start_std > 0.0:
        with torch.no_grad():
          pol = runner.alg.settle_policy
          if pol.noise_std_type == "scalar":
            pol.std.clamp_min_(float(args.warm_start_std))
          else:
            lo = torch.log(torch.tensor(float(args.warm_start_std), device=pol.log_std.device))
            pol.log_std.clamp_min_(lo)
      print(
        f"[INFO] Warm-started {stage} from {warm_start} (fresh optimizer and iteration counter)",
        flush=True,
      )
    elif previous is not None:
      runner.load(str(previous), load_optimizer=False, stage_transfer=True)
      env.unwrapped.common_step_counter = 0
    remaining = rl_cfg.max_iterations - runner.current_learning_iteration
    if remaining > 0:
      runner.learn(remaining, init_at_random_ep_len=True)
    else:
      runner.current_learning_iteration -= 1
    pending = final.with_suffix(".tmp")
    runner.save(str(pending))
    pending.replace(final)
    print(f"{stage} checkpoint: {final}", flush=True)
    return final
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=("all", "student", *STAGES), default="all")
  parser.add_argument(
    "--run-dir", type=Path, help="Reuse a run directory to continue training."
  )
  parser.add_argument(
    "--checkpoint",
    type=Path,
    help="Previous stage checkpoint for student (adapt->finetune), adapt, or finetune.",
  )
  parser.add_argument(
    "--warm-start",
    type=Path,
    default=None,
    help="Initialize teacher or finetune from a same-stage checkpoint (fresh optimizer).",
  )
  parser.add_argument(
    "--warm-start-std",
    type=float,
    default=0.35,
    help="Teacher-only minimum exploration action std applied after --warm-start (default: 0.35).",
  )
  parser.add_argument(
    "--adapt-encoder",
    choices=("tcn", "mlp"),
    default="tcn",
    help="Student proprioception encoder architecture (default: tcn).",
  )
  parser.add_argument(
    "--no-phys-head",
    action="store_true",
    help="Disable explicit physics auxiliary head (for B2 implicit-only baseline).",
  )
  parser.add_argument(
    "--adapt-lr",
    type=float,
    default=3e-4,
    help="Initial adapt encoder learning rate (cosine annealed to --adapt-min-lr).",
  )
  parser.add_argument(
    "--adapt-min-lr",
    type=float,
    default=3e-5,
    help="Minimum adapt encoder learning rate at end of cosine schedule.",
  )
  parser.add_argument(
    "--adapt-action-distill-coef",
    type=float,
    default=2.0,
    help="Weight of action-space distillation MSE(a_student, a_teacher) in adapt.",
  )
  parser.add_argument(
    "--adapt-phys-aux-coef",
    type=float,
    default=1.0,
    help="Weight of explicit physics auxiliary loss ([Fx,Fy,Fz,vx,vy,over_safe,mask]) in adapt.",
  )
  parser.add_argument(
    "--adapt-mirror-coef",
    type=float,
    default=1.0,
    help="Weight of left-right action mirror consistency loss in adapt.",
  )
  parser.add_argument(
    "--teacher-reg-lambda",
    type=float,
    default=0.12,
    help="Target GentleHumanoid-style ROA regularization weight (0 -> lambda) in teacher stage.",
  )
  parser.add_argument(
    "--finetune-encoder-mode",
    choices=("detach", "freeze", "joint"),
    default="detach",
    help="Finetune gradient isolation mode: detach (FACET EMA + teacher/phys anchor), freeze, or joint.",
  )
  parser.add_argument(
    "--finetune-latent-coef",
    type=float,
    default=1.0,
    help="Teacher latent anchor MSE(z_s, z_t) weight during detach-mode finetune.",
  )
  parser.add_argument(
    "--finetune-phys-aux-coef",
    type=float,
    default=0.5,
    help="Auxiliary physics loss weight during finetune (used in detach/joint modes).",
  )
  parser.add_argument(
    "--finetune-phys-lr",
    type=float,
    default=3e-5,
    help="Separate post-PPO encoder distillation lr during detach-mode finetune.",
  )
  parser.add_argument(
    "--finetune-ema-tau",
    type=float,
    default=0.04,
    help="FACET-style EMA rate syncing adapt_encoder -> adapt_ema during detach-mode finetune.",
  )
  parser.add_argument("--learning-rate", type=float, help="Initial PPO learning rate.")
  parser.add_argument("--desired-kl", type=float, help="KL target for adaptive PPO.")
  parser.add_argument("--gpu-id", type=str, default=None, help="Physical CUDA GPU id (e.g. 0).")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--save-interval", type=int, default=500)
  parser.add_argument("--teacher-iters", type=int, default=30_000)
  parser.add_argument("--adapt-iters", type=int, default=10_000)
  parser.add_argument("--finetune-iters", type=int, default=20_000)
  parser.add_argument("--tensorboard", action="store_true", help="Launch TensorBoard.")
  parser.add_argument("--tensorboard-port", type=int, default=6006)
  parser.add_argument("--tensorboard-host", default="0.0.0.0")
  args = parser.parse_args()
  for name in (
    "num_envs",
    "save_interval",
    "teacher_iters",
    "adapt_iters",
    "finetune_iters",
  ):
    if getattr(args, name) <= 0:
      parser.error(f"--{name.replace('_', '-')} must be positive")
  if args.warm_start and (args.checkpoint or args.stage in ("adapt", "student")):
    parser.error("--warm-start cannot be combined with --checkpoint, --stage adapt, or --stage student")
  for value in (args.learning_rate, args.desired_kl):
    if value is not None and not 0 < value < float("inf"):
      parser.error("--learning-rate and --desired-kl must be finite and positive")
  if args.checkpoint and args.stage in ("all", "teacher"):
    parser.error("--checkpoint is only used with student, adapt, or finetune")
  if args.device.startswith("cuda") and not torch.cuda.is_available():
    parser.error("CUDA is unavailable in this environment")
  os.environ.setdefault("MUJOCO_GL", "egl")
  configure_torch_backends()
  run_dir = args.run_dir or Path("logs/rsl_rl/pt2_settle") / datetime.now().strftime(
    "%Y-%m-%d_%H-%M-%S"
  )
  run_dir = run_dir.resolve()
  if args.tensorboard:
    launch_tensorboard(run_dir, args.tensorboard_port, args.tensorboard_host)
  if args.stage == "all":
    stages: tuple[Stage, ...] = STAGES
  elif args.stage == "student":
    stages = ("adapt", "finetune")
  else:
    stages = (cast(Stage, args.stage),)
  previous = args.checkpoint
  if previous is None and stages[0] != "teacher":
    previous = run_dir / STAGES[STAGES.index(stages[0]) - 1] / "checkpoint_final.pt"
  for stage in stages:
    previous = train_stage(stage, args, run_dir, previous)


if __name__ == "__main__":
  main()
