"""Unit tests for PT2 SETTLE force threshold, 3-stage adaptation, and gait shaping."""

import types
import unittest

import torch

from src.assets.robots.pt2.pt2_constants import PT2_JOINT_NAMES
from src.tasks.settle.command import excess_force
from src.tasks.settle.env_cfg import pt2_settle_env_cfg
from src.tasks.settle.gait import (
  FEET,
  clock_free_gait_terms,
  foot_distance_penalty,
  gait_terms,
)
from src.tasks.settle.mdp import arm_nullspace_regularization, unloaded_arm_posture
from src.tasks.settle.rl import (
  PT2_SETTLE_MOTION_DIR,
  SettleActorCritic,
  SettleExport,
  SettlePPO,
  pt2_settle_ppo_cfg,
)
from src.tasks.settle.symmetry import _mirror_privileged_command


class TestPt2Settle(unittest.TestCase):
  def test_threshold_uses_horizontal_vector_sum(self):
    load = torch.tensor(
      [
        [[6.0, 0.0], [0.0, 0.0]],
        [[10.0, 0.0], [0.0, 0.0]],
        [[8.0, 0.0], [8.0, 0.0]],
        [[8.0, 0.0], [-8.0, 0.0]],
        [[0.0, -18.0], [0.0, 0.0]],
      ]
    )
    follow = excess_force(load.sum(dim=1), torch.full((len(load), 1), 10.0))
    torch.testing.assert_close(
      follow,
      torch.tensor([[0.0, 0.0], [0.0, 0.0], [6.0, 0.0], [0.0, 0.0], [0.0, -8.0]]),
    )

  def test_adapt_updates_only_proprio_encoder_and_exports_student(self):
    torch.manual_seed(77)
    n, obs_dim, critic_dim, act_dim = 8, 12, 20, 6
    obs = torch.randn(n, obs_dim)
    critic_obs = torch.randn(n, critic_dim)
    policy = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="teacher",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      init_noise_std=0.6,
    )
    critic_obs_alt = torch.randn(n, critic_dim)
    self.assertFalse(
      torch.allclose(
        policy.act_inference(obs, critic_obs),
        policy.act_inference(obs, critic_obs_alt),
      )
    )

    policy.stage = "adapt"
    baseline = {k: v.clone() for k, v in policy.state_dict().items()}
    alg = SettlePPO(policy, num_learning_epochs=2, num_mini_batches=2, device="cpu")
    alg.init_storage("rl", n, 2, [obs_dim], [critic_dim], [act_dim])
    for _ in range(2):
      with torch.inference_mode():
        alg.act(obs, critic_obs)
        alg.process_env_step(torch.zeros(n), torch.zeros(n), {})
    stats = alg.update()
    self.assertGreater(stats["latent_mse"], 0.0)
    changed = {
      k for k, v in policy.state_dict().items() if not torch.equal(baseline[k], v)
    }
    self.assertTrue(changed)
    self.assertTrue(all(k.startswith("adapt_encoder.") for k in changed))

    exporter = SettleExport(policy, torch.nn.Identity(), torch.nn.Identity())
    torch.testing.assert_close(policy.act_inference(obs), exporter(obs))

  def test_teacher_clamps_action_std(self):
    torch.manual_seed(7)
    n, obs_dim, critic_dim, act_dim = 8, 12, 20, 6
    obs = torch.randn(n, obs_dim)
    critic_obs = torch.randn(n, critic_dim)
    policy = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="teacher",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      init_noise_std=5.0,
    )
    alg = SettlePPO(policy, num_learning_epochs=1, num_mini_batches=2, device="cpu")
    alg.init_storage("rl", n, 2, [obs_dim], [critic_dim], [act_dim])
    for _ in range(2):
      with torch.inference_mode():
        alg.act(obs, critic_obs)
        alg.process_env_step(torch.zeros(n), torch.zeros(n), {})
    alg.compute_returns(critic_obs)
    stats = alg.update()
    self.assertGreater(stats["latent_mse"], 0.0)
    self.assertLessEqual(policy.std.max().item(), SettlePPO.max_action_std + 1e-6)

  def test_gait_terms_penalize_shuffling_and_reward_clean_steps(self):
    target = torch.tensor([[0.25, 0.0], [0.25, 0.0]])
    root_vel = torch.tensor([[0.25, 0.0], [0.25, 0.0]])
    foot_vel = torch.tensor(
      [[[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]]]
    )
    clearance = torch.tensor([[0.01, 0.0], [0.06, 0.0]])
    sole_speed = torch.zeros(2, 2)
    contact = torch.tensor([[True, True], [True, True]])
    peaks = torch.tensor([[0.01, 0.0], [0.06, 0.0]])
    first_contact = torch.tensor([[True, False], [True, False]])
    last_air_time = torch.tensor([[0.06, 0.0], [0.20, 0.0]])
    clr_r, swing_r, _, air_r, _, _, _ = gait_terms(
      target,
      foot_vel,
      clearance,
      sole_speed,
      contact,
      peaks,
      first_contact,
      last_air_time=last_air_time,
      root_velocity=root_vel,
    )
    self.assertLess(clr_r[0].item(), clr_r[1].item())
    self.assertLess(swing_r[0].item(), swing_r[1].item())
    self.assertLess(air_r[0].item(), 0.0)
    self.assertGreater(air_r[1].item(), 0.0)
    # Verify no flat deadzone below 0.04 s (0.01 s should be penalized more than 0.03 s).
    _, _, _, air_tiny, _, _, _ = gait_terms(
      target,
      foot_vel,
      clearance,
      sole_speed,
      contact,
      peaks,
      first_contact,
      last_air_time=torch.tensor([[0.01, 0.0], [0.03, 0.0]]),
      root_velocity=root_vel,
    )
    self.assertLess(air_tiny[0].item(), air_tiny[1].item())

  def test_privileged_command_mirror_is_involution_and_swaps_sides(self):
    torch.manual_seed(11)
    # 3 history frames x 44 dims = 132
    raw = torch.randn(4, 3 * 44)
    mirrored = _mirror_privileged_command(raw)
    roundtrip = _mirror_privileged_command(mirrored)
    torch.testing.assert_close(roundtrip, raw)
    # Frame 0 checks: cmd_xy y-flip, left/right wrist swap & y-flip, mask swap, scalars intact
    f0 = raw[:, :44]
    m0 = mirrored[:, :44]
    torch.testing.assert_close(m0[:, 0], f0[:, 0])
    torch.testing.assert_close(m0[:, 1], -f0[:, 1])
    # load_b point 0 (left wrist) <-> point 1 (right wrist) with (+x, -y, +z)
    torch.testing.assert_close(m0[:, 2:5], f0[:, 5:8] * torch.tensor([1.0, -1.0, 1.0]))
    torch.testing.assert_close(m0[:, 5:8], f0[:, 2:5] * torch.tensor([1.0, -1.0, 1.0]))
    # mask (indices 38..41): swap (0<->1, 2<->3)
    torch.testing.assert_close(m0[:, 38:42], f0[:, [39, 38, 41, 40]])
    # ramp_factor & spring (42..43): invariant
    torch.testing.assert_close(m0[:, 42:44], f0[:, 42:44])

  def test_arm_nullspace_and_unloaded_posture_gating(self):
    num_joints = len(PT2_JOINT_NAMES)
    q_def = torch.zeros(3, num_joints)
    q = torch.zeros(3, num_joints)
    idx = {name: i for i, name in enumerate(PT2_JOINT_NAMES)}
    # Env 0: pitch/roll within 0.55 rad comfort zone -> zero nullspace cost
    q[0, idx["left_shoulder_pitch_joint"]] = 0.40
    q[0, idx["right_shoulder_roll_joint"]] = -0.50
    # Env 1: coaxial shoulder_yaw twisted -> penalized
    q[1, idx["left_shoulder_yaw_joint"]] = 0.50
    # Env 2: shoulder_pitch beyond 0.55 rad comfort zone -> penalized
    q[2, idx["right_shoulder_pitch_joint"]] = 1.05

    robot = types.SimpleNamespace(
      joint_names=list(PT2_JOINT_NAMES),
      data=types.SimpleNamespace(joint_pos=q, default_joint_pos=q_def),
    )
    term = types.SimpleNamespace(
      mask=torch.tensor(
        [
          [False, False, False, False],
          [True, False, False, False],
          [False, False, False, False],
        ]
      ),
      offset=torch.zeros(3, 4, 3),
    )
    # Env 2 right wrist still recovering (>5mm) -> right side gated off
    term.offset[2, 1, 0] = 0.02
    env = types.SimpleNamespace(
      device="cpu",
      scene={"robot": robot},
      command_manager=types.SimpleNamespace(get_term=lambda _name: term),
    )

    null_cost = arm_nullspace_regularization(env)
    self.assertAlmostEqual(null_cost[0].item(), 0.0, places=6)
    self.assertGreater(null_cost[1].item(), 0.15)
    self.assertGreater(null_cost[2].item(), 0.30)

    # Env 1 left side is loaded (masked), right side is at default -> positive reward (+1.2)
    idle_rew = unloaded_arm_posture(env)
    self.assertAlmostEqual(idle_rew[1].item(), 1.2, places=5)
    # Env 2 right side is recovering (gated off), left side is at default -> +1.2
    self.assertAlmostEqual(idle_rew[2].item(), 1.2, places=5)

  def test_ppo_mirror_loss_reports_symmetry_stat(self):
    torch.manual_seed(3)
    n, obs_dim, critic_dim, act_dim = 8, 12, 20, 6
    obs = torch.randn(n, obs_dim)
    critic_obs = torch.randn(n, critic_dim)
    policy = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="teacher",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      init_noise_std=0.4,
    )
    dummy_helper = types.SimpleNamespace(
      mirror_obs=lambda o, c: (-o, -c),
      mirror_actions=lambda a: -a,
    )
    alg = SettlePPO(
      policy,
      mirror_helper=dummy_helper,
      mirror_loss_coef=1.0,
      num_learning_epochs=1,
      num_mini_batches=2,
      device="cpu",
    )
    alg.init_storage("rl", n, 2, [obs_dim], [critic_dim], [act_dim])
    for _ in range(2):
      with torch.inference_mode():
        alg.act(obs, critic_obs)
        alg.process_env_step(torch.zeros(n), torch.zeros(n), {})
    alg.compute_returns(critic_obs)
    stats = alg.update()
    self.assertIn("symmetry", stats)
    self.assertGreaterEqual(stats["symmetry"], 0.0)

  def test_foot_distance_penalty_enforces_body_frame_lateral_width(self):
    import math

    # Env 0: yaw=0, healthy standing/wide stride (dY=0.198m) -> 0 penalty
    # Env 1: yaw=0, long forward stride (dX=0.25m) but narrow catwalk (dY=0.12m) -> penalized
    # Env 2: yaw=+90deg, same narrow catwalk rotated into world frame -> same penalty
    # Env 3: yaw=0, crossed feet (dY=-0.04m) -> penalized more than Env 1
    q0 = [1.0, 0.0, 0.0, 0.0]
    q90 = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    root_quat = torch.tensor([q0, q0, q90, q0], dtype=torch.float32)
    foot_pos = torch.tensor(
      [
        [[0.10, 0.099, 0.05], [-0.10, -0.099, 0.05]],
        [[0.25, 0.060, 0.05], [0.00, -0.060, 0.05]],
        [[-0.060, 0.25, 0.05], [0.060, 0.00, 0.05]],
        [[0.10, -0.020, 0.05], [0.00, 0.020, 0.05]],
      ],
      dtype=torch.float32,
    )
    robot = types.SimpleNamespace(
      body_names=list(FEET),
      data=types.SimpleNamespace(
        body_link_pos_w=foot_pos, root_link_quat_w=root_quat
      ),
    )
    term = types.SimpleNamespace(
      effective_stepping_speed=lambda: torch.tensor([0.0, 0.25, 0.25, 0.25])
    )
    env = types.SimpleNamespace(
      scene={"robot": robot},
      extras={"log": {}},
      command_manager=types.SimpleNamespace(get_term=lambda _name: term),
    )
    cost = foot_distance_penalty(env, min_distance=0.17, min_lateral_distance=0.18)
    self.assertAlmostEqual(cost[0].item(), 0.0, places=6)
    self.assertAlmostEqual(cost[1].item(), 0.06, places=5)
    self.assertAlmostEqual(cost[2].item(), 0.06, places=5)
    self.assertGreater(cost[3].item(), cost[1].item())
    self.assertIn("Settle/foot_lateral_gap_m", env.extras["log"])
    self.assertIn("Settle/moving_foot_lateral_gap_m", env.extras["log"])
    self.assertLess(
      env.extras["log"]["Settle/moving_foot_lateral_gap_m"].item(),
      env.extras["log"]["Settle/foot_lateral_gap_m"].item(),
    )

  def test_env_cfg_has_no_gait_phase_leakage(self):
    cfg = pt2_settle_env_cfg(play=False)
    self.assertNotIn("gait_phase", cfg.observations["actor"].terms)
    self.assertNotIn("gait_phase", cfg.observations["critic"].terms)
    self.assertEqual(cfg.observations["actor"].history_length, 10)
    self.assertIsNone(cfg.commands["twist"].gait_phase)
    self.assertNotIn("gait_phase_contact", cfg.rewards)
    self.assertIn("clock_free_gait", cfg.rewards)

  def test_clock_free_gait_terms_rewards_standing_and_clean_steps(self):
    # Env 0: standing with both feet planted -> high standing bonus
    # Env 1: standing with one foot lifted (idle fidgeting) -> lower
    # Env 2: moving cleanly in single support with 0.24s symmetric touchdown -> highest
    # Env 3: moving shuffling in double stance with 0.02s touchdown -> lowest
    contact = torch.tensor(
      [[True, True], [True, False], [True, False], [True, True]]
    )
    sole_speed = torch.tensor(
      [[0.0, 0.0], [0.0, 0.0], [0.01, 0.3], [0.25, 0.25]]
    )
    first_contact = torch.tensor(
      [[False, False], [False, False], [True, False], [True, False]]
    )
    last_air = torch.tensor(
      [[0.0, 0.0], [0.0, 0.0], [0.24, 0.24], [0.02, 0.18]]
    )
    last_contact = torch.tensor(
      [[1.0, 1.0], [1.0, 0.0], [0.30, 0.30], [0.05, 0.50]]
    )
    active = torch.tensor([False, False, True, True])
    progress = torch.tensor([0.0, 0.0, 1.0, 1.0])
    rew, sym, _ = clock_free_gait_terms(
      contact=contact,
      sole_speed=sole_speed,
      first_contact=first_contact,
      last_air_time=last_air,
      last_contact_time=last_contact,
      active=active,
      progress=progress,
      step_dt=0.02,
      peak_heights=torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [0.045, 0.0], [0.005, 0.0]]
      ),
    )
    self.assertGreater(rew[0].item(), rew[1].item())
    self.assertGreater(rew[2].item(), rew[3].item())
    self.assertGreater(sym[2].item(), sym[3].item())

    # Verify micro-tap (0.005 m peak) cannot farm air-time, and extreme lunge (0.45 s) is penalized.
    quality_rew, _, _ = clock_free_gait_terms(
      contact=torch.tensor([[True, False], [True, False], [True, False]]),
      sole_speed=torch.tensor([[0.01, 0.3], [0.01, 0.3], [0.01, 0.3]]),
      first_contact=torch.tensor([[True, False], [True, False], [True, False]]),
      last_air_time=torch.tensor([[0.24, 0.24], [0.24, 0.24], [0.45, 0.45]]),
      last_contact_time=torch.tensor([[0.30, 0.30], [0.30, 0.30], [0.30, 0.30]]),
      active=torch.tensor([True, True, True]),
      progress=torch.tensor([1.0, 1.0, 1.0]),
      step_dt=0.02,
      peak_heights=torch.tensor([[0.045, 0.0], [0.005, 0.0], [0.045, 0.0]]),
    )
    self.assertGreater(quality_rew[0].item(), quality_rew[1].item())
    self.assertGreater(quality_rew[0].item(), quality_rew[2].item())

  def test_settle_amp_motion_dir_excludes_running_clips(self):
    from pathlib import Path

    rl_cfg = pt2_settle_ppo_cfg("teacher")
    self.assertEqual(rl_cfg.amp_motion_files, PT2_SETTLE_MOTION_DIR)
    motion_dir = Path(PT2_SETTLE_MOTION_DIR)
    self.assertTrue(motion_dir.is_dir())
    names = {p.name for p in motion_dir.glob("*.npz")}
    self.assertEqual(len(names), 16)
    for forbidden in (
      "127_04_stageii.npz",
      "127_06_stageii.npz",
      "C12_-_run_turn_left_45_stageii.npz",
      "C17_-_run_change_direction_stageii.npz",
    ):
      self.assertNotIn(forbidden, names)
    for required in (
      "A1_-_Stand_stageii.npz",
      "B15_forward_only_stageii.npz",
      "backward_slow_small_step.npz",
    ):
      self.assertIn(required, names)
      self.assertTrue((motion_dir / required).resolve().is_file())


if __name__ == "__main__":
  unittest.main()
