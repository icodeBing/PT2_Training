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
from src.tasks.settle.mdp import (
  arm_nullspace_regularization,
  foot_contact_yaw_slip,
  heading_tracking,
  hip_roll_abduction_l2,
  straight_foot_yaw_penalty,
  tracking_velocity,
  unloaded_arm_posture,
)
from src.tasks.settle.rl import (
  DEFAULT_ACTOR_TERM_DIMS,
  PHYS_AUX_DIM,
  PT2_SETTLE_MOTION_DIR,
  SettleActorCritic,
  SettleExport,
  SettlePPO,
  SettleRunner,
  TemporalAdaptEncoder,
  _build_critic_column_remap,
  _detect_checkpoint_adapt_spec,
  _expand_normalizer_state,
  compute_phys_aux_loss,
  extract_settle_phys_targets,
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
    self.assertTrue(
      all(k.startswith(("adapt_encoder.", "adapt_ema.")) for k in changed)
    )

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
    # 3 history frames x 47 dims = 141 (with safe_norm, target_yaw_rate, rc_yaw_rate_active)
    raw = torch.randn(4, 3 * 47)
    mirrored = _mirror_privileged_command(raw)
    roundtrip = _mirror_privileged_command(mirrored)
    torch.testing.assert_close(roundtrip, raw)
    # Frame 0 checks: cmd_xy y-flip, left/right wrist swap & y-flip, mask swap, tail signs
    f0 = raw[:, :47]
    m0 = mirrored[:, :47]
    torch.testing.assert_close(m0[:, 0], f0[:, 0])
    torch.testing.assert_close(m0[:, 1], -f0[:, 1])
    # load_b point 0 (left wrist) <-> point 1 (right wrist) with (+x, -y, +z)
    torch.testing.assert_close(m0[:, 2:5], f0[:, 5:8] * torch.tensor([1.0, -1.0, 1.0]))
    torch.testing.assert_close(m0[:, 5:8], f0[:, 2:5] * torch.tensor([1.0, -1.0, 1.0]))
    # mask (indices 38..41): swap (0<->1, 2<->3)
    torch.testing.assert_close(m0[:, 38:42], f0[:, [39, 38, 41, 40]])
    # ramp_factor, spring, safe_norm (42..44): reflection-invariant (+1)
    torch.testing.assert_close(m0[:, 42:45], f0[:, 42:45])
    # target_yaw_rate, rc_yaw_rate_active (45..46): negated (-1)
    torch.testing.assert_close(m0[:, 45:47], -f0[:, 45:47])
    # Legacy 44-dim frame backward compatibility
    raw_legacy = torch.randn(4, 3 * 44)
    torch.testing.assert_close(
      _mirror_privileged_command(_mirror_privileged_command(raw_legacy)), raw_legacy
    )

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
    # Env 4: yaw=0, splayed A-frame stance (dY=0.32m > max_lateral_distance=0.24m) -> penalized
    q0 = [1.0, 0.0, 0.0, 0.0]
    q90 = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    root_quat = torch.tensor([q0, q0, q90, q0, q0], dtype=torch.float32)
    foot_pos = torch.tensor(
      [
        [[0.10, 0.099, 0.05], [-0.10, -0.099, 0.05]],
        [[0.25, 0.060, 0.05], [0.00, -0.060, 0.05]],
        [[-0.060, 0.25, 0.05], [0.060, 0.00, 0.05]],
        [[0.10, -0.020, 0.05], [0.00, 0.020, 0.05]],
        [[0.00, 0.160, 0.05], [0.00, -0.160, 0.05]],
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
      effective_stepping_speed=lambda: torch.tensor([0.0, 0.25, 0.25, 0.25, 0.15]),
      body_velocity=torch.tensor(
        [[0.0, 0.0], [0.25, 0.0], [0.25, 0.0], [0.25, 0.0], [0.0, 0.0]]
      ),
      command=torch.tensor(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 0.5]]
      ),
      target_yaw_rate=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5]),
    )
    env = types.SimpleNamespace(
      scene={"robot": robot},
      extras={"log": {}},
      command_manager=types.SimpleNamespace(get_term=lambda _name: term),
    )
    cost = foot_distance_penalty(
      env,
      min_distance=0.17,
      min_lateral_distance=0.19,
      max_lateral_distance=0.25,
      lateral_quad_scale=0.03,
      quad_weight=0.15,
    )
    self.assertAlmostEqual(cost[0].item(), 0.0, places=6)
    # dY=0.12 -> deficit=0.07 -> quad=(0.07/0.03)^2 clamped to 4.0 -> 0.07 + 0.15*4.0 = 0.67
    self.assertAlmostEqual(cost[1].item(), 0.67, places=5)
    self.assertAlmostEqual(cost[2].item(), 0.67, places=5)
    self.assertGreater(cost[3].item(), cost[1].item())
    # dY=0.32 -> excess=0.07 -> 0.07 + 0.15*4.0 = 0.67
    self.assertAlmostEqual(cost[4].item(), 0.67, places=5)
    self.assertIn("Settle/foot_lateral_gap_m", env.extras["log"])
    self.assertIn("Settle/moving_foot_lateral_gap_m", env.extras["log"])
    self.assertIn("Settle/forward_foot_lateral_gap_m", env.extras["log"])
    self.assertIn("Settle/forward_foot_narrow_17cm_frac", env.extras["log"])

  def test_hip_roll_abduction_l2_and_turn_in_place_drift(self):
    q_def = torch.zeros(4, len(PT2_JOINT_NAMES))
    q = torch.zeros_like(q_def)
    idx = {name: i for i, name in enumerate(PT2_JOINT_NAMES)}
    # Env 0: outward abduction inside 0.10 rad deadband -> 0 cost
    q[0, idx["left_hip_roll_joint"]] = 0.08
    q[0, idx["right_hip_roll_joint"]] = -0.09
    # Env 1: splayed legs (+0.30 / -0.30 rad -> excess 0.20 each -> 0.08)
    q[1, idx["left_hip_roll_joint"]] = 0.30
    q[1, idx["right_hip_roll_joint"]] = -0.30
    # Env 2: hip_pitch ignored -> 0 cost
    q[2, idx["left_hip_pitch_joint"]] = 0.60
    # Env 3: inward adduction (-0.07 left, +0.07 right -> excess 0.05 each * 2.0 scale = 0.01)
    q[3, idx["left_hip_roll_joint"]] = -0.07
    q[3, idx["right_hip_roll_joint"]] = 0.07
    robot_hr = types.SimpleNamespace(
      joint_names=list(PT2_JOINT_NAMES),
      data=types.SimpleNamespace(joint_pos=q, default_joint_pos=q_def),
    )
    hr_cost = hip_roll_abduction_l2(
      types.SimpleNamespace(device="cpu", scene={"robot": robot_hr}),
      deadband_rad=0.10,
      adduction_deadband_rad=0.02,
      adduction_scale=2.0,
    )
    self.assertAlmostEqual(hr_cost[0].item(), 0.0, places=6)
    self.assertAlmostEqual(hr_cost[1].item(), 0.08, places=5)
    self.assertAlmostEqual(hr_cost[2].item(), 0.0, places=6)
    self.assertAlmostEqual(hr_cost[3].item(), 0.01, places=5)

    # Pure turn-in-place drift penalty: 0.30 m/s drift should score much worse than 0.03 m/s.
    robot_vel = types.SimpleNamespace(
      data=types.SimpleNamespace(
        root_link_lin_vel_w=torch.tensor([[0.03, 0.0, 0.0], [0.30, 0.0, 0.0]]),
        root_link_ang_vel_w=torch.tensor([[0.0, 0.0, 0.50], [0.0, 0.0, 0.50]]),
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]]),
        default_root_state=torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]]),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
      )
    )
    term = types.SimpleNamespace(
      cfg=types.SimpleNamespace(heading_mode="follow_pull"),
      robot=robot_vel,
      body_velocity=torch.zeros(2, 2),
      target_yaw_rate=torch.tensor([0.50, 0.50]),
      heading_error=torch.zeros(2),
      follow_force=torch.zeros(2, 2),
      applied_load=torch.zeros(2, 4, 3),
    )
    env = types.SimpleNamespace(
      scene={"robot": robot_vel},
      command_manager=types.SimpleNamespace(get_term=lambda _name: term),
      extras={"log": {}},
    )
    rew = tracking_velocity(env)
    self.assertIn("Settle/turn_in_place_drift_m_s", env.extras["log"])
    self.assertGreater(rew[0].item() - rew[1].item(), 2.5)

  def test_env_cfg_has_no_gait_phase_leakage(self):
    cfg = pt2_settle_env_cfg(play=False)
    self.assertNotIn("gait_phase", cfg.observations["actor"].terms)
    self.assertNotIn("gait_phase", cfg.observations["critic"].terms)
    self.assertEqual(cfg.observations["actor"].history_length, 10)
    self.assertIsNone(cfg.commands["twist"].gait_phase)
    self.assertNotIn("gait_phase_contact", cfg.rewards)
    self.assertIn("clock_free_gait", cfg.rewards)
    # Critic must have zero observation delay even when actor has realistic sim2real delay.
    for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
      self.assertEqual(cfg.observations["critic"].terms[name].delay_min_lag, 0)
      self.assertEqual(cfg.observations["critic"].terms[name].delay_max_lag, 0)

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

  def test_temporal_adapt_encoder_layout_and_onnx_export(self):
    import tempfile
    from pathlib import Path

    torch.manual_seed(19)
    obs_dim = sum(DEFAULT_ACTOR_TERM_DIMS) * 10  # 720
    critic_dim = 60
    act_dim = 21
    policy = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="adapt",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="tcn",
      adapt_term_dims=DEFAULT_ACTOR_TERM_DIMS,
      adapt_history_length=10,
      use_phys_head=True,
    )
    self.assertIsInstance(policy.adapt_encoder, TemporalAdaptEncoder)
    self.assertEqual(policy.adapt_encoder_type, "tcn")
    x1 = torch.randn(1, obs_dim)
    x4 = torch.randn(4, obs_dim)
    z4 = policy.student_latent(x4)
    self.assertEqual(tuple(z4.shape), (4, SettleActorCritic.latent_dim))
    phys = policy.predict_physics(x4)
    self.assertEqual(tuple(phys.shape), (4, PHYS_AUX_DIM))

    exporter = SettleExport(policy, torch.nn.Identity(), torch.nn.Identity())
    exporter.eval()
    torch.testing.assert_close(exporter(x1), policy.act_inference(x1))
    torch.testing.assert_close(exporter(x4), policy.act_inference(x4))

    try:
      import onnx
      import onnxruntime as ort
    except ImportError:
      return
    with tempfile.TemporaryDirectory() as tmp:
      onnx_file = Path(tmp) / "tcn_student.onnx"
      torch.onnx.export(
        exporter,
        x1,
        str(onnx_file),
        export_params=True,
        opset_version=18,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False,
      )
      onnx.checker.check_model(onnx.load(str(onnx_file)))
      sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
      ort_out = sess.run(None, {"obs": x4.numpy()})[0]
      with torch.no_grad():
        pt_out = exporter(x4).numpy()
      self.assertLess(float((pt_out - ort_out).__abs__().max()), 1e-4)

  def test_compute_phys_aux_loss_exact_metrics(self):
    target = torch.tensor(
      [
        [0.5, -0.25, 0.0, 0.4, -0.2, 1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
      ]
    )
    pred = target.clone()
    pred[:, 5:] = torch.where(target[:, 5:] > 0.5, 6.0, -6.0)
    pred[:, 0] += 0.1  # 2.0 N exact offset on Fx
    loss, m = compute_phys_aux_loss(pred, target)
    self.assertGreater(loss.item(), 0.0)
    self.assertAlmostEqual(m["force_x_rmse_N"], 2.0, places=4)
    self.assertAlmostEqual(m["force_y_rmse_N"], 0.0, places=5)
    self.assertAlmostEqual(m["vel_xy_rmse_m_s"], 0.0, places=5)
    self.assertAlmostEqual(m["over_safe_f1"], 1.0, places=5)
    self.assertAlmostEqual(m["mask_acc"], 1.0, places=5)

  def test_adapt_action_distill_phys_aux_and_mirror_keep_actor_frozen(self):
    torch.manual_seed(23)
    n, obs_dim, critic_dim, act_dim = 8, sum(DEFAULT_ACTOR_TERM_DIMS) * 10, 40, 6
    obs = torch.randn(n, obs_dim)
    critic_obs = torch.randn(n, critic_dim)
    phys_gt = torch.zeros(n, PHYS_AUX_DIM)
    phys_gt[:, :5] = torch.randn(n, 5) * 0.2
    phys_gt[:, 5:] = (torch.rand(n, 5) > 0.5).float()

    policy = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="adapt",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="tcn",
      adapt_term_dims=DEFAULT_ACTOR_TERM_DIMS,
      adapt_history_length=10,
      use_phys_head=True,
    )
    baseline = {k: v.clone() for k, v in policy.state_dict().items()}
    dummy_mirror = types.SimpleNamespace(
      mirror_obs=lambda o, c: (-o, -c),
      mirror_actions=lambda a: -a,
    )
    alg = SettlePPO(
      policy,
      mirror_helper=dummy_mirror,
      adapt_lr=3e-4,
      adapt_min_lr=3e-5,
      adapt_total_iters=10,
      adapt_action_distill_coef=2.0,
      adapt_phys_aux_coef=1.0,
      adapt_mirror_coef=1.0,
      num_learning_epochs=2,
      num_mini_batches=2,
      device="cpu",
    )
    alg.init_storage("rl", n, 2, [obs_dim], [critic_dim], [act_dim])
    for _ in range(2):
      with torch.inference_mode():
        alg.act(obs, critic_obs)
        alg.record_phys_targets(phys_gt)
        alg.process_env_step(torch.zeros(n), torch.zeros(n), {})
    stats = alg.update()
    for key in ("latent_mse", "action_distill", "phys_aux", "adapt_mirror"):
      self.assertIn(key, stats)
      self.assertGreaterEqual(stats[key], 0.0)
    self.assertIn("force_xy_rmse_N", alg.last_phys_metrics)
    self.assertIn("over_safe_f1", alg.last_phys_metrics)
    self.assertIn("mask_acc", alg.last_phys_metrics)

    changed = {
      k for k, v in policy.state_dict().items() if not torch.equal(baseline[k], v)
    }
    self.assertTrue(any(k.startswith("adapt_encoder.") for k in changed))
    self.assertTrue(any(k.startswith("phys_head.") for k in changed))
    self.assertTrue(
      all(k.startswith(("adapt_encoder.", "adapt_ema.", "phys_head.")) for k in changed)
    )

  def test_finetune_gradient_isolation_modes(self):
    n, obs_dim, critic_dim, act_dim = 8, 24, 32, 6

    def run_mode(
      mode: str, phys_coef: float, latent_coef: float = 1.0
    ) -> tuple[set[str], SettleActorCritic, dict[str, float]]:
      torch.manual_seed(31)
      obs = torch.randn(n, obs_dim)
      critic_obs = torch.randn(n, critic_dim)
      phys_gt = torch.zeros(n, PHYS_AUX_DIM)
      phys_gt[:, :5] = torch.randn(n, 5) * 0.2
      phys_gt[:, 5:] = (torch.rand(n, 5) > 0.5).float()

      policy = SettleActorCritic(
        obs_dim,
        critic_dim,
        act_dim,
        stage="finetune",
        actor_hidden_dims=(32,),
        critic_hidden_dims=(32,),
        adapt_encoder_type="mlp",
        use_phys_head=True,
      )
      baseline = {k: v.clone() for k, v in policy.state_dict().items()}
      alg = SettlePPO(
        policy,
        finetune_encoder_mode=mode,
        finetune_latent_coef=latent_coef,
        finetune_phys_aux_coef=phys_coef,
        finetune_ema_tau=0.04,
        num_learning_epochs=1,
        num_mini_batches=2,
        device="cpu",
      )
      alg.init_storage("rl", n, 2, [obs_dim], [critic_dim], [act_dim])
      for _ in range(2):
        with torch.inference_mode():
          alg.act(obs, critic_obs)
          alg.record_phys_targets(phys_gt)
          alg.process_env_step(torch.randn(n), torch.zeros(n), {})
      alg.compute_returns(critic_obs)
      stats = alg.update()
      self.assertIn("force_xy_rmse_N", alg.last_phys_metrics)
      changed = {
        k for k, v in policy.state_dict().items() if not torch.equal(baseline[k], v)
      }
      return changed, policy, stats

    # 1. freeze: actor updates, encoder, ema & phys_head strictly untouched.
    changed_freeze, _, _ = run_mode("freeze", 0.5)
    self.assertTrue(any(k.startswith("actor.") for k in changed_freeze))
    self.assertFalse(
      any(
        k.startswith(("adapt_encoder.", "adapt_ema.", "phys_head."))
        for k in changed_freeze
      )
    )

    # 2. detach with latent_coef=0 and phys_coef=0: proves ZERO RL gradient leaks.
    changed_detach_noop, _, _ = run_mode("detach", 0.0, latent_coef=0.0)
    self.assertTrue(any(k.startswith("actor.") for k in changed_detach_noop))
    self.assertFalse(
      any(
        k.startswith(("adapt_encoder.", "adapt_ema.", "phys_head."))
        for k in changed_detach_noop
      )
    )

    # 3. detach default (FACET EMA + teacher/phys anchor): actor via RL, encoder+phys via
    #    post-PPO anchored distillation, adapt_ema Polyak-averaged (not equal to raw encoder),
    #    and SettleExport uses adapt_ema matching act_inference.
    changed_detach_ema, pol_ema, stats_ema = run_mode("detach", 0.5, latent_coef=1.0)
    self.assertIn("latent_mse", stats_ema)
    self.assertIn("phys_aux", stats_ema)
    self.assertTrue(any(k.startswith("actor.") for k in changed_detach_ema))
    self.assertTrue(any(k.startswith("adapt_encoder.") for k in changed_detach_ema))
    self.assertTrue(any(k.startswith("adapt_ema.") for k in changed_detach_ema))
    self.assertTrue(any(k.startswith("phys_head.") for k in changed_detach_ema))
    self.assertFalse(
      torch.equal(
        pol_ema.adapt_encoder[0][0].weight, pol_ema.adapt_ema[0][0].weight
      )
    )
    probe_obs = torch.randn(4, obs_dim)
    exporter = SettleExport(pol_ema, torch.nn.Identity(), torch.nn.Identity())
    torch.testing.assert_close(exporter(probe_obs), pol_ema.act_inference(probe_obs))

    # 4. joint with phys_coef=0: unshielded RL gradients flow into adapt_encoder.
    changed_joint, _, _ = run_mode("joint", 0.0, latent_coef=0.0)
    self.assertTrue(any(k.startswith("actor.") for k in changed_joint))
    self.assertTrue(any(k.startswith("adapt_encoder.") for k in changed_joint))
    self.assertFalse(any(k.startswith("phys_head.") for k in changed_joint))

  def test_teacher_roa_reg_lambda_and_phys_metrics_preserved(self):
    torch.manual_seed(41)
    n, obs_dim, critic_dim, act_dim = 8, 24, 32, 6
    obs = torch.randn(n, obs_dim)
    critic_obs = torch.randn(n, critic_dim)
    phys_gt = torch.zeros(n, PHYS_AUX_DIM)
    phys_gt[:, :5] = torch.randn(n, 5) * 0.2
    phys_gt[:, 5:] = (torch.rand(n, 5) > 0.5).float()

    policy = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="teacher",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="mlp",
      use_phys_head=True,
    )
    alg = SettlePPO(
      policy,
      teacher_reg_lambda=0.05,
      teacher_reg_warmup_iters=2,
      num_learning_epochs=1,
      num_mini_batches=2,
      device="cpu",
    )
    alg.init_storage("rl", n, 2, [obs_dim], [critic_dim], [act_dim])
    for expected_step in range(2):
      for _ in range(2):
        with torch.inference_mode():
          alg.act(obs, critic_obs)
          alg.record_phys_targets(phys_gt)
          alg.process_env_step(torch.randn(n), torch.zeros(n), {})
      alg.compute_returns(critic_obs)
      stats = alg.update()
      self.assertIn("roa_reg", stats)
      self.assertIn("roa_reg_lambda", stats)
      self.assertIn("force_xy_rmse_N", alg.last_phys_metrics)
      if expected_step == 0:
        self.assertAlmostEqual(stats["roa_reg_lambda"], 0.0, places=6)
      else:
        self.assertGreater(stats["roa_reg_lambda"], 0.0)
        self.assertGreater(stats["roa_reg"], 0.0)

  def test_over_safe_phys_target_aligned_to_applied_load(self):
    # Env 0: applied_load=12 N > safe=8 N, even though next-step follow_force is 0.
    # Env 1: applied_load=4 N <= safe=8 N, even though next-step follow_force is 6 N.
    applied = torch.zeros(2, 4, 3)
    applied[0, 0, 0] = 12.0
    applied[1, 0, 0] = 4.0
    term = types.SimpleNamespace(
      applied_load=applied,
      safe=torch.tensor([[8.0], [8.0]]),
      follow_force=torch.tensor([[0.0, 0.0], [6.0, 0.0]]),
    )
    robot = types.SimpleNamespace(
      data=types.SimpleNamespace(
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        root_link_lin_vel_b=torch.zeros(2, 3),
      )
    )
    env = types.SimpleNamespace(
      command_manager=types.SimpleNamespace(
        active_terms=("twist",), get_term=lambda _name: term
      ),
      scene={"robot": robot},
    )
    targets = extract_settle_phys_targets(env, "cpu")
    assert targets is not None
    torch.testing.assert_close(targets[:, 5], torch.tensor([1.0, 0.0]))

  def test_rc_heading_tracking_tight_and_logs_rc_metric(self):
    # Env 0: rc_active, exact tracking (wz = +0.50)
    # Env 1: rc_active, ignoring RC (wz = 0.00)
    # Env 2: rc_active, 3x overspeed (wz = +1.50)
    # Env 3: straight aligned (target_wz=0), mild 0.12 rad/s inside 0.14 deadband
    # Env 4: straight aligned (target_wz=0), 0.50 rad/s pelvic yaw wobble -> penalized
    term = types.SimpleNamespace(
      cfg=types.SimpleNamespace(heading_mode="follow_pull"),
      robot=types.SimpleNamespace(
        data=types.SimpleNamespace(
          root_link_ang_vel_w=torch.tensor(
            [
              [0.0, 0.0, 0.50],
              [0.0, 0.0, 0.0],
              [0.0, 0.0, 1.50],
              [0.0, 0.0, 0.12],
              [0.0, 0.0, 0.50],
            ]
          )
        )
      ),
      heading_error=torch.zeros(5),
      target_yaw_rate=torch.tensor([0.50, 0.50, 0.50, 0.0, 0.0]),
      pull_angle_error=torch.zeros(5),
      rc_active=torch.tensor([True, True, True, False, False]),
      turn_align_mode=torch.tensor([False, False, False, True, True]),
    )
    env = types.SimpleNamespace(
      command_manager=types.SimpleNamespace(get_term=lambda _name: term),
      extras={"log": {}},
    )
    rew = heading_tracking(env)
    self.assertIn("Settle/rc_yaw_rate_error_rad_s", env.extras["log"])
    self.assertGreater(rew[0].item(), 4.9)
    self.assertLess(rew[1].item(), -0.5)
    self.assertLess(rew[2].item(), -4.0)
    self.assertGreater(rew[3].item(), 2.4)
    self.assertLess(rew[4].item(), 0.8)

  def test_straight_foot_yaw_and_contact_yaw_slip_reorder_primaries(self):
    import math
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    def z_quat(deg: float) -> list[float]:
      rad = math.radians(deg)
      return [math.cos(0.5 * rad), 0.0, 0.0, math.sin(0.5 * rad)]

    # Env 0: straight walk, both feet within 4 deg deadband -> 0 penalty
    # Env 1: straight walk, left foot twisted +16 deg IN STANCE, right foot 0 deg
    # Env 2: straight walk, left foot twisted -16 deg IN SWING, right foot 0 deg (lower swing_weight)
    # Env 3: turning (target_yaw_rate=0.40), left foot +16 deg -> gated off (0 penalty)
    root_q = torch.tensor([z_quat(0.0)] * 4, dtype=torch.float32)
    foot_q = torch.tensor(
      [
        [z_quat(3.0), z_quat(-3.0)],
        [z_quat(16.0), z_quat(0.0)],
        [z_quat(-16.0), z_quat(0.0)],
        [z_quat(16.0), z_quat(0.0)],
      ],
      dtype=torch.float32,
    )
    # Sensor primaries intentionally REVERSED (right, left) matching pt2.xml model order!
    sensor = types.SimpleNamespace(
      primary_names=("right_ankle_roll_link", "left_ankle_roll_link"),
      data=types.SimpleNamespace(
        # Env 1: left in stance (col 1 = 1), right in swing (col 0 = 0)
        # Env 2: left in swing (col 1 = 0), right in stance (col 0 = 1)
        found=torch.tensor([[1, 1], [0, 1], [1, 0], [1, 1]]),
        force_history=torch.tensor(
          [
            [[[0, 0, 50.0]], [[0, 0, 50.0]]],
            [[[0, 0, 0.0]], [[0, 0, 50.0]]],
            [[[0, 0, 50.0]], [[0, 0, 0.0]]],
            [[[0, 0, 50.0]], [[0, 0, 50.0]]],
          ],
          dtype=torch.float32,
        ),
        force=None,
      ),
    )
    ang_vel = torch.zeros(4, 2, 3)
    # Left foot (body_id 0) spins 1.05 rad/s in Env 1 (stance) and Env 2 (swing).
    ang_vel[1, 0, 2] = 1.05
    ang_vel[2, 0, 2] = 1.05
    robot = types.SimpleNamespace(
      body_names=list(FEET),
      data=types.SimpleNamespace(
        body_link_quat_w=foot_q,
        root_link_quat_w=root_q,
        body_link_ang_vel_w=ang_vel,
      ),
    )
    term = types.SimpleNamespace(
      body_velocity=torch.tensor([[0.3, 0.0]] * 4),
      command=torch.tensor([[0.3, 0.0, 0.0]] * 4),
      target_yaw_rate=torch.tensor([0.0, 0.0, 0.0, 0.40]),
      rc_active=torch.zeros(4, dtype=torch.bool),
    )
    env = types.SimpleNamespace(
      scene={"robot": robot, "feet_ground_contact": sensor},
      command_manager=types.SimpleNamespace(get_term=lambda _name: term),
      extras={"log": {}},
    )
    asset_cfg = SceneEntityCfg("robot", body_names=FEET, preserve_order=True)
    asset_cfg.body_ids = [0, 1]

    yaw_cost = straight_foot_yaw_penalty(env, asset_cfg=asset_cfg)
    self.assertAlmostEqual(yaw_cost[0].item(), 0.0, places=6)
    self.assertGreater(yaw_cost[1].item(), 0.8)
    # Env 2 has identical 16 deg deviation in swing -> exactly half of Env 1 stance cost!
    self.assertAlmostEqual(yaw_cost[2].item(), 0.5 * yaw_cost[1].item(), places=5)
    self.assertAlmostEqual(yaw_cost[3].item(), 0.0, places=6)
    self.assertIn("Settle/straight_foot_yaw_deg", env.extras["log"])

    slip_cost = foot_contact_yaw_slip(env, asset_cfg=asset_cfg)
    # Env 1: left is spinning AND in stance -> (1.05 - 0.05)^2 = 1.0
    # Env 2: left is spinning BUT in swing -> 0.0 (proves reversed primary order handled!)
    self.assertAlmostEqual(slip_cost[1].item(), 1.0, places=5)
    self.assertAlmostEqual(slip_cost[2].item(), 0.0, places=6)

  def test_warm_start_critic_44_to_47_zero_pad_is_exact(self):
    from rsl_rl.modules import EmpiricalNormalization

    torch.manual_seed(53)
    obs_dim = sum(DEFAULT_ACTOR_TERM_DIMS) * 10
    old_critic_dim = 645  # 3 * 215 (44-dim command)
    new_critic_dim = 654  # 3 * 218 (47-dim command)
    act_dim = 21

    v7_policy = SettleActorCritic(
      obs_dim,
      old_critic_dim,
      act_dim,
      stage="teacher",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="tcn",
      adapt_term_dims=DEFAULT_ACTOR_TERM_DIMS,
      adapt_history_length=10,
      use_phys_head=True,
    )
    v7_norm = EmpiricalNormalization(shape=[old_critic_dim], until=1e8)
    v7_norm.update(torch.randn(16, old_critic_dim))
    v7_norm.eval()

    v8_policy = SettleActorCritic(
      obs_dim,
      new_critic_dim,
      act_dim,
      stage="teacher",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="tcn",
      adapt_term_dims=DEFAULT_ACTOR_TERM_DIMS,
      adapt_history_length=10,
      use_phys_head=True,
    )
    v8_norm = EmpiricalNormalization(shape=[new_critic_dim], until=1e8)
    v8_norm.eval()

    fake_runner = types.SimpleNamespace(
      stage="teacher",
      alg=SettlePPO(v8_policy, device="cpu"),
      _actor_layout=(DEFAULT_ACTOR_TERM_DIMS, 10),
    )
    # Strip adapt_ema to also test loading a pre-EMA v7 checkpoint.
    v7_sd = {k: v for k, v in v7_policy.state_dict().items() if not k.startswith("adapt_ema.")}
    SettleRunner._load_policy_weights(
      fake_runner, v7_sd, {"settle_stage": "teacher"}, stage_transfer=True
    )
    expanded_norm_sd = _expand_normalizer_state(v7_norm.state_dict(), new_critic_dim)
    assert expanded_norm_sd is not None
    v8_norm.load_state_dict(expanded_norm_sd)

    remap = _build_critic_column_remap(old_critic_dim, new_critic_dim)
    assert remap is not None
    old_idx, new_idx = remap
    old_c = torch.randn(5, old_critic_dim)
    new_c = torch.zeros(5, new_critic_dim)
    new_c[:, new_idx] = old_c[:, old_idx]
    with torch.no_grad():
      torch.testing.assert_close(
        v8_policy.teacher_latent(v8_norm(new_c)),
        v7_policy.teacher_latent(v7_norm(old_c)),
        atol=1e-5,
        rtol=1e-5,
      )
      torch.testing.assert_close(
        v8_policy.evaluate(v8_norm(new_c)),
        v7_policy.evaluate(v7_norm(old_c)),
        atol=1e-5,
        rtol=1e-5,
      )

  def test_adapt_carries_amp_state_to_finetune(self):
    import tempfile
    from pathlib import Path
    from rsl_rl.modules import Discriminator, EmpiricalNormalization
    from rsl_rl.utils import Normalizer

    obs_dim, critic_dim, act_dim = 24, 32, 6
    amp_dim = 10
    teacher_pol = SettleActorCritic(
      obs_dim, critic_dim, act_dim, stage="teacher", actor_hidden_dims=(16,), critic_hidden_dims=(16,)
    )
    discr = Discriminator(amp_dim * 2, 1.0, [16], "cpu", 0.55)
    amp_norm = Normalizer(amp_dim)
    amp_norm.update(torch.randn(8, amp_dim).numpy())

    def make_fake_runner(stage: str, pol: SettleActorCritic, d=None, an=None):
      alg = SettlePPO(pol, discriminator=d, amp_normalizer=an, device="cpu")
      return types.SimpleNamespace(
        stage=stage,
        alg=alg,
        device="cpu",
        empirical_normalization=True,
        obs_normalizer=EmpiricalNormalization(shape=[obs_dim], until=1e8),
        privileged_obs_normalizer=EmpiricalNormalization(shape=[critic_dim], until=1e8),
        current_learning_iteration=10,
        _actor_layout=None,
        _carried_amp_state=None,
        _load_policy_weights=lambda msd, infos, stage_transfer: SettleRunner._load_policy_weights(
          types.SimpleNamespace(stage=stage, alg=alg, _actor_layout=None),
          msd,
          infos,
          stage_transfer=stage_transfer,
        ),
      )

    with tempfile.TemporaryDirectory() as tmp:
      t_ckpt = str(Path(tmp) / "teacher.pt")
      a_ckpt = str(Path(tmp) / "adapt.pt")
      t_runner = make_fake_runner("teacher", teacher_pol, d=discr, an=amp_norm)
      SettleRunner.save(t_runner, t_ckpt)

      adapt_pol = SettleActorCritic(
        obs_dim, critic_dim, act_dim, stage="adapt", actor_hidden_dims=(16,), critic_hidden_dims=(16,)
      )
      a_runner = make_fake_runner("adapt", adapt_pol, d=None, an=None)
      SettleRunner.load(a_runner, t_ckpt, load_optimizer=False, stage_transfer=True)
      self.assertIsNotNone(a_runner._carried_amp_state)
      SettleRunner.save(a_runner, a_ckpt)

      ft_pol = SettleActorCritic(
        obs_dim, critic_dim, act_dim, stage="finetune", actor_hidden_dims=(16,), critic_hidden_dims=(16,)
      )
      ft_discr = Discriminator(amp_dim * 2, 1.0, [16], "cpu", 0.55)
      ft_norm = Normalizer(amp_dim)
      ft_runner = make_fake_runner("finetune", ft_pol, d=ft_discr, an=ft_norm)
      SettleRunner.load(ft_runner, a_ckpt, load_optimizer=False, stage_transfer=True)
      torch.testing.assert_close(
        ft_discr.amp_linear.weight, discr.amp_linear.weight
      )
      torch.testing.assert_close(
        torch.as_tensor(ft_runner.alg.amp_normalizer.mean),
        torch.as_tensor(amp_norm.mean),
      )

  def test_legacy_mlp_checkpoint_spec_and_stage_transfer(self):
    obs_dim = sum(DEFAULT_ACTOR_TERM_DIMS) * 10
    critic_dim = 40
    act_dim = 6
    legacy_teacher = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="teacher",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="mlp",
      use_phys_head=False,
    )
    legacy_sd = legacy_teacher.state_dict()
    enc_type, term_dims, hist_len, hidden_dims, has_phys = (
      _detect_checkpoint_adapt_spec(legacy_sd, {"settle_stage": "teacher"}, obs_dim, None)
    )
    self.assertEqual(enc_type, "mlp")
    self.assertIsNone(term_dims)
    self.assertEqual(hist_len, 1)
    self.assertEqual(hidden_dims, (256, 128))
    self.assertFalse(has_phys)

    tcn_student = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="adapt",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="tcn",
      adapt_term_dims=DEFAULT_ACTOR_TERM_DIMS,
      adapt_history_length=10,
      use_phys_head=True,
    )
    tcn_sd = tcn_student.state_dict()
    enc_type2, term_dims2, hist_len2, _, has_phys2 = _detect_checkpoint_adapt_spec(
      tcn_sd,
      {
        "settle_stage": "adapt",
        "adapt_term_dims": list(DEFAULT_ACTOR_TERM_DIMS),
        "adapt_history_length": 10,
      },
      obs_dim,
      None,
    )
    self.assertEqual(enc_type2, "tcn")
    self.assertEqual(term_dims2, DEFAULT_ACTOR_TERM_DIMS)
    self.assertEqual(hist_len2, 10)
    self.assertTrue(has_phys2)

    # Verify SettleRunner._load_policy_weights transfers legacy MLP teacher -> TCN adapt
    # cleanly while preserving exact teacher actor/critic/teacher_encoder weights, AND
    # auto-rebuilds legacy MLP layout during stage_transfer=False playback loading.
    adapt_alg = SettlePPO(tcn_student, device="cpu")
    fake_adapt_runner = types.SimpleNamespace(
      stage="adapt",
      alg=adapt_alg,
      _actor_layout=(DEFAULT_ACTOR_TERM_DIMS, 10),
    )
    SettleRunner._load_policy_weights(
      fake_adapt_runner, legacy_sd, {"settle_stage": "teacher"}, stage_transfer=True
    )
    self.assertIsInstance(tcn_student.adapt_encoder, TemporalAdaptEncoder)
    self.assertIsNotNone(tcn_student.phys_head)
    torch.testing.assert_close(
      tcn_student.actor[0].weight, legacy_teacher.actor[0].weight
    )
    torch.testing.assert_close(
      tcn_student.teacher_encoder[0][0].weight,
      legacy_teacher.teacher_encoder[0][0].weight,
    )

    # Playback / resume of legacy MLP adapt checkpoint into default TCN runner:
    legacy_adapt = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="adapt",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="mlp",
      use_phys_head=False,
    )
    play_policy = SettleActorCritic(
      obs_dim,
      critic_dim,
      act_dim,
      stage="adapt",
      actor_hidden_dims=(32,),
      critic_hidden_dims=(32,),
      adapt_encoder_type="tcn",
      adapt_term_dims=DEFAULT_ACTOR_TERM_DIMS,
      adapt_history_length=10,
      use_phys_head=True,
    )
    fake_play_runner = types.SimpleNamespace(
      stage="adapt",
      alg=SettlePPO(play_policy, device="cpu"),
      _actor_layout=(DEFAULT_ACTOR_TERM_DIMS, 10),
    )
    SettleRunner._load_policy_weights(
      fake_play_runner,
      legacy_adapt.state_dict(),
      {"settle_stage": "adapt"},
      stage_transfer=False,
    )
    self.assertEqual(play_policy.adapt_encoder_type, "mlp")
    self.assertIsNone(play_policy.phys_head)
    torch.testing.assert_close(
      play_policy.adapt_encoder[0][0].weight,
      legacy_adapt.adapt_encoder[0][0].weight,
    )


if __name__ == "__main__":
  unittest.main()
