"""SETTLE landing events, compliant arms and temporal AMP augmentation."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.assets.robots.pt2.pt2_constants import PT2_JOINT_NAMES
from src.tasks.settle.amp import SettleAMPLoader, mirror_amp_frames
from src.tasks.settle.command import SettleCommandCfg, follow_pull_yaw_rate
from src.tasks.settle.env_cfg import PT2_LOWER_AMP_BODY_NAMES, pt2_settle_env_cfg
from src.tasks.settle.gait import (
  PT2_STD_TURNING,
  PT2_STD_WALKING,
  StepQuality,
  clock_free_gait_terms,
  step_metrics,
  variable_posture_reward,
  yaw_turn_progress,
)
from src.tasks.settle.mdp import ankle_roll_l2, arm_joint_vel_l2, base_orientation_l2
from src.tasks.settle.rl import pt2_settle_ppo_cfg


class TestStepQuality(unittest.TestCase):
  def setUp(self):
    n = 3
    self.ankles = torch.zeros(n, 2, 3)
    self.term = SimpleNamespace(
      mask=torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]], dtype=torch.bool),
      body_velocity=torch.tensor([[0.3, 0.0]] * n),
      command=torch.tensor([[0.3, 0.0, 0.0]] * n),
      target_yaw_rate=torch.zeros(n),
      rc_active=torch.zeros(n, dtype=torch.bool),
      backward_mode=torch.zeros(n, dtype=torch.bool),
      follow_force=torch.ones(n, 2),
      robot=SimpleNamespace(data=SimpleNamespace(body_link_pos_w=self.ankles)),
    )
    self.swing = SimpleNamespace(
      landing_terms=lambda env: None,
      feet=SimpleNamespace(body_ids=[0, 1]),
      first_contact=torch.zeros(n, 2, dtype=torch.bool),
      last_air_time=torch.full((n, 2), 0.24),
      peaks_at_step=torch.full((n, 2), 0.045),
    )
    self.env = SimpleNamespace(
      command_manager=SimpleNamespace(get_term=lambda name: self.term),
      reward_manager=SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(func=self.swing)
      ),
      step_dt=0.02,
      num_envs=n,
      device="cpu",
      extras={},
    )
    cfg = pt2_settle_env_cfg().rewards["step_quality"]
    self.quality = StepQuality(cfg, self.env)
    self.params = cfg.params

  def tick(self, foot=None, height=0.045, length=0.15, air=0.24):
    self.swing.first_contact.zero_()
    if foot is not None:
      self.swing.first_contact[:, foot] = True
      self.swing.peaks_at_step[:, foot] = torch.as_tensor(height)
      self.swing.last_air_time[:, foot] = torch.as_tensor(air)
      self.ankles[:, foot, 0] = self.ankles[:, 1 - foot, 0] + torch.as_tensor(length)
    return self.quality(self.env, **self.params) * self.env.step_dt

  def settle(self):
    for _ in range(25):
      self.tick()

  def test_equal_steps_cost_nothing_but_symmetric_shuffling_costs_each_foot(self):
    self.settle()
    for side in (0, 1, 0):
      self.assertTrue((self.tick(side) == 0).all())
    self.tick(1, height=0.015)
    torch.testing.assert_close(self.tick(0, height=0.015), torch.full((3,), 0.1))
    self.assertTrue((self.tick() == 0).all())

  def test_gaps_are_independent_and_metrics_use_event_counts(self):
    self.settle()
    self.tick(0)
    first = self.env.extras["settle_steps"]
    cost = self.tick(
      1, height=[0.073, 0.045, 0.045], length=[0.15, 0.26, 0.15], air=[0.24, 0.24, 0.41]
    )
    torch.testing.assert_close(cost, torch.tensor([0.06, 0.08, 0.03]))
    stats = step_metrics(first + self.env.extras["settle_steps"])
    self.assertAlmostEqual(stats["Steps/left_pull/peak_gap_mm"], 28, places=4)
    self.assertAlmostEqual(stats["Steps/right_pull/length_gap_mm"], 110, places=4)
    self.assertAlmostEqual(stats["Steps/both_pull/air_gap_ms"], 170, places=4)
    self.assertEqual(stats["Steps/right_pull/touchdowns"], 2)

  def test_signed_distance_follows_world_pull_direction(self):
    self.term.body_velocity[:] = torch.tensor([0.0, 0.3])
    self.settle()
    self.ankles[:, 0, 1] = 0.15
    self.tick(0)
    self.ankles[:, 1, 1] = 0.30
    self.assertTrue((self.tick(1, length=0.45) == 0).all())
    # Landing behind the support ankle is different from a positive step.
    self.assertTrue((self.tick(0) > 0).all())

  def test_chatter_repeat_and_partial_reset(self):
    self.settle()
    self.tick(0)
    self.assertTrue((self.tick(0, height=0.001, air=0.02) == 0).all())
    self.assertTrue((self.tick(1) == 0).all())
    self.quality.reset(torch.tensor([0]))
    cost = self.tick(1)
    self.assertEqual(cost[0], 0)
    self.assertTrue((cost[1:] > 0).all())

  def test_turn_release_and_hand_change_break_pairs(self):
    self.assertTrue((self.tick(0, height=0.01) == 0).all())
    self.settle()
    self.tick(0)
    self.term.rc_active[0] = True
    self.term.follow_force[1] = 0
    self.term.mask[2, 1] = False
    self.assertTrue((self.tick(1, height=0.01) == 0).all())
    self.term.rc_active.zero_()
    self.term.follow_force.fill_(1)
    self.settle()
    self.assertTrue((self.tick(0, length=0.25) == 0).all())
    self.term.target_yaw_rate[0] = 0.60
    self.term.backward_mode[1] = True
    self.term.command[2, 0] = 0.0
    self.assertTrue((self.tick(1, height=0.01) == 0).all())

  def test_backward_step_quality_enforces_lift_alternation_and_logs_group(self):
    self.term.body_velocity[:] = torch.tensor([-0.3, 0.0])
    self.term.command[:] = torch.tensor([-0.3, 0.0, 0.0])
    self.term.backward_mode[:] = True
    self.settle()
    # Clean alternating backward steps (+0.15 m along -X, 45 mm peak) cost 0.
    self.ankles[:, 0, 0] = -0.15
    self.ankles[:, 1, 0] = 0.0
    self.assertTrue((self.tick(0, height=0.045, length=-0.15) == 0).all())
    first = self.env.extras["settle_steps"]
    self.assertTrue((self.tick(1, height=0.045, length=-0.15) == 0).all())
    stats = step_metrics(first + self.env.extras["settle_steps"])
    self.assertEqual(stats["Steps/backward_pull/pairs"], 3.0)
    self.assertEqual(stats["Steps/backward_pull/touchdowns"], 6.0)
    # Stuck-phase limping: right foot repeats in front (+X, negative travel length) with low 10 mm lift.
    self.assertTrue((self.tick(1, height=0.010, length=0.15) > 0.3).all())

  def test_long_single_stride_and_single_arm_yaw_gate(self):
    self.settle()
    # Mild eccentric single-arm yaw rate (0.35 rad/s) stays inside the gate.
    self.term.target_yaw_rate.fill_(0.35)
    self.assertTrue((self.tick(0, length=0.28) == 0).all())
    # Oversized forward lunge (>0.30 m) is penalized even on a single landing.
    cost = self.tick(1, length=0.42)
    self.assertTrue((cost > 0.25).all())

  def test_follow_pull_yaw_deadband_and_cfg_weights(self):
    cfg = SettleCommandCfg()
    angles = torch.tensor(
      [math.radians(a) for a in (-45.0, -12.0, -5.0, 0.0, 10.0, 12.0, 42.0)]
    )
    wz = follow_pull_yaw_rate(
      angles,
      gain=cfg.heading_turn_gain,
      deadband_rad=math.radians(cfg.heading_turn_deadband_deg),
      max_rate=cfg.max_turn_yaw_rate,
    )
    torch.testing.assert_close(wz[1:6], torch.zeros(5))
    self.assertLess(wz[0].item(), -0.4)
    self.assertAlmostEqual(
      wz[6].item(), cfg.heading_turn_gain * math.radians(30.0), places=5
    )
    env_cfg = pt2_settle_env_cfg()
    self.assertAlmostEqual(env_cfg.rewards["swing_clearance"].weight, 5.5)
    self.assertAlmostEqual(env_cfg.rewards["swing_clearance"].params["max_height_m"], 0.068)
    self.assertAlmostEqual(env_cfg.rewards["step_quality"].weight, -8.0)
    self.assertAlmostEqual(PT2_STD_WALKING[r".*waist_yaw.*"], 0.22)
    self.assertAlmostEqual(PT2_STD_WALKING[r".*hip_yaw.*"], 0.12)
    self.assertAlmostEqual(PT2_STD_TURNING[r".*waist_yaw.*"], 0.32)
    self.assertAlmostEqual(PT2_STD_TURNING[r".*hip_yaw.*"], 0.28)
    self.assertAlmostEqual(cfg.turn_stepping_radius, 0.25)

    # Turn-aware posture reward stays tight on straight walking and relaxes on turning.
    q_err = torch.tensor([[0.25], [0.25]])
    r_turn = variable_posture_reward(
      q_err,
      torch.zeros_like(q_err),
      torch.tensor([0.30, 0.30]),
      torch.tensor([[0.05]]),
      torch.tensor([[0.12]]),
      std_turning=torch.tensor([[0.28]]),
      target_yaw_rate=torch.tensor([0.0, 0.40]),
    )
    self.assertLess(r_turn[0].item(), r_turn[1].item())

    # Verify yaw_turn_progress peaks at 1.0..1.25x and decays strongly on 2-3x overspeed.
    tgt = torch.tensor([0.50, 0.50, 0.50, 0.50, -0.50])
    act = torch.tensor([0.00, 0.50, 0.625, 1.50, -1.50])
    prog = yaw_turn_progress(act, tgt)
    self.assertAlmostEqual(prog[0].item(), 0.0, places=5)
    self.assertAlmostEqual(prog[1].item(), 1.0, places=5)
    self.assertAlmostEqual(prog[2].item(), 1.0, places=5)
    self.assertLess(prog[3].item(), 0.05)
    self.assertLess(prog[4].item(), 0.05)

  def test_short_and_long_costs_survive_zero_air_bonus(self):
    air = torch.tensor([[0.06, 0.0], [0.24, 0.0], [0.44, 0.0]])
    reward, _, _ = clock_free_gait_terms(
      contact=torch.tensor([[True, False]] * 3),
      sole_speed=torch.zeros_like(air),
      first_contact=torch.tensor([[True, False]] * 3),
      last_air_time=air,
      last_contact_time=torch.zeros_like(air),
      active=torch.ones(3, dtype=torch.bool),
      progress=torch.ones(3),
      step_dt=0.02,
      single_support_weight=0.0,
      symmetry_weight=0.0,
      air_time_weight=0.0,
    )
    torch.testing.assert_close(reward * 0.02, torch.tensor([-0.15, 0.0, -0.35]))


class TestUpperBody(unittest.TestCase):
  def test_free_arm_damping_preserves_loaded_and_recovering_arms(self):
    velocity = torch.zeros(4, len(PT2_JOINT_NAMES))
    velocity[:, PT2_JOINT_NAMES.index("left_elbow_pitch_joint")] = 1
    velocity[:, PT2_JOINT_NAMES.index("right_elbow_pitch_joint")] = 2
    robot = SimpleNamespace(
      joint_names=PT2_JOINT_NAMES, data=SimpleNamespace(joint_vel=velocity)
    )
    term = SimpleNamespace(mask=torch.eye(4, dtype=torch.bool), offset=torch.zeros(4, 4, 3))
    term.offset[3, 0, 0] = 0.01
    env = SimpleNamespace(
      device="cpu",
      scene={"robot": robot},
      command_manager=SimpleNamespace(get_term=lambda name: term),
    )
    torch.testing.assert_close(arm_joint_vel_l2(env), torch.tensor([13.0, 7.0, 13.0, 5.0]))

  def test_roll_deadband_and_pitch(self):
    g = torch.tensor(
      [[0, math.sin(a), -math.cos(a)] for a in (0.04, 0.16, -0.16)]
      + [[math.sin(0.16), 0, -math.cos(0.16)]]
    )
    robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=g))
    cost = base_orientation_l2(SimpleNamespace(scene={"robot": robot}))
    extra = cost - g[:, :2].square().sum(-1)
    torch.testing.assert_close(extra, torch.tensor([0.0, 0.01, 0.01, 0.0]))

  def test_ankle_roll_l2_and_roll_damping_cfg(self):
    q_def = torch.zeros(2, len(PT2_JOINT_NAMES))
    q = torch.zeros_like(q_def)
    q[0, PT2_JOINT_NAMES.index("left_ankle_roll_joint")] = 0.10
    q[1, PT2_JOINT_NAMES.index("right_ankle_roll_joint")] = -0.20
    q[1, PT2_JOINT_NAMES.index("left_hip_pitch_joint")] = 0.50  # ignored
    robot = SimpleNamespace(
      joint_names=PT2_JOINT_NAMES,
      data=SimpleNamespace(joint_pos=q, default_joint_pos=q_def),
    )
    cost = ankle_roll_l2(SimpleNamespace(device="cpu", scene={"robot": robot}))
    torch.testing.assert_close(cost, torch.tensor([0.01, 0.04]))

    cfg = pt2_settle_env_cfg()
    self.assertAlmostEqual(cfg.rewards["base_roll"].weight, -5.0)
    self.assertAlmostEqual(cfg.rewards["base_roll_ang_vel"].weight, -0.30)
    self.assertAlmostEqual(cfg.rewards["body_ang_vel"].weight, -0.20)
    self.assertAlmostEqual(cfg.rewards["ankle_roll"].weight, -1.5)
    self.assertAlmostEqual(cfg.rewards["hip_roll_abduction"].weight, -6.0)
    self.assertAlmostEqual(cfg.rewards["flat_touchdown"].weight, -2.0)
    self.assertAlmostEqual(cfg.rewards["foot_distance"].weight, -22.0)
    self.assertAlmostEqual(cfg.rewards["foot_distance"].params["min_distance"], 0.17)
    self.assertAlmostEqual(
      cfg.rewards["foot_distance"].params["min_lateral_distance"], 0.19
    )
    self.assertAlmostEqual(
      cfg.rewards["foot_distance"].params["max_lateral_distance"], 0.25
    )
    self.assertAlmostEqual(cfg.rewards["straight_foot_yaw"].weight, -1.5)
    self.assertAlmostEqual(cfg.rewards["foot_contact_yaw_slip"].weight, -0.10)
    self.assertAlmostEqual(cfg.rewards["arm_tracking"].weight, 2.2)
    rl_cfg = pt2_settle_ppo_cfg("teacher")
    self.assertAlmostEqual(rl_cfg.amp_reward_coef, 0.45)
    self.assertAlmostEqual(rl_cfg.amp_task_reward_lerp, 0.70)


class TestSettleAMP(unittest.TestCase):
  def test_raw_mirror_signs_and_roundtrip(self):
    names = PT2_LOWER_AMP_BODY_NAMES
    x = torch.arange(105.0)[None, :]
    y = mirror_amp_frames(x, names)
    torch.testing.assert_close(mirror_amp_frames(y, names), x)
    torch.testing.assert_close(y[0, 3:6], torch.tensor([12.0, -13.0, 14.0]))
    torch.testing.assert_close(
      y[0, 27:33], torch.tensor([45.0, -46.0, -47.0, 48.0, 49.0, -50.0])
    )
    torch.testing.assert_close(y[0, 66:69], torch.tensor([75.0, -76.0, 77.0]))
    torch.testing.assert_close(y[0, 87:90], torch.tensor([-96.0, 97.0, -98.0]))

  def test_clip_uniform_sampling_and_consistent_transition_reflection(self):
    with tempfile.TemporaryDirectory() as root:
      for i, n in enumerate((2, 10)):
        v = np.zeros((n, 1, 3))
        v[:, 0, 0] = 100 * i + np.arange(n)
        v[:, 0, 1] = 1
        np.savez(
          Path(root) / f"{i}.npz",
          fps=50,
          joint_pos=v,
          joint_vel=v,
          body_pos_w=v * 0,
          body_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1, 1)),
          body_lin_vel_w=v,
          body_ang_vel_w=v,
        )
      loader = SettleAMPLoader(
        motion_file=root,
        body_names=("base",),
        anchor_name="base",
        all_body_names=("base",),
        device="cpu",
      )
    with torch.random.fork_rng(devices=[]):
      torch.manual_seed(10)
      x, y = next(loader.feed_forward_generator(1, 4096))
    torch.testing.assert_close(y[:, 9], x[:, 9] + 1)
    torch.testing.assert_close(y[:, 10], x[:, 10])
    for mask in (x[:, 9] >= 100, x[:, 10] < 0):
      self.assertAlmostEqual(mask.float().mean().item(), 0.5, delta=0.04)
