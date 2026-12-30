"""Synthetic contact traces in policy and physics time for PT2 SETTLE."""

import unittest

import torch

from src.tasks.settle.gait import BackwardLanding


class TestBackwardLanding(unittest.TestCase):
  def setUp(self):
    self.state = BackwardLanding(2, "cpu", 0.0025, 8)
    self.force = torch.zeros(2, 2, 8)
    self.height = torch.zeros(2, 2)
    self.phase = torch.tensor([0.25, 0.75])
    self.back = torch.tensor([True, True])
    self.logs = {}

  def step(self):
    return self.state.update(self.force, 200.0, self.height, self.phase, self.back, self.logs)

  def swing(self):
    for _ in range(5):
      self.step()

  def test_gate_and_forward_identity(self):
    self.back[1] = False
    gate, _, _ = self.step()
    torch.testing.assert_close(gate, torch.tensor([[1., 0.], [1., 1.]]))
    self.swing()
    self.force[1] = 1500
    _, _, impact = self.step()
    self.assertEqual(impact[1], 0)
    self.force.zero_()
    self.height.fill_(0.015)
    for _ in range(4):
      gate, rebound, _ = self.step()
      self.assertTrue((gate[1] == 1).all())
      self.assertEqual(rebound[1], 0)

  def test_impact_reads_oldest_substep_and_charges_peak_once(self):
    self.swing()
    self.force[0, 0, -1] = -900
    self.force[1, 1, 0] = 700
    gate, _, cost = self.step()
    torch.testing.assert_close(cost, torch.tensor([1., 0.]))
    self.assertEqual(gate.sum(), 0)
    self.force[0, 0, 0] = 1000
    _, _, extra = self.step()
    self.assertAlmostEqual(float(cost[0] + extra[0]), 2.25)
    self.assertEqual(self.step()[2].sum(), 0)

  def test_rebound_debounce_window_and_partial_reset(self):
    self.swing()
    self.force[:, 0, 0] = 800
    self.step()
    self.state.reset(torch.tensor([1]))
    self.height[:, 0] = 0.015
    self.force.zero_()
    self.assertEqual(self.step()[1].sum(), 0)  # 20 ms
    torch.testing.assert_close(self.step()[1], torch.tensor([1., 0.]))
    self.assertEqual(self.logs["Backward/rebounds_left"], 1)
    self.step()
    self.assertEqual(self.logs["Backward/rebounds_left"], 0)
    for _ in range(8):
      gate, cost, _ = self.step()
    self.assertEqual(gate[0, 0], 1)
    self.assertEqual(cost.sum(), 0)

  def test_short_swing_and_contact_chatter(self):
    for _ in range(4):
      self.step()
    self.force.fill_(1400)
    self.assertEqual(self.step()[2].sum(), 0)
    self.force.zero_()
    self.swing()
    self.force[:, 1, 4] = 250
    self.step()
    self.force.zero_()
    self.height.fill_(0.002)
    self.assertEqual(self.step()[1].sum(), 0)
    self.force[:, 1, :] = 900  # same foot returns within the lockout
    self.assertEqual(self.step()[2].sum(), 0)

  def test_clock_free_phase_none_gates_only_recent_touchdown(self):
    self.phase = None
    gate, _, _ = self.step()
    torch.testing.assert_close(gate, torch.ones(2, 2))
    self.swing()
    self.force[0, 0, 0] = 800
    gate, _, _ = self.step()
    # Landed left foot on env 0 is locked out (0), opposite foot & env 1 stay open (1).
    torch.testing.assert_close(gate, torch.tensor([[0.0, 1.0], [1.0, 1.0]]))

  def test_light_toe_graze_below_ten_percent_bw_does_not_lock_swing(self):
    self.phase = None
    self.swing()
    # 10 N is < 10% of 200 N body weight -> should not falsely lock out swing clearance.
    self.force[0, 0, 0] = 10.0
    gate, rebound, _ = self.step()
    torch.testing.assert_close(gate, torch.ones(2, 2))
    self.assertEqual(rebound.sum().item(), 0.0)
