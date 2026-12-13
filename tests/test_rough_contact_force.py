"""Check impact costs with actual CPU tensors, without a simulator runtime."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rough_rewards", ROOT / "src/tasks/amp_loco/config/pt2_gait_rough/rewards.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RoughContactForceTest(unittest.TestCase):
    def make_env(self, forces):
        count = forces.shape[0]
        return NS(
            scene={
                "feet": NS(data=NS(force_history=forces, force=forces[:, :, -1])),
                "robot": NS(indexing=NS(body_ids=torch.tensor([1, 3]))),
            },
            # Robot mass is 10 kg, unrelated bodies must not affect the threshold.
            sim=NS(model=NS(body_mass=torch.tensor([[100., 4., 100., 6.]] * count))),
            cfg=NS(sim=NS(mujoco=NS(gravity=(0., 0., -10.)))),
            extras={},
            _delay_reward_mask=torch.zeros(count, dtype=torch.bool),
        )

    def cost(self, env):
        return MODULE.feet_contact_force_excess(
            env, "feet", NS(name="robot"), max_force_ratio=1.5,
        )

    def test_normal_support_threshold_and_no_contact_cost_zero(self):
        forces = torch.zeros(4, 2, 8, 3)
        forces[0, :, :, 2] = 50.  # Static double support.
        forces[1, 0, :, 2] = 100.  # Single support of entire weight.
        forces[2, 0, :, 2] = 150.  # Exactly at threshold.
        self.assertFalse(self.cost(self.make_env(forces)).any())

    def test_short_peak_both_feet_and_vector_magnitude(self):
        forces = torch.zeros(3, 2, 8, 3)
        forces[0, 0, 1, 2] = 250.  # Earlier substep, final sample is zero.
        forces[1, :, 3, 2] = 200.  # Sum squared excess across both feet.
        forces[2, 0, 2] = torch.tensor([120., 0., 160.])  # Magnitude 200 N.
        env = self.make_env(forces)
        torch.testing.assert_close(self.cost(env), torch.tensor([1., 0.5, 0.25]))
        log = env.extras["log"]
        self.assertAlmostEqual(log["Metrics/contact_force/peak_per_foot_n"].item(), 650 / 3, places=4)
        self.assertEqual(log["Metrics/contact_force/over_threshold_fraction"].item(), 1.)

    def test_mass_randomization_scales_threshold_per_environment(self):
        forces = torch.zeros(2, 2, 8, 3)
        forces[:, 0, 0, 2] = 250.
        env = self.make_env(forces)
        env.sim.model.body_mass[1, [1, 3]] *= 2
        torch.testing.assert_close(self.cost(env), torch.tensor([1., 0.]))

    def test_recovery_mask_and_contact_reward_resumption(self):
        forces = torch.zeros(3, 2, 8, 3)
        forces[:, 0, 0, 2] = 250.
        env = self.make_env(forces)
        env._delay_reward_mask[:] = torch.tensor([True, True, False])
        torch.testing.assert_close(self.cost(env), torch.tensor([0., 0., 1.]))
        env._delay_reward_mask.zero_()
        torch.testing.assert_close(self.cost(env), torch.ones(3))
        env._delay_reward_mask[:] = True
        self.assertFalse(self.cost(env).any())
        for value in env.extras["log"].values():
            self.assertTrue(torch.isfinite(value))

    def test_current_force_fallback_when_history_unavailable(self):
        forces = torch.zeros(1, 2, 8, 3)
        forces[0, 0, -1, 2] = 250.
        env = self.make_env(forces)
        env.scene["feet"].data.force_history = None
        torch.testing.assert_close(self.cost(env), torch.ones(1))


if __name__ == "__main__":
    unittest.main()
