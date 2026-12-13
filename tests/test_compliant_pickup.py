"""Run the actual pickup force and lifecycle on CPU without a MuJoCo runtime."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_nodes(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    module = ast.Module(body=[ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0,
    ), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


class CompliantPickupTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.namespace = {"torch": torch, "math": math}
        load_nodes(ROOT / "src/tasks/amp_loco/mdp/events.py",
                   {"apply_vertical_lift"}, self.namespace)
        load_nodes(ROOT / "src/tasks/amp_loco/config/pt2_gait_rough/pickup.py",
                   {"apply_compliant_pickup", "push_outside_pickup",
                    "pickup_joint_position_error"}, self.namespace)
        count = 100
        self.fallen = torch.zeros(count, dtype=torch.bool)
        fall_term = NS(func=lambda env: self.fallen.clone(), params={})
        self.robot = NS(
            data=NS(root_link_pos_w=torch.tensor([[0., 0., 0.417]] * count),
                    root_link_lin_vel_w=torch.zeros(count, 3)),
            indexing=NS(body_ids=torch.tensor([1, 3])),
            write_external_wrench_to_sim=Mock(),
        )
        self.feet = NS(found=torch.zeros(count, 2, 1, dtype=torch.bool),
                       current_contact_time=torch.zeros(count, 2))
        fixed = torch.zeros(count, dtype=torch.bool)
        fixed[:5] = True
        self.env = NS(
            num_envs=count, device="cpu", step_dt=0.02, extras={},
            cfg=NS(terminations={"bad_orientation": fall_term, "bad_base_height": fall_term},
                   sim=NS(mujoco=NS(gravity=(0., 0., -9.81)))),
            sim=NS(model=NS(body_mass=torch.tensor([[100., 8., 100., 12.]] * count))),
            scene={"robot": self.robot, "feet_ground_contact": NS(data=self.feet)},
            termination_manager=NS(_delay_env_mask=fixed,
                                   _delay_counters=torch.zeros(count, dtype=torch.long),
                                   _runtime_delay_env_mask=torch.zeros(count, dtype=torch.bool)),
        )
        self.cfg = NS(params={
            "asset_cfg": NS(name="robot", body_ids=[0]), "env_ratio": 0.05,
            "duration_s": (2., 3.5), "cooldown_s": (8., 16.),
            "lift_height_range_m": (0.25, 0.40),
        })
        self.lift = self.namespace["apply_compliant_pickup"](self.cfg, self.env)

    def trigger(self):
        self.lift._cooldown_remaining[:] = 0.
        self.lift(self.env, None)
        return self.lift._active.nonzero(as_tuple=False).flatten()

    def install_termination_manager(self):
        class BaseTerminationManager:
            def compute(manager):
                manager._terminated_buf = self.fallen.clone()
                manager._truncated_buf = torch.zeros_like(self.fallen)
                return manager._terminated_buf | manager._truncated_buf

            def get_term(manager, name):
                return self.fallen.clone()

        namespace = {"torch": torch, "TerminationManager": BaseTerminationManager}
        load_nodes(ROOT / "src/tasks/amp_loco/mdp/terminations.py",
                   {"DelayedTerminationManager"}, namespace)
        manager = object.__new__(namespace["DelayedTerminationManager"])
        manager.__dict__.update(vars(self.env.termination_manager))
        manager._env = self.env
        manager._max_delay_steps = 250
        manager._immediate_termination_terms = ()
        self.env.termination_manager = manager
        return manager

    def test_touchdown_restores_rewards_before_support_ends_in_current_step(self):
        manager = self.install_termination_manager()
        ids = self.trigger()
        self.robot.data.joint_pos = torch.ones(100, 2)
        self.robot.data.default_joint_pos = torch.zeros(100, 2)
        self.robot.data.joint_vel = torch.ones(100, 2)
        asset_cfg = NS(name="robot", joint_ids=slice(None))
        self.fallen[0] = True  # Preserve the separate fixed fallen window.

        reward_ns = {
            "torch": torch, "wraps": lambda func: lambda wrapped: wrapped,
            "PT2_JOINT_NAMES": ("left", "right"),
            "mdp": NS(joint_vel_l2=lambda env, cfg: env.scene[cfg.name].data.joint_vel.square().sum(-1)),
        }
        load_nodes(ROOT / "src/tasks/amp_loco/config/pt2_gait_rough/gait_base/env_cfgs.py",
                   {"_zero_reward_during_delay", "_recovery_state_masks",
                    "_recovery_joint_vel_l2"}, reward_ns)
        load_nodes(ROOT / "src/tasks/amp_loco/config/pt2_gait_rough/env_cfgs.py",
                   {"_scale_cost_during_recovery"}, reward_ns)
        ordinary_reward = reward_ns["_zero_reward_during_delay"](
            lambda env: torch.ones(env.num_envs)
        )
        self.feet.found[ids[1], 0] = True  # Single-foot contact stays quiet.
        self.feet.found[ids[2]] = True     # Both feet restore normal rewards.
        # Do not call the lift step event: termination must read fresh contacts.
        manager.compute()
        self.assertTrue(self.lift._active[ids].all())
        self.assertTrue((self.lift.elapsed[ids] < self.lift.duration[ids]).all())
        self.assertTrue(manager._runtime_delay_env_mask[ids[2]])
        self.assertEqual(self.env.extras["delay_reward_mask"][ids[:3]].tolist(),
                         [True, True, False])
        self.assertEqual(ordinary_reward(self.env)[ids[:3]].tolist(), [0., 0., 1.])
        self.assertEqual(self.namespace["pickup_joint_position_error"](
            self.env, asset_cfg)[ids[:3]].tolist(), [1., 1., 0.])
        self.assertEqual(reward_ns["_recovery_joint_vel_l2"](
            self.env, asset_cfg)[ids[:3]].tolist(), [2., 2., 0.])
        scaled = reward_ns["_scale_cost_during_recovery"](
            self.env, cost_func=lambda env: torch.ones(env.num_envs), multiplier=2.,
        )
        self.assertEqual(scaled[ids[:3]].tolist(), [2., 2., 1.])
        self.assertTrue(self.env._delay_reward_mask[0])
        self.assertEqual(ordinary_reward(self.env)[0].item(), 0.)
        self.assertFalse(self.feet.current_contact_time.any())

        # Losing support during the same pickup re-enables quiet rewards.
        self.feet.found[ids[2], 1] = False
        manager.compute()
        self.assertTrue(self.env._delay_reward_mask[ids[2]])
        self.assertEqual(ordinary_reward(self.env)[ids[2]].item(), 0.)

    def test_contact_filter_preserves_other_tasks_runtime_reward_behavior(self):
        manager = self.install_termination_manager()
        ids = self.trigger()
        self.feet.found[ids] = True
        manager.compute()
        self.assertFalse(self.env._delay_reward_mask[ids].any())
        del manager._runtime_delay_reward_mask_fn
        manager.compute()
        self.assertTrue(self.env._delay_reward_mask[ids].all())

    def test_fixed_five_percent_disjoint_and_preserved_across_reset(self):
        ids = self.trigger()
        self.assertEqual(len(ids), 5)
        selected = self.lift._selected.clone()
        self.assertFalse((selected & self.env.termination_manager._delay_env_mask).any())
        self.lift.reset()
        self.assertTrue(torch.equal(self.lift._selected, selected))
        self.assertFalse(self.lift._active.any())
        self.assertTrue(torch.equal(self.trigger(), ids))
        self.assertTrue(((self.lift.duration[ids] >= 2.) & (self.lift.duration[ids] <= 3.5)).all())
        self.assertTrue(((self.lift.lift_height[ids] >= 0.25) & (self.lift.lift_height[ids] <= 0.4)).all())

    def test_waits_for_stable_two_foot_contact_then_clears_support(self):
        ids = self.trigger()
        self.lift.elapsed[ids] = self.lift.duration[ids]
        self.lift(self.env, None)
        self.assertTrue(self.lift._active[ids].all())
        self.feet.found[ids, 0] = True
        self.feet.current_contact_time[ids] = 1.
        self.lift(self.env, None)
        self.assertTrue(self.lift._active[ids].all())
        self.feet.found[ids] = True
        self.feet.current_contact_time[ids] = 0.02
        self.lift(self.env, None)
        self.assertTrue(self.lift._active[ids].all())
        self.feet.current_contact_time[ids] = 0.04
        self.lift(self.env, None)
        self.assertFalse(self.lift._active.any())
        self.assertFalse(self.env.termination_manager._runtime_delay_env_mask.any())
        self.assertFalse(self.env.extras["delay_reward_mask"].any())
        force, torque = self.robot.write_external_wrench_to_sim.call_args.args
        self.assertFalse(force.any())
        self.assertFalse(torque.any())
        self.assertTrue((self.lift._cooldown_remaining[ids] >= 8.).all())

    def test_fallen_rows_never_start_and_active_falls_release_support(self):
        self.lift._select_envs(self.env)
        ids = self.lift._selected.nonzero(as_tuple=False).flatten()
        self.fallen[ids[0]] = True
        self.assertEqual(len(self.trigger()), 4)
        self.fallen[:] = True
        self.lift(self.env, None)
        self.assertFalse(self.lift._active.any())
        force, torque = self.robot.write_external_wrench_to_sim.call_args.args
        self.assertFalse(force.any())
        self.assertFalse(torque.any())

    def test_runtime_updates_preserve_other_fallen_windows_and_partial_reset(self):
        ids = self.trigger()
        self.env.termination_manager._delay_counters[0] = 3
        self.lift(self.env, None)
        self.assertTrue(self.env.extras["delay_reward_mask"][0])
        self.lift.reset(ids[:1])
        self.assertFalse(self.lift._active[ids[0]])
        self.assertTrue(self.lift._active[ids[1:]].all())
        self.assertTrue(self.env.extras["delay_reward_mask"][0])

    def test_support_matches_reference_during_raise_hold_lower_and_settle(self):
        ref_ns = {"torch": torch, "math": math}
        reference = ROOT / "抱起防摔/mjlab/tasks/velocity/mdp/pickup.py"
        if not reference.exists():
            reference = ROOT.parent / "抱起防摔/mjlab/tasks/velocity/mdp/pickup.py"
        if not reference.exists():
            self.skipTest("The original pickup source is not included in this checkout")
        load_nodes(reference, {"pickup_lift"}, ref_ns)
        ref = ref_ns["pickup_lift"](self.cfg, self.env)
        ids = self.trigger()
        # Different times in each row also cover batched sway broadcasting.
        self.lift.elapsed[ids] = torch.tensor([0., 0.2, 1., 2.9, 3.2])
        self.lift.duration[ids] = 3.
        for name in ("elapsed", "duration", "start_height", "lift_height",
                     "sway_frequency", "sway_phase", "sway_force", "sway_torque"):
            getattr(ref, name).copy_(getattr(self.lift, name))
        for selection in (ids[:1], ids[:2], ids):
            self.lift._write_support(self.env, selection)
            actual = self.robot.write_external_wrench_to_sim.call_args
            ref._write_support(self.env, selection)
            expected = self.robot.write_external_wrench_to_sim.call_args
            for value, target in zip(actual.args, expected.args):
                torch.testing.assert_close(value, target)
            torch.testing.assert_close(actual.kwargs["env_ids"], selection)
            self.assertEqual(actual.kwargs["body_ids"], [0])

    def test_support_compensates_only_robot_mass_and_limits_vertical_force(self):
        ids = self.trigger()
        self.lift.elapsed[ids] = 1.
        self.robot.data.root_link_pos_w[ids, 2] = (
            self.lift.start_height[ids] + self.lift.lift_height[ids]
        )
        self.lift._write_support(self.env, ids)
        force = self.robot.write_external_wrench_to_sim.call_args.args[0]
        torch.testing.assert_close(force[:, 0, 2], torch.full((len(ids),), 20 * 9.81))
        self.robot.data.root_link_pos_w[ids, 2] = -100.
        self.lift._write_support(self.env, ids)
        force = self.robot.write_external_wrench_to_sim.call_args.args[0]
        torch.testing.assert_close(force[:, 0, 2], torch.full((len(ids),), 20 * 2.2 * 9.81))

    def test_push_skips_only_active_pickups(self):
        ids = self.trigger()
        push = Mock()
        self.namespace["push_by_setting_velocity"] = push
        self.env.event_manager = NS(get_term_cfg=lambda name: NS(func=self.lift))
        self.namespace["push_outside_pickup"](self.env, None, {"x": (-1., 1.)})
        pushed = push.call_args.args[1]
        self.assertEqual(len(pushed), 95)
        self.assertFalse(torch.isin(pushed, ids).any())

    def test_joint_position_cost_uses_default_angles_and_only_pickup_rows(self):
        cost = self.namespace["pickup_joint_position_error"]
        data = NS(
            joint_pos=torch.tensor([[1.5, 100., 1.], [1.5, 100., 1.],
                                    [1.5, 100., 1.], [0.5, 100., -1.]]),
            default_joint_pos=torch.tensor([[0.5, 0., -1.]] * 4),
        )
        env = NS(
            scene={"robot": NS(data=data)},
            _delay_reward_mask=torch.tensor([False, True, True, True]),
            termination_manager=NS(
                _runtime_delay_env_mask=torch.tensor([False, False, True, True]),
            ),
        )
        asset_cfg = NS(name="robot", joint_ids=[0, 2])
        # Walking and fallen rows are masked. Lifted cost is mean(1^2, 2^2),
        # while the lifted row already at its nonzero default pose costs zero.
        torch.testing.assert_close(cost(env, asset_cfg), torch.tensor([0., 0., 2.5, 0.]))
        env._delay_reward_mask.zero_()
        self.assertFalse(cost(env, asset_cfg).any())


if __name__ == "__main__":
    unittest.main()
