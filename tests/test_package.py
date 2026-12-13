"""Package registration and per-task configuration isolation checks."""

import contextlib
import io
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from _mjlab_compat import patch_warp_context_for_mjlab

patch_warp_context_for_mjlab()

from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from src.tasks import TASK_IDS
from src.tasks.amp_loco.config.pt2_gait.env_cfgs import pt2_gait_env_cfg
from src.tasks.amp_loco.config.pt2_gait.rl_cfg import pt2_gait_ppo_runner_cfg
from src.tasks.amp_loco.config.pt2_gait_rough.env_cfgs import pt2_gait_rough_env_cfg
from src.tasks.amp_loco.config.pt2_gait_rough.rl_cfg import (
    pt2_gait_rough_ppo_runner_cfg,
)
from src.tasks.amp_loco.config.pt2_stair_v1.env_cfgs import pt2_stair_v1_env_cfg
from src.tasks.amp_loco.config.pt2_stair_v1.rl_cfg import (
    pt2_stair_v1_ppo_runner_cfg,
)
from src.tasks.amp_loco.config.pt2_up.env_cfgs import pt2_up_env_cfg
from src.tasks.amp_loco.config.pt2_up.rl_cfg import pt2_up_ppo_runner_cfg
from src.tasks.amp_loco.mdp.events import apply_vertical_lift


class ExtractedTaskPackageTest(unittest.TestCase):
    def test_only_requested_tasks_are_registered(self):
        self.assertEqual(
            TASK_IDS,
            ("PT2_gait", "PT2_gait_rough", "PT2_stair_v1", "PT2_up"),
        )

    def test_extracted_config_snapshots_do_not_import_sibling_task_configs(self):
        config_root = ROOT / "src/tasks/amp_loco/config"
        for task_name in ("PT2_gait", "PT2_gait_rough", "PT2_stair_v1"):
            task_directory = config_root / task_name.lower()
            for python_file in task_directory.rglob("*.py"):
                source = python_file.read_text(encoding="utf-8")
                self.assertNotIn(
                    "from src.tasks.amp_loco.config.pt2_gait.",
                    source,
                    str(python_file),
                )
                self.assertNotIn(
                    "from src.tasks.amp_loco.config.pt2_gait_rough.",
                    source,
                    str(python_file),
                )
                self.assertNotIn(
                    "from src.tasks.amp_loco.config.pt2_stair_v1.",
                    source,
                    str(python_file),
                )

    def test_registered_tasks_use_bundled_motion_data(self):
        expected_datasets = {
            "PT2_gait": "pt2_umr",
            "PT2_gait_rough": "pt2_umr",
            "PT2_stair_v1": "pt2_stairs",
            "PT2_up": "pt2_stand_lying",
        }
        for task_id, dataset_name in expected_datasets.items():
            with self.subTest(task_id=task_id):
                self.assertIn(task_id, list_tasks())
                env_cfg = load_env_cfg(task_id)
                runner_cfg = load_rl_cfg(task_id)
                dataset = Path(runner_cfg.amp_motion_files)
                self.assertEqual(dataset, ROOT / "src/assets/motions/pt2" / dataset_name)
                self.assertTrue(dataset.is_dir())
                self.assertTrue(tuple(dataset.glob("*.npz")))
                self.assertIsNotNone(load_runner_cls(task_id))
                self.assertIsNotNone(env_cfg.scene.entities["robot"])

    def test_robot_and_all_bundled_motions_are_valid(self):
        model_path = ROOT / "src/assets/robots/pt2/xmls/pt2.xml"
        model = mujoco.MjModel.from_xml_path(str(model_path))
        self.assertEqual(model.nu, 21)

        motion_root = ROOT / "src/assets/motions/pt2"
        for dataset_name in ("pt2_umr", "pt2_stairs", "pt2_stand_lying"):
            motion_files = sorted((motion_root / dataset_name).glob("*.npz"))
            self.assertTrue(motion_files)
            for motion_file in motion_files:
                with self.subTest(dataset=dataset_name, motion=motion_file.name):
                    with np.load(motion_file) as motion:
                        frame_count = len(motion["joint_pos"])
                        self.assertGreater(frame_count, 1)
                        self.assertEqual(motion["joint_pos"].shape[1], model.nu)
                        for key in (
                            "joint_pos",
                            "joint_vel",
                            "body_pos_w",
                            "body_quat_w",
                            "body_lin_vel_w",
                            "body_ang_vel_w",
                        ):
                            self.assertEqual(len(motion[key]), frame_count)
                            self.assertTrue(np.isfinite(motion[key]).all())

    def test_training_cli_can_describe_each_task(self):
        import train
        import tyro

        for task_id in TASK_IDS:
            with self.subTest(task_id=task_id):
                default_cfg = train.TrainConfig.from_task(task_id)
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(
                    SystemExit
                ) as result:
                    tyro.cli(
                        train.TrainConfig,
                        default=default_cfg,
                        args=["--help"],
                    )
                self.assertEqual(result.exception.code, 0)

    def test_environment_factories_create_independent_configs(self):
        configs = (
            pt2_gait_env_cfg(),
            pt2_gait_rough_env_cfg(),
            pt2_stair_v1_env_cfg(),
            pt2_up_env_cfg(),
        )

        for left_index, left in enumerate(configs):
            for right in configs[left_index + 1 :]:
                self.assertIsNot(left, right)
                self.assertIsNot(left.scene, right.scene)
                self.assertIsNot(left.rewards, right.rewards)
                self.assertIsNot(left.observations, right.observations)
                self.assertIsNot(left.commands, right.commands)
                self.assertIsNot(
                    left.scene.entities["robot"].articulation.actuators[0],
                    right.scene.entities["robot"].articulation.actuators[0],
                )
                self.assertIsNot(left.scene.terrain.materials[0], right.scene.terrain.materials[0])
                self.assertIsNot(
                    left.rewards["action_rate_l2"],
                    right.rewards["action_rate_l2"],
                )
                self.assertIsNot(
                    left.rewards["action_rate_l2"].params,
                    right.rewards["action_rate_l2"].params,
                )

        original_timesteps = [config.sim.mujoco.timestep for config in configs]
        configs[0].sim.mujoco.timestep = original_timesteps[0] * 2
        self.assertEqual(configs[1].sim.mujoco.timestep, original_timesteps[1])
        self.assertEqual(configs[2].sim.mujoco.timestep, original_timesteps[2])

        original_rough_flat_proportion = configs[1].scene.terrain.terrain_generator.sub_terrains[
            "flat"
        ].proportion
        configs[1].scene.terrain.terrain_generator.sub_terrains["flat"].proportion = 0.99
        fresh_rough = pt2_gait_rough_env_cfg()
        self.assertEqual(
            fresh_rough.scene.terrain.terrain_generator.sub_terrains["flat"].proportion,
            original_rough_flat_proportion,
        )

    def test_rough_recovery_joint_costs(self):
        fall_terms = {
            "bad_orientation": torch.tensor([False, True, True, False]),
            "bad_base_height": torch.zeros(4, dtype=torch.bool),
        }
        joint_data = SimpleNamespace(
            joint_acc=torch.ones(4, 1),
            joint_pos=torch.full((4, 1), 2.0),
            joint_vel=torch.ones(4, 1),
            soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0]]] * 4),
        )
        env = SimpleNamespace(
            scene={"robot": SimpleNamespace(data=joint_data)},
            action_manager=SimpleNamespace(
                action=torch.ones(4, 1), prev_action=torch.zeros(4, 1)
            ),
            _delay_reward_mask=torch.tensor([False, True, True, True]),
            termination_manager=SimpleNamespace(
                get_term=fall_terms.__getitem__,
                _runtime_delay_env_mask=torch.tensor([False, False, True, False]),
            ),
            extras={},
        )
        for play in (False, True):
            with self.subTest(play=play):
                gait = load_env_cfg("PT2_gait", play=play)
                rough = load_env_cfg("PT2_gait_rough", play=play)
                self.assertEqual(
                    gait.events["airborne_delay_reset"].params["duration_s"], (0.8, 1.5)
                )
                recovery_speed = rough.rewards["recovery_joint_vel_l2"]
                self.assertEqual(gait.rewards["recovery_joint_vel_l2"].weight, -0.01)
                torch.testing.assert_close(
                    recovery_speed.func(env, **recovery_speed.params) * recovery_speed.weight,
                    torch.tensor([0.0, -0.05, -0.05, 0.0]),
                )
                for name in ("joint_acc_l2", "joint_pos_limits", "action_rate_l2"):
                    gait_cost = gait.rewards[name]
                    rough_cost = rough.rewards[name]
                    expected = gait_cost.func(env, **gait_cost.params) * gait_cost.weight
                    torch.testing.assert_close(
                        rough_cost.func(env, **rough_cost.params) * rough_cost.weight,
                        expected * torch.tensor([1.0, 2.0, 2.0, 1.0]),
                    )

    def test_rough_pickup_configuration_is_isolated(self):
        from src.tasks.amp_loco.config.pt2_gait_rough.pickup import (
            apply_compliant_pickup, pickup_joint_position_error, push_outside_pickup,
        )
        from src.assets.robots.pt2.pt2_constants import PT2_JOINT_NAMES

        rough = load_env_cfg("PT2_gait_rough")
        event = rough.events["airborne_delay_reset"]
        self.assertIs(event.func, apply_compliant_pickup)
        self.assertEqual(event.mode, "step")
        self.assertEqual(event.params["env_ratio"], 0.05)
        self.assertEqual(event.params["lift_height_range_m"], (0.25, 0.40))
        self.assertEqual(event.params["duration_s"], (2.0, 3.5))
        self.assertEqual(event.params["cooldown_s"], (8.0, 16.0))
        self.assertNotIn("force_range", event.params)
        self.assertNotIn("probability", event.params)
        self.assertIs(rough.events["push_robot"].func, push_outside_pickup)
        self.assertNotIn("airborne_lift_finished", rough.terminations)
        play = load_env_cfg("PT2_gait_rough", play=True)
        self.assertNotIn("airborne_delay_reset", play.events)
        self.assertNotIn("push_robot", play.events)
        for cfg in (rough, play):
            position_cost = cfg.rewards["pickup_joint_position_error"]
            self.assertIs(position_cost.func, pickup_joint_position_error)
            self.assertEqual(position_cost.weight, -32.0)
            self.assertEqual(position_cost.params["asset_cfg"].joint_names, PT2_JOINT_NAMES)
        for play in (False, True):
            gait = load_env_cfg("PT2_gait", play=play)
            self.assertNotIn("pickup_joint_position_error", gait.rewards)
            event = gait.events["airborne_delay_reset"]
            self.assertIs(event.func, apply_vertical_lift)
            self.assertEqual(event.params["duration_s"], (0.8, 1.5))
            self.assertEqual(event.params["force_range"], (180.0, 260.0))

    def test_rough_contact_force_cost_is_isolated_and_captures_full_control_step(self):
        from src.tasks.amp_loco.config.pt2_gait_rough.rewards import feet_contact_force_excess

        for play in (False, True):
            rough = load_env_cfg("PT2_gait_rough", play=play)
            term = rough.rewards["feet_contact_force_excess"]
            self.assertIs(term.func, feet_contact_force_excess)
            self.assertEqual(term.weight, -1.0)
            self.assertEqual(term.params["max_force_ratio"], 1.5)
            sensor = next(s for s in rough.scene.sensors if s.name == "feet_ground_contact")
            self.assertEqual(sensor.history_length, rough.decimation)
            for task in ("PT2_gait", "PT2_stair_v1", "PT2_up"):
                cfg = load_env_cfg(task, play=play)
                self.assertNotIn("feet_contact_force_excess", cfg.rewards)

    def test_runner_factories_create_independent_configs(self):
        configs = (
            pt2_gait_ppo_runner_cfg(),
            pt2_gait_rough_ppo_runner_cfg(),
            pt2_stair_v1_ppo_runner_cfg(),
            pt2_up_ppo_runner_cfg(),
        )

        for left_index, left in enumerate(configs):
            for right in configs[left_index + 1 :]:
                self.assertIsNot(left, right)
                self.assertIsNot(left.algorithm, right.algorithm)
                self.assertIsNot(left.actor.distribution_cfg, right.actor.distribution_cfg)

        original_learning_rates = [config.algorithm.learning_rate for config in configs]
        configs[0].algorithm.learning_rate = original_learning_rates[0] * 2
        self.assertEqual(configs[1].algorithm.learning_rate, original_learning_rates[1])
        self.assertEqual(configs[2].algorithm.learning_rate, original_learning_rates[2])

        original_coefficients = [
            config.algorithm.symmetry_cfg["mirror_loss_coeff"] for config in configs
        ]
        configs[0].algorithm.symmetry_cfg["mirror_loss_coeff"] = 9.0
        self.assertEqual(
            configs[1].algorithm.symmetry_cfg["mirror_loss_coeff"],
            original_coefficients[1],
        )
        self.assertEqual(
            configs[2].algorithm.symmetry_cfg["mirror_loss_coeff"],
            original_coefficients[2],
        )

    def test_up_enables_recovery_resets_and_amp_in_train_and_play(self):
        for play in (False, True):
            with self.subTest(play=play):
                cfg = load_env_cfg("PT2_up", play=play)
                gait = load_env_cfg("PT2_gait", play=play)
                delayed_reset = cfg.events["init_delayed_reset"].params
                self.assertEqual(delayed_reset["delay_reset_env_ratio"], 0.40)
                self.assertAlmostEqual(
                    delayed_reset["max_delay_steps"] * cfg.decimation * cfg.sim.mujoco.timestep,
                    8.0,
                )
                self.assertNotEqual(
                    delayed_reset["delay_reset_env_ratio"],
                    gait.events["init_delayed_reset"].params["delay_reset_env_ratio"],
                )
                self.assertEqual(cfg.commands["twist"].gait_phase, gait.commands["twist"].gait_phase)
                self.assertNotIn("airborne_delay_reset", cfg.events)
                self.assertNotIn("recovery_joint_vel_l2", cfg.rewards)
                motion_dir = load_rl_cfg("PT2_up").amp_motion_files
                for name in ("init_motion_loader", "reset_from_motion"):
                    self.assertEqual(cfg.events[name].params["motion_dir"], motion_dir)

        runner = object.__new__(load_runner_cls("PT2_up"))
        amp_rewards = torch.tensor([1.0, 2.0])
        mixed = runner._apply_delayed_reset_reward(
            amp_rewards, torch.zeros(2), {"delay_reward_mask": torch.tensor([True, False])}
        )
        torch.testing.assert_close(mixed, amp_rewards)

    def test_up_height_reward_applies_only_during_delayed_falls(self):
        heights = torch.tensor([0.05, 0.25, 0.417, 0.25, 0.25])
        positions = torch.zeros(5, 1, 3)
        positions[:, 0, 2] = heights
        default_root = torch.zeros(5, 13)
        default_root[:, 2] = 0.417
        manager = SimpleNamespace(
            _delay_env_mask=torch.tensor([True, True, True, True, False]),
            _delay_counters=torch.tensor([1, 2, 3, 0, 0]),
        )
        robot = SimpleNamespace(data=SimpleNamespace(
            default_root_state=default_root,
            body_link_pos_w=positions,
        ))
        env = SimpleNamespace(
            termination_manager=manager, num_envs=5, device="cpu", scene={"robot": robot}
        )

        for play in (False, True):
            with self.subTest(play=play):
                self.assertNotIn("track_root_height", load_env_cfg("PT2_gait", play=play).rewards)
                term = load_env_cfg("PT2_up", play=play).rewards["track_root_height"]
                self.assertEqual(term.weight, 1.0)
                reward = term.func(env, **term.params)
                expected = 3.5 * torch.exp(-((heights - 0.417) / 0.3).square())
                expected[3:] = 0
                torch.testing.assert_close(reward, expected)

    def test_stair_runner_flags_sampled_actions_above_its_limit(self):
        runner_cls = load_runner_cls("PT2_stair_v1")
        runner = object.__new__(runner_cls)
        runner.device = torch.device("cpu")
        runner.env = SimpleNamespace(num_envs=4)
        self.assertEqual(runner.invalid_action_abs_limit, 20.0)
        self.assertEqual(
            runner.invalid_action_abs_limit, load_rl_cfg("PT2_stair_v1").clip_actions
        )
        for task_id in ("PT2_gait", "PT2_gait_rough"):
            self.assertIsNone(load_runner_cls(task_id).invalid_action_abs_limit)

        actions = torch.tensor(
            [[20.0, -20.0], [0.0, 20.01], [-21.0, 0.0], [float("nan"), 0.0]]
        )
        torch.testing.assert_close(
            runner._policy_action_out_of_range(actions),
            torch.tensor([False, True, True, True]),
        )


if __name__ == "__main__":
    unittest.main()
