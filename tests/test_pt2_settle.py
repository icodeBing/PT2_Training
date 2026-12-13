"""Unit tests for PT2 SETTLE force threshold, 3-stage adaptation, and gait shaping."""

import unittest

import torch

from src.tasks.settle.command import excess_force
from src.tasks.settle.gait import gait_terms
from src.tasks.settle.rl import SettleActorCritic, SettleExport, SettlePPO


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


if __name__ == "__main__":
  unittest.main()
