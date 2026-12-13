"""Sample all get-up demonstrations and keep AMP active during recovery."""

import torch

from rsl_rl.utils.motion_loader import AMPLoader
from src.tasks.amp_loco.rl import AMPOnPolicyRunner

from .constants import RECOVERY_MOTION_NAMES


class PT2UpAMPData:
  def __init__(self, loader: AMPLoader):
    missing = set(RECOVERY_MOTION_NAMES) - set(loader.motion_names)
    if missing:
      raise ValueError(f"Missing PT2_up AMP recovery motions: {sorted(missing)}")
    self.observation_dim = loader.observation_dim
    self._loader = loader
    self._device = loader._body_pos_b_list[0].device
    transition_counts = [len(clip) - 1 for clip in loader._body_pos_b_list]
    if min(transition_counts) < 1:
      raise ValueError("PT2_up AMP motions must contain at least two frames")
    self._transition_counts = torch.tensor(transition_counts, device=self._device)

  def feed_forward_generator(self, num_mini_batch: int, mini_batch_size: int):
    # Draw a clip for each pair so recovery clips stay eligible in short updates.
    for _ in range(num_mini_batch):
      motions = torch.randint(
        len(self._transition_counts), (mini_batch_size,), device=self._device
      )
      frames = (
        torch.rand(mini_batch_size, device=self._device)
        * self._transition_counts[motions]
      ).long()
      yield (
        self._loader._flatten_motion_rows(motions, frames),
        self._loader._flatten_motion_rows(motions, frames + 1),
      )


class PT2UpOnPolicyRunner(AMPOnPolicyRunner):
  def _prepare_amp_data(self, amp_data: AMPLoader) -> PT2UpAMPData:
    return PT2UpAMPData(amp_data)

  def _apply_delayed_reset_reward(self, amp_rewards, task_rewards, infos):
    return amp_rewards
