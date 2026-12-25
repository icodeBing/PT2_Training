"""SETTLE expert transitions, sampled uniformly by clip and mirrored in raw space."""

from __future__ import annotations

import torch

from rsl_rl.utils import AMPLoader
from src.tasks.amp_loco.config.pt2.symmetry import _mirror_body_history


def mirror_amp_frames(frames: torch.Tensor, body_names: tuple[str, ...]) -> torch.Tensor:
  """Reflect positions, first two rotation columns, linear and angular velocities."""
  polar = (1.0, -1.0, 1.0)
  # For S = diag(1, -1, 1), R' = S R S and axial vectors use -S.
  signs = (polar, (1.0, -1.0, -1.0, 1.0, 1.0, -1.0), polar, (-1.0, 1.0, -1.0))
  chunks = frames.split([len(body_names) * len(s) for s in signs], dim=-1)
  return torch.cat(
    [
      _mirror_body_history(chunk, body_names, sign)
      for chunk, sign in zip(chunks, signs, strict=True)
    ],
    dim=-1,
  )


class SettleAMPLoader(AMPLoader):
  """Pack both orientations once so sampling only requires device-side indexing."""

  def __init__(self, *, mirror_probability: float = 0.5, **kwargs):
    if not 0.0 <= mirror_probability <= 1.0:
      raise ValueError("AMP expert mirror probability must be in [0, 1].")
    super().__init__(**kwargs)
    self.mirror_probability = mirror_probability
    lengths = [clip.shape[0] for clip in self._body_pos_b_list]
    if min(lengths) < 2:
      raise ValueError("Each SETTLE expert clip must have at least two frames.")
    frames = torch.cat(
      [
        torch.cat(clips).flatten(1)
        for clips in (
          self._body_pos_b_list,
          self._body_ori_b_list,
          self._body_lin_vel_b_list,
          self._body_ang_vel_b_list,
        )
      ],
      dim=1,
    )
    self._frames = torch.stack((frames, mirror_amp_frames(frames, self._body_names)))
    sizes = torch.tensor(lengths, device=frames.device)
    self._starts = sizes.cumsum(0) - sizes
    self._transitions = sizes - 1

  def feed_forward_generator(self, num_mini_batch: int, mini_batch_size: int):
    device = self._frames.device
    shape = (mini_batch_size,)
    for _ in range(num_mini_batch):
      clip = torch.randint(len(self._starts), shape, device=device)
      offset = (torch.rand(shape, device=device) * self._transitions[clip]).long()
      i = self._starts[clip] + offset
      # Both ends of a transition must come from the same clip and reflection.
      flip = (torch.rand(shape, device=device) < self.mirror_probability).long()
      yield self._frames[flip, i], self._frames[flip, i + 1]
