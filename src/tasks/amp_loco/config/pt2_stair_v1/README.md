# PT2_stair_v1

`PT2_stair_v1` is an isolated successor to `PT2_stairs`. It keeps the same
camera and policy setup, with the current forward-command range of `0..1.0 m/s`.
Its terrain mix replaces square gaps with `boxes`: flat, rough-flat and boxes
each receive `1/9` of the environments, and up/down stairs each receive
`1/3`. The entire former gap share goes to boxes; the other weights are retained.
`square_gaps` and `high_boxes` are excluded. Boxes use 40 obstacles per tile,
0.35–0.70 m wide and 0.05–0.18 m high, with the inherited Perlin noise,
flat-patch sampling and training walls; play mode disables the walls.
The original tasks retain their terrain mix and command limits.

The three fixed flat-walking terms (`walk_air_time_symmetry`,
`walk_air_time_tracking` and `walk_swing_foot_clearance`) are removed.  The
`dont_wait` penalty is `-1.0`, and `forward_velocity_slack` gives a unit reward
when actual forward speed is between `0.3` and `1.5` times the positive command
speed.  Both penalties apply from the first training iteration: `is_terminated`
keeps the `PT2_stairs` weight (`-200.0`), and `volume_points_penetration` keeps
its inherited weight (`-4.0`).

The foot volume-point grid uses x `-0.081..0.129` m to fit the actual
`ankle_roll_link` heel-to-toe extent. It retains the inherited y/z ranges and
14 × 7 × 3 points per foot.

AMP expert sampling has a one-bit terrain condition. The two stair types
receive the four parkour clips with probability
`0.75`; flat, rough-flat and boxes environments never receive those four clips.
The policy observation space is unchanged; only the AMP discriminator input
carries this condition.

The v1 training environment clips actions to [-20, 20] before applying joint
scales and offsets. PPO stores valid Gaussian samples at their original values
along with their Gaussian log probabilities. An action sample containing a
component outside +/-20 resets its environment before the action reaches
MuJoCo. The runner excludes the transition from PPO and AMP updates and records
`action_limit` in `diagnostics/bad_data.jsonl`.

The v1 visual policy now bounds normalized network inputs to +/-10, hidden
activations to +/-20, depth embeddings to +/-10 and each MoE expert's action
mean to +/-20. Hidden/output bounds are parameter-free smooth tails with an
exact identity region inside half the limit. The gate forms a convex mixture
of bounded expert outputs. Training, inference and actor-only ONNX exports
share these operations; old checkpoint tensor keys remain compatible.
Exploration standard deviations stay within 0.05..1.0.

PPO starts at 1e-4 with an adaptive learning-rate range of 1e-6..3e-4. After
each proposed optimizer step, a transactional guard checks mean KL <= 0.02,
per-state maximum KL <= 1.0, and finite model parameters/Adam moments. It checks
original and mirrored inputs. A rejected step restores the policy,
discriminator and Adam state, halves the learning rate, and ends the remaining
updates on that rollout. Fresh rollout collection then continues. The check is
on sampled states, not an exhaustive guarantee over all possible observations.

The opt-in guarded AMP path updates its statistics from raw states and computes
the discriminator gradient penalty in the same normalized coordinates as its
loss. The first observation on resume is normalized too. Other tasks keep their
previous AMP behavior. v1 additionally penalizes action second differences with
`action_acc_l2=-0.0025`; `mean_action_acc` retains its original definition.

TensorBoard records accepted/rejected policy updates, post-step KL (including
rejected proposals), raw depth/expert maxima, bounded action mean maxima and
expert saturation fraction. These expose internal drift even when actions are
bounded. Checkpoints store the stability settings under
`infos.pt2_stair_v1_stability`; loading a historical checkpoint or changed
stability settings restarts optimizer moments automatically.

With empirical observation normalization, v1 converts normalized PPO samples
back to raw coordinates before symmetry augmentation, then normalizes the
mirrored samples with the same actor/critic statistics. This applies to both
data augmentation and the mirror loss, without updating those statistics.
The symmetry_in_raw_observation_space setting can select the previous behavior
for controlled comparisons. Other task runners retain their symmetry behavior.

Train it with:

```bash
conda run -n mjlab --no-capture-output \
  python scripts/train.py PT2_stair_v1
```

Run the package checks for task registration, configuration isolation, motion
data integrity, and CLI configuration parsing:

```bash
python -m unittest discover -s tests -v
```

An existing `PT2_stairs` checkpoint can initialize v1.  The v1 runner pads the
discriminator's first layer and AMP normalizer for the added condition bit;
actor weights and the training iteration are retained, while optimizer moments
are restarted for the widened discriminator.
