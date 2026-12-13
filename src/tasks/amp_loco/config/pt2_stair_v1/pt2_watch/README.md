# PT2_watch

`PT2_watch` is `PT2_gait` plus a depth camera, the visual policy of the Yidong
watch task, flat / rough / gap / stair terrain, and the Watch-V1 terrain
edge sensing + penetration rewards.

Everything from `PT2_gait` is inherited: the `twist` velocity command, the
`gait_phase` observation and phase-conditioned contact reward, the delayed-reset
robustness events, the motion-sampled startup resets, the AMP motion prior and
the mirrored-state training. These things change:

1. a head-mounted depth camera is added to the scene;
2. a `depth_image` observation is appended to the actor and critic groups;
3. the flat plane is replaced by a generated terrain with flat, rough-flat,
   square-gap and up/down pyramid-stair patches;
4. the `leg_volume_points` and `undesired_contact_forces` sensors, the
   `register_virtual_obstacles` startup event, and the
   `volume_points_penetration` / `undesired_contacts` rewards are added, matching
   `yidong_watch_v1`.

## Camera

| Setting | Value |
|---|---|
| Sensor | `NoisyGroupedRayCasterCameraCfg` (`name="camera"`) |
| Mount | `robot/head_pitch_link`, offset `(0.095, 0.0, 0.085)` m |
| Pitch | 18 deg downward (`convention="world"`, `ray_alignment="yaw"`) |
| Pattern | pinhole, `64 x 36`, `fovy = 58.29`, `fovx = 89.51` |
| Crop | rows 18..35, columns 16..47 -> `18 x 32` |
| Noise | `crop_and_resize` -> `gaussian_blur` (3x3, sigma 1.0) -> `depth_normalization` over `(0.0, 2.5)` m |
| History | 37 frames of `distance_to_image_plane_noised` |
| Clip | `depth_clipping_behavior="max"`, `min_distance=0.1`, `max_distance=2.5` |

PT2 stands ~0.95 m tall and the lens sits at ~0.86 m, so an 18 deg pitch keeps
the cropped (bottom-half) image on the ground about `0.8 m` to `2.7 m` ahead --
where the gap and roughness features are -- instead of the sky or the robot's
own chest. The lens is mounted just in front of the head collision sphere (centre
`head_pitch_link + (-0.007, 0, 0.071)`, radius `0.089 m`); the ray caster
excludes the parent body, so the head never occludes the image. The rays are
taken from the sensor pose, so the view pitches with the head like a real
head-mounted camera, and the 18 deg offset is measured at the standing pose.

The reference Yidong camera uses the same pattern, noise pipeline and history
length. PT2's physics runs at 400 Hz (vs 200 Hz for Yidong), so the
`history_skip_frames=5` stack spans ~88 ms instead of ~175 ms; both cover the
recent past at policy rate.

`docs/depth_by_terrain.png` shows one environment standing on each of the
original three terrain types
at the hardest difficulty level (row 9): the raw `36x64` depth image (metres) on
the top row and the cropped/normalized `18x32` observation on the bottom row.
The flat patch is a smooth ramp, the rough patch shows the Perlin relief, and
the gaps patch shows the trench band and its stepped far edge.

## Depth observation

`mdp.delayed_visualizable_image` picks 8 frames from the sensor history
(`history_skip_frames=5`, runtime delay of 0..1 frames) and returns them
flattened as `(8, 18, 32) = 4608` values.

The encoder policy concatenates `[proprioception..., depth_image]`, so
`depth_image` **must stay the last term**. `PT2_gait`'s group-level 4-frame
history is therefore moved onto each vector term (`history_length=None` at group
level, 4 frames per term, flattened), exactly as `yidong_watch` does, and the
depth term is appended after `gait_phase`.

Resulting widths:

| Group | Vector part | Depth | Total |
|---|---:|---:|---:|
| `actor` | 296 | 4608 | 4904 |
| `critic` | 704 | 4608 | 5312 |

The AMP observation group is untouched.

## Policy

`rl_cfg.py` keeps the PT2 PPO/AMP algorithm (AMPPPO with symmetry data
augmentation, mirror loss and the PT2 motion dataset) and replaces the MLP
policy with `EncoderMoEActorCritic`:

* conv depth encoder: 1 conv layer (4 channels, 3x3, stride 1, max-pool),
  hidden `(256, 256)`, output 128;
* 4-expert MoE over `[proprio, depth_embedding]`, expert hidden
  `(256, 128, 64)`.

`empirical_normalization=True` is required by this policy and is set on the
runner. The task registers `FiniteSafeAMPOnPolicyRunner`, which isolates
non-finite rows that generated terrain can occasionally produce.

Symmetry (`config/pt2/symmetry.py`) gained a `depth_image` transform: a
mirrored robot flips the depth image along its width axis (the camera is on the
sagittal plane).

## Terrain

`pt2_watch_terrain_generator_cfg` builds a `FiledTerrainGeneratorCfg` with
exactly five sub-terrains:

| Name | Kind | Proportion |
|---|---|---:|
| `flat` | `PerlinPlaneTerrainCfg` with `noise_scale = [0.0, 0.0]` | 0.25 |
| `perlin_rough` | `PerlinPlaneTerrainCfg` with `noise_scale = [0.0, 0.1]` | 0.25 |
| `square_gaps` | `PerlinSquareGapTerrainCfg` | 0.20 |
| `pyramid_stairs` | `PerlinPyramidStairsTerrainCfg`, 0.05-0.14 m risers | 0.15 |
| `pyramid_stairs_inv` | `PerlinInvertedPyramidStairsTerrainCfg`, 0.05-0.14 m risers | 0.15 |

The proportions sum to 1 and decide how the environments are distributed over
the terrain columns at startup; in curriculum mode the generator always creates
one column per sub-terrain (10 rows x 5 columns here).

### Gap difficulty is halved

The G1-tuned gap curriculum spans `0.1 - 0.7 m`. PT2's legs are only ~0.4 m
long, so the curriculum keeps only half of that difficulty span:

```text
gap = 0.1 + difficulty * (0.7 - 0.1) * 0.5   ->  0.1 - 0.4 m
```

At the easiest level the gap is 0.1 m; at the hardest level it is 0.4 m
(measured after height-field discretization: a 0.44 m wide, 0.44 m deep ring
around the 2.5 m platform, starting ~1.35 m in front of the spawn point). The
gap depth is left at the G1 value `(0.4, 0.6) m`: any depth below the platform
is a real hazard for PT2, and the width is what defines the jump difficulty.

### Stair difficulty is halved

The G1 normal pyramid stairs rise `0.05 - 0.23 m`. PT2 is only ~0.95 m tall with
~0.4 m legs, so the same span-scaling convention as the gaps is used:

```text
riser = 0.05 + difficulty * (0.23 - 0.05) * 0.5   ->  0.05 - 0.14 m
```

Both `pyramid_stairs` (up) and `pyramid_stairs_inv` (down) are scaled. The step
width stays at G1's 0.35 m tread, which is generous for PT2's 0.21 m foot. The
G1 `*_high` stair variants (up to 0.45 m risers) are deliberately not enabled:
even halved they would ask for 0.25 m steps, which is most of PT2's leg length.

### Terrain curriculum

`max_init_terrain_level=1`, so training starts on the two easiest rows. The
`terrain_levels` curriculum is `tracking_exp_vel` with PT2's command name
(`twist`) and the parkour thresholds (linear `(0.3, 0.6)`, angular
`(0.3, 0.5)`). Unlike `yidong_vel_v1`, the angular threshold is **not** zeroed:
PT2's command set includes in-place turning, so turning quality should gate
promotion too.

The base-height termination stays PT2's `root_height_below_minimum(0.20)`:
every generated patch puts its spawn surface at `z = 0`, so a robot that drops
into a trench (base height ~ -0.1 m) still ends the episode.

## Terrain-edge sensing and rewards

Matching `yidong_watch_v1`, `PT2_watch` now consumes the virtual edge cylinders
that the parkour terrain generator builds in training mode:

| Item | Value |
|---|---|
| Sensor | `VolumePointsCfg("leg_volume_points")` over `.*_ankle_roll_link` |
| Foot grid | `PT2_FOOT_VOLUME_GRID`: x `-0.10..0.15` (14), y `-0.05..0.05` (7), z `-0.05..-0.02` (3) |
| Contact sensor | `ContactSensorCfg("undesired_contact_forces")`, all bodies except the two ankle links |
| Startup event | `register_virtual_obstacles` -> `register_virtual_obstacle_to_sensor` |
| Reward | `volume_points_penetration`, weight `-4.0`, tolerance `0.0` |
| Reward | `undesired_contacts`, weight `-1.0`, force threshold `1.0` N |

The volume grid is declared locally because the shared parkour helper imports
`G1_FOOT_VOLUME_GRID` from `yidong_vel_constants`, which is not present in this
checkout. PT2's foot collision box is `0.21 x 0.10 x 0.02 m` centred at
`(0.021, 0, -0.039)` in the ankle frame, so the grid covers the heel-to-toe and
sole-to-mid-foot volume without falling back to a G1-sized foot.

Play mode still builds the terrain without `virtual_obstacles` (the generator
only creates them for training), so the sensor simply reports no penetration
there; the depth camera and terrain randomization remain active.

## Usage

```bash
# train
conda run -n Instinctmj python scripts/train.py PT2_watch \
  --env.scene.num-envs=4096 --gpu-ids '[0]'

# play a checkpoint (terrain is randomized per reset in play mode)
conda run -n Instinctmj python scripts/play.py PT2_watch \
  --checkpoint-file=<path/to/model.pt>
```

Play mode keeps PT2's `randomize_terrain` reset event, so the robot is moved to
a random terrain type and difficulty on every reset.
