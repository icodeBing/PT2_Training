"""PT2-Watch: PT2 adaptive gait phase + depth camera + visual policy.

The task is built on ``PT2_gait`` and keeps its command set, gait-phase
supervision, delayed-reset robustness events and AMP motion prior.  Following
the ``yidong_watch_v1`` visual task, it changes the **observation stack**, the
**policy network** (see ``rl_cfg.py``), the **terrain**, and adds the same
**terrain-edge sensing / penetration rewards** as Watch-V1:

* **Camera** -- a ``NoisyGroupedRayCasterCameraCfg`` depth camera mounted on
  PT2's head, 64x36 pixels, cropped and resized to 18x32, normalized over
  0-2.5 m and kept in a 37-frame history.
* **Depth observation** -- ``mdp.delayed_visualizable_image`` stacks the 8 most
  recent depth frames (5-frame skip, 0-1 frame runtime delay) into a single
  ``(8, 18, 32)`` term appended to the actor and critic groups.  The encoder
  policy requires ``depth_image`` to be the last concatenated term, so the
  term is added after ``gait_phase``.
* **Terrain** -- a generator with flat, rough-flat, square gaps and up/down
  pyramid stairs (``PT2_WATCH_TERRAIN_PROPORTIONS``).  PT2 is roughly 0.95 m
  tall, so both the G1-tuned gap curriculum and the G1 stair risers are halved
  (``PT2_WATCH_GAP_DISTANCE_SCALE`` / ``PT2_WATCH_STAIR_DIFFICULTY_SCALE``).
* **Edge sensing and rewards** -- a ``leg_volume_points`` sensor over the two
  ankle frames, a ``register_virtual_obstacles`` startup event that connects the
  generated terrain edges to it, plus ``volume_points_penetration`` (weight
  ``-4.0``) and ``undesired_contacts`` (weight ``-1.0``), matching
  ``yidong_watch_v1``.  The foot volume grid is re-declared for PT2's smaller
  foot instead of importing the missing G1/Yidong constants module.

The terrain curriculum promotes an environment when linear *and* angular
velocity tracking stay reliable, using PT2's ``twist`` command name.  The
base-height termination stays PT2's own (all generated patches sit at z = 0),
so a robot that drops into a trench still ends the episode.
"""

from __future__ import annotations

from dataclasses import replace
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, PinholeCameraPatternCfg
from mjlab.terrains import TerrainEntityCfg

import src.tasks.amp_loco.mdp as mdp
from .gait_base.env_cfgs import pt2_gait_env_cfg
from src.tasks.amp_loco.parkour.mdp import (
  register_virtual_obstacle_to_sensor,
  tracking_exp_vel,
  undesired_contacts,
  volume_points_penetration,
)
from src.tasks.amp_loco.parkour.sensors import (
  Grid3dPointsGeneratorCfg,
  VolumePointsCfg,
)
from src.tasks.amp_loco.parkour.terrain import (
  g1_parkour_terrain_generator_cfg,
)
from src.instinct_cam.noisy_camera import NoisyGroupedRayCasterCameraCfg
from src.instinct_cam.utils.noise import (
  CropAndResizeCfg,
  DepthNormalizationCfg,
  GaussianBlurNoiseCfg,
)
from src.instinct_mj.terrains.terrain_generator_cfg import (
  FiledTerrainGeneratorCfg,
)

# --- Camera -----------------------------------------------------------------
# PT2's head sphere is centred at ``head_pitch_link + (-0.007, 0, 0.071)`` with
# a 0.089 m radius, so the lens sits just in front of the face.  The camera can
# be pitched gently downward only: PT2 stands ~0.95 m tall with the camera at
# ~0.86 m, so the cropped (bottom half) image then covers ground from roughly
# 0.8 m to 2.7 m ahead -- where the gap/roughness features are.  The rays are
# taken from the sensor pose, so the view pitches together with the head (a
# real head-mounted camera) and the 18 deg offset is measured at the standing
# pose.
CAMERA_NAME = "camera"
CAMERA_PARENT_BODY = "robot/head_pitch_link"
CAMERA_POS = (0.095, 0.0, 0.085)
CAMERA_PITCH_DEG = 18.0
CAMERA_QUAT = (
  math.cos(math.radians(CAMERA_PITCH_DEG) / 2.0),
  0.0,
  math.sin(math.radians(CAMERA_PITCH_DEG) / 2.0),
  0.0,
)
CAMERA_FOVY = 58.29
CAMERA_WIDTH = 64
CAMERA_HEIGHT = 36

DEPTH_CROP_REGION = (18, 0, 16, 16)  # top, bottom, left, right
DEPTH_NUM_OUTPUT_FRAMES = 8
DEPTH_RANGE = (0.0, 2.5)
DEPTH_HISTORY_LENGTH = 37
DEPTH_HISTORY_SKIP_FRAMES = 5
DEPTH_OBSERVATION_HISTORY = 4

# --- Terrain ----------------------------------------------------------------
# Flat, rough-flat, square gaps and up/down stairs.  In curriculum mode the
# filed generator creates one deterministic column per sub-terrain; the
# proportions then decide how many environments start on each terrain type.
PT2_WATCH_TERRAIN_PROPORTIONS = {
  "flat": 0.25,
  "perlin_rough": 0.25,
  "square_gaps": 0.20,
  "pyramid_stairs": 0.15,
  "pyramid_stairs_inv": 0.15,
}
# PT2's legs are about 0.4 m long; the G1 gap curriculum tops out at 0.7 m.
# Keeping half of that difficulty span makes the hardest gap 0.4 m
# (0.1 + (0.7 - 0.1) * 0.5), which is still a real step-across obstacle for PT2
# but not an impossible one.
PT2_WATCH_GAP_DISTANCE_SCALE = 0.5
# G1's normal pyramid stairs use 0.05-0.23 m risers.  Keep the lowest riser and
# halve the difficulty span (same convention as the gap curriculum), giving
# 0.05-0.14 m for PT2 instead of asking a 0.95 m robot for G1-sized steps.
PT2_WATCH_STAIR_DIFFICULTY_SCALE = 0.5
PT2_WATCH_MAX_INIT_TERRAIN_LEVEL = 1

# Terrain curriculum thresholds, matching the parkour/InstinctMJ defaults.
TERRAIN_LIN_VEL_THRESHOLD = (0.3, 0.6)
TERRAIN_ANG_VEL_THRESHOLD = (0.3, 0.5)

# --- Edge sensing -----------------------------------------------------------
_ANKLE_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
# Volume points are expressed in each ``ankle_roll_link`` frame.  PT2's foot
# collision box is 0.21 x 0.10 x 0.02 m, centred at (0.021, 0, -0.039), so this
# grid covers the heel..toe and the sole..mid-foot volume.  It replaces the
# G1-tuned ``G1_FOOT_VOLUME_GRID`` that ``parkour.config`` imports from the
# currently missing ``yidong_vel_constants`` module.
PT2_FOOT_VOLUME_GRID = {
  "x_min": -0.10,
  "x_max": 0.15,
  "x_num": 14,
  "y_min": -0.05,
  "y_max": 0.05,
  "y_num": 7,
  "z_min": -0.05,
  "z_max": -0.02,
  "z_num": 3,
}


def _camera_sensor_cfg() -> NoisyGroupedRayCasterCameraCfg:
  """Depth camera + noise pipeline, mirroring ``yidong_watch``."""
  return NoisyGroupedRayCasterCameraCfg(
    name=CAMERA_NAME,
    frame=ObjRef(
      type="body",
      name=CAMERA_PARENT_BODY.removeprefix("robot/"),
      entity="robot",
    ),
    pattern=PinholeCameraPatternCfg(
      width=CAMERA_WIDTH,
      height=CAMERA_HEIGHT,
      fovy=CAMERA_FOVY,
    ),
    focal_length=1.0,
    horizontal_aperture=2 * math.tan(math.radians(89.51) / 2.0),
    vertical_aperture=2 * math.tan(math.radians(58.29) / 2.0),
    ray_alignment="yaw",
    offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
      pos=CAMERA_POS,
      rot=CAMERA_QUAT,
      convention="world",
    ),
    data_types=["distance_to_image_plane"],
    depth_clipping_behavior="max",
    noise_pipeline={
      "crop_and_resize": CropAndResizeCfg(
        crop_region=DEPTH_CROP_REGION,
      ),
      "gaussian_blur": GaussianBlurNoiseCfg(
        kernel_size=3,
        sigma=1.0,
      ),
      "depth_normalization": DepthNormalizationCfg(
        depth_range=DEPTH_RANGE,
        normalize=True,
        output_range=(0.0, 1.0),
      ),
    },
    data_histories={"distance_to_image_plane_noised": DEPTH_HISTORY_LENGTH},
    min_distance=0.1,
    max_distance=DEPTH_RANGE[1],
    debug_vis=False,
  )


def _add_camera(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (_camera_sensor_cfg(),)
  return cfg


def _set_per_term_history(group_cfg, history_length: int) -> None:
  """Move the group-level frame history onto each vector observation term.

  The depth term carries its own frame stack, so it must not receive the
  group history again.
  """
  group_cfg.history_length = None
  for term_cfg in group_cfg.terms.values():
    term_cfg.history_length = history_length
    term_cfg.flatten_history_dim = True


def _add_depth_observation(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  depth_term = ObservationTermCfg(
    func=mdp.delayed_visualizable_image,
    params={
      "sensor_cfg": SceneEntityCfg(CAMERA_NAME),
      "data_type": "distance_to_image_plane_noised_history",
      "num_output_frames": DEPTH_NUM_OUTPUT_FRAMES,
      "history_skip_frames": DEPTH_HISTORY_SKIP_FRAMES,
      "delayed_frame_ranges": (0, 1),
    },
  )

  for group_name in ("actor", "critic"):
    _set_per_term_history(
      cfg.observations[group_name], history_length=DEPTH_OBSERVATION_HISTORY
    )
    # The encoder policy concatenates ``[proprioception..., depth_image]``, so
    # the depth term must stay last.
    cfg.observations[group_name].terms["depth_image"] = depth_term
  return cfg


def pt2_watch_terrain_generator_cfg(
  *, play: bool = False
) -> FiledTerrainGeneratorCfg:
  """Build the flat / rough / gap / stair terrain used by PT2-Watch."""
  generator = g1_parkour_terrain_generator_cfg(play=play)

  rough = generator.sub_terrains["perlin_rough"]
  gaps = generator.sub_terrains["square_gaps"]
  stairs = generator.sub_terrains["pyramid_stairs"]
  stairs_inv = generator.sub_terrains["pyramid_stairs_inv"]
  # ``perlin_rough`` stores walls, border width, flat-patch sampling, the Perlin
  # parameters and the discretization; switching the noise scale to zero yields
  # a perfectly flat patch with the same generation path.
  flat = replace(rough, noise_scale=[0.0, 0.0])

  gap_low, gap_high = gaps.gap_distance_range
  gaps.gap_distance_range = (
    gap_low,
    gap_low + (gap_high - gap_low) * PT2_WATCH_GAP_DISTANCE_SCALE,
  )

  # Keep G1's easiest riser but halve the difficulty span for PT2's short legs.
  for stair in (stairs, stairs_inv):
    step_low, step_high = stair.step_height_range
    stair.step_height_range = (
      step_low,
      step_low + (step_high - step_low) * PT2_WATCH_STAIR_DIFFICULTY_SCALE,
    )

  generator.sub_terrains = {
    "flat": flat,
    "perlin_rough": rough,
    "square_gaps": gaps,
    "pyramid_stairs": stairs,
    "pyramid_stairs_inv": stairs_inv,
  }
  for name, proportion in PT2_WATCH_TERRAIN_PROPORTIONS.items():
    generator.sub_terrains[name].proportion = float(proportion)
  return generator


def pt2_watch_terrain_cfg(*, play: bool = False) -> TerrainEntityCfg:
  """Return the scene terrain entity for PT2-Watch."""
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=pt2_watch_terrain_generator_cfg(play=play),
    max_init_terrain_level=PT2_WATCH_MAX_INIT_TERRAIN_LEVEL,
  )


def _terrain_curriculum() -> dict[str, CurriculumTermCfg]:
  """Promote terrain level on linear + angular tracking of the ``twist`` command.

  ``tracking_exp_vel`` reads its command by name; PT2 drives locomotion through
  the ``twist`` term, so the name must be overridden from the parkour default.
  """
  return {
    "terrain_levels": CurriculumTermCfg(
      func=tracking_exp_vel,
      params={
        "lin_vel_threshold": TERRAIN_LIN_VEL_THRESHOLD,
        "ang_vel_threshold": TERRAIN_ANG_VEL_THRESHOLD,
        "command_name": "twist",
      },
    )
  }


def _edge_sensor_cfgs() -> tuple:
  """Sensors used by the Watch-V1 edge-penetration and body-contact rewards."""
  return (
    ContactSensorCfg(
      name="undesired_contact_forces",
      primary=ContactMatch(
        mode="body",
        pattern=".*",
        entity="robot",
        exclude=_ANKLE_BODY_NAMES,
      ),
      fields=("force",),
      reduce="netforce",
      track_air_time=False,
      history_length=3,
    ),
    VolumePointsCfg(
      name="leg_volume_points",
      entity_name="robot",
      body_names=".*_ankle_roll_link",
      points_generator=Grid3dPointsGeneratorCfg(**PT2_FOOT_VOLUME_GRID),
    ),
  )


def _add_edge_sensing(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Add Watch-V1 terrain-edge sensing and its two penalty terms."""
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + _edge_sensor_cfgs()
  # The parkour terrain generator builds virtual edge cylinders in training
  # mode; the sensor needs them registered before the first step.
  cfg.events["register_virtual_obstacles"] = EventTermCfg(
    func=register_virtual_obstacle_to_sensor,
    mode="startup",
    params={"sensor_cfgs": SceneEntityCfg("leg_volume_points")},
  )
  cfg.rewards["volume_points_penetration"] = RewardTermCfg(
    func=volume_points_penetration,
    weight=-4.0,
    params={"sensor_name": "leg_volume_points", "tolerance": 0.0},
  )
  cfg.rewards["undesired_contacts"] = RewardTermCfg(
    func=undesired_contacts,
    weight=-1.0,
    params={"sensor_name": "undesired_contact_forces", "threshold": 1.0},
  )
  return cfg


def pt2_watch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PT2 with a depth camera, visual observation and parkour terrain."""
  cfg = pt2_gait_env_cfg(play=play, recovery_stillness=False)
  _add_camera(cfg)
  _add_depth_observation(cfg)
  cfg.scene.terrain = pt2_watch_terrain_cfg(play=play)
  cfg.curriculum = _terrain_curriculum()
  _add_edge_sensing(cfg)
  return cfg


def pt2_watch_env_cfg_factory(play: bool = False) -> ManagerBasedRlEnvCfg:
  return pt2_watch_env_cfg(play=play)


__all__ = [
  "CAMERA_NAME",
  "PT2_FOOT_VOLUME_GRID",
  "PT2_WATCH_TERRAIN_PROPORTIONS",
  "PT2_WATCH_GAP_DISTANCE_SCALE",
  "PT2_WATCH_STAIR_DIFFICULTY_SCALE",
  "pt2_watch_env_cfg",
  "pt2_watch_terrain_cfg",
  "pt2_watch_terrain_generator_cfg",
]
