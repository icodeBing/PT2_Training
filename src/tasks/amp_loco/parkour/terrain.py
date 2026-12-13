"""Terrain presets used by the Yidong parkour tasks.

The legacy preset remains available for the original Yidong tasks.  The V1
preset below uses the InstinctMJ/G1 Perlin height-field implementation so its
terrain discretization and flat-patch semantics stay reproducible across the
two projects.
"""

from __future__ import annotations

import functools
import uuid
from dataclasses import dataclass, replace
from inspect import signature

import mujoco
import numpy as np
import trimesh

from mjlab.terrains import (
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
  HfDiscreteObstaclesTerrainCfg,
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
  SubTerrainCfg,
  TerrainEntityCfg,
  TerrainGeneratorCfg,
)
from src.instinct_mj.terrains.height_field.hf_terrains_cfg import (
  PerlinDiscreteObstaclesTerrainCfg,
  PerlinInvertedPyramidSlopedTerrainCfg,
  PerlinInvertedPyramidStairsTerrainCfg,
  PerlinPlaneTerrainCfg,
  PerlinPyramidStairsTerrainCfg,
  PerlinSquareGapTerrainCfg,
  FlatPatchSamplingCfg,
)
from src.instinct_mj.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg
from src.instinct_mj.terrains.virtual_obstacle import GreedyconcatEdgeCylinderCfg
from mjlab.terrains.heightfield_terrains import (
  _compute_flat_patches,
  color_by_height,
)
from mjlab.terrains.terrain_generator import TerrainGenerator, TerrainGeometry, TerrainOutput

class EdgeTerrainGenerator(TerrainGenerator):
  """Native terrain generator that retains a mesh for virtual edge obstacles."""

  def __init__(self, cfg: TerrainGeneratorCfg, device: str = "cpu"):
    self._terrain_mesh_parts: list[trimesh.Trimesh] = []
    self.terrain_mesh: trimesh.Trimesh | None = None
    self.virtual_obstacles = {}
    super().__init__(cfg, device=device)

  def compile(self, spec: mujoco.MjSpec) -> None:
    self._terrain_mesh_parts.clear()
    self.terrain_mesh = None
    self.virtual_obstacles.clear()
    super().compile(spec)
    if self._terrain_mesh_parts:
      self.terrain_mesh = trimesh.util.concatenate(self._terrain_mesh_parts)
    obstacle_cfgs = getattr(self.cfg, "virtual_obstacles", {})
    if self.terrain_mesh is not None and obstacle_cfgs:
      # Match the InstinctMJ importer cleanup before face-adjacency analysis:
      # duplicated tile vertices and faces otherwise create spurious seams.
      self.terrain_mesh.merge_vertices()
      self.terrain_mesh.update_faces(self.terrain_mesh.unique_faces())
      self.terrain_mesh.remove_unreferenced_vertices()
      for name, obstacle_cfg in obstacle_cfgs.items():
        if obstacle_cfg is None:
          continue
        obstacle = obstacle_cfg.class_type(obstacle_cfg)
        obstacle.generate(self.terrain_mesh, device=self.device)
        self.virtual_obstacles[name] = obstacle

  @staticmethod
  def _hfield_to_mesh(hfield, geom_pos: np.ndarray) -> trimesh.Trimesh | None:
    nrow = int(hfield.nrow)
    ncol = int(hfield.ncol)
    values = np.asarray(hfield.userdata, dtype=np.float64)
    size = np.asarray(hfield.size, dtype=np.float64).reshape(-1)
    if nrow < 2 or ncol < 2 or values.size != nrow * ncol or size.size < 4:
      return None
    half_x, half_y, height_range = size[:3]
    heights = values.reshape(nrow, ncol) * height_range
    xs = np.linspace(-half_x, half_x, ncol)
    ys = np.linspace(-half_y, half_y, nrow)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    vertices = np.stack((xx, yy, heights), axis=-1).reshape(-1, 3)
    vertices += np.asarray(geom_pos, dtype=np.float64).reshape(1, 3)
    faces = []
    for row in range(nrow - 1):
      for col in range(ncol - 1):
        i = row * ncol + col
        faces.extend(((i, i + ncol + 1, i + 1), (i, i + ncol, i + ncol + 1)))
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)

  @staticmethod
  def _box_to_mesh(geom) -> trimesh.Trimesh | None:
    if geom is None or int(geom.type) != int(mujoco.mjtGeom.mjGEOM_BOX):
      return None
    extents = 2.0 * np.asarray(geom.size, dtype=np.float64)[:3]
    transform = trimesh.transformations.translation_matrix(np.asarray(geom.pos, dtype=np.float64))
    quat = np.asarray(geom.quat, dtype=np.float64).reshape(-1)
    if quat.size >= 4:
      transform[:3, :3] = trimesh.transformations.quaternion_matrix(quat[:4])[:3, :3]
    return trimesh.creation.box(extents=extents, transform=transform)

  def _create_terrain_geom(
    self, spec, world_position, difficulty, cfg, sub_row, sub_col
  ) -> np.ndarray:
    output: TerrainOutput = cfg.function(difficulty, spec, self.np_rng)
    surface_meshes: list[trimesh.Trimesh] = []
    has_hfield_surface = any(
      terrain_geom.geom is not None
      and isinstance(getattr(terrain_geom.geom, "hfieldname", ""), str)
      and bool(getattr(terrain_geom.geom, "hfieldname", ""))
      for terrain_geom in output.geometries
    )
    for terrain_geom in output.geometries:
      geom = terrain_geom.geom
      if geom is None:
        continue
      geom.pos = np.asarray(geom.pos) + world_position
      if geom.material is not None:
        if self.cfg.color_scheme == "height" and terrain_geom.color:
          geom.rgba[:] = terrain_geom.color
        elif self.cfg.color_scheme == "random":
          geom.rgba[:3] = self.np_rng.uniform(0.3, 0.8, 3)
          geom.rgba[3] = 1.0
        elif self.cfg.color_scheme == "none":
          geom.rgba[:] = (0.5, 0.5, 0.5, 1.0)
      hfield_name = getattr(geom, "hfieldname", "")
      if isinstance(hfield_name, str) and hfield_name:
        hfield = spec.hfield(hfield_name)
        mesh = self._hfield_to_mesh(hfield, np.asarray(geom.pos)) if hfield is not None else None
      elif not has_hfield_surface:
        # Boundary walls are auxiliary collision geometry, not terrain
        # surface edges. Their 5 m height (half-size 2.5) distinguishes them
        # from stairs and discrete obstacles, whose heights stay below 0.5 m.
        mesh = None if float(np.asarray(geom.size)[2]) > 1.0 else self._box_to_mesh(geom)
      else:
        mesh = None
      if mesh is not None:
        surface_meshes.append(mesh)
    self._terrain_mesh_parts.extend(surface_meshes)

    spawn_origin = output.origin + world_position
    for name, arr in self.flat_patches.items():
      if output.flat_patches is not None and name in output.flat_patches:
        patches = output.flat_patches[name]
        arr[sub_row, sub_col, : len(patches)] = patches + world_position
        arr[sub_row, sub_col, len(patches) :] = spawn_origin
      else:
        arr[sub_row, sub_col] = spawn_origin
    return spawn_origin


@dataclass(kw_only=True)
class SquareGapsTerrainCfg(SubTerrainCfg):
  """Height-field terrain with a central platform and a square trench.

  This is the local mjlab equivalent of the parkour square-gap generator.  A
  single square ring is lowered around the platform; its width and depth are
  sampled from the configured curriculum ranges.  Keeping it as a native
  ``SubTerrainCfg`` means the terrain remains independent of the old importer.
  """

  gap_distance_range: tuple[float, float] = (0.1, 0.7)
  gap_depth: tuple[float, float] = (0.4, 0.6)
  platform_width: float = 1.5
  border_width: float = 0.0
  horizontal_scale: float = 0.1
  vertical_scale: float = 0.005
  base_thickness_ratio: float = 1.0

  def function(
    self,
    difficulty: float,
    spec: mujoco.MjSpec,
    rng: np.random.Generator,
  ) -> TerrainOutput:
    if self.border_width > 0.0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= horizontal scale "
        f"({self.horizontal_scale})"
      )

    width_pixels = int(self.size[0] / self.horizontal_scale)
    length_pixels = int(self.size[1] / self.horizontal_scale)
    border_pixels = int(self.border_width / self.horizontal_scale)
    inner_width = width_pixels - 2 * border_pixels
    inner_length = length_pixels - 2 * border_pixels
    if inner_width <= 0 or inner_length <= 0:
      raise ValueError("Square-gap terrain border leaves no height-field area")

    gap_distance = self.gap_distance_range[0] + difficulty * (
      self.gap_distance_range[1] - self.gap_distance_range[0]
    )
    gap_distance_px = max(1, round(gap_distance / self.horizontal_scale))
    platform_width_px = max(1, round(self.platform_width / self.horizontal_scale))
    platform_width_px = min(platform_width_px, inner_width, inner_length)

    inner = np.zeros((inner_width, inner_length), dtype=np.int16)
    platform_start_x = max(0, (inner_width - platform_width_px) // 2)
    platform_end_x = min(inner_width, platform_start_x + platform_width_px)
    platform_start_y = max(0, (inner_length - platform_width_px) // 2)
    platform_end_y = min(inner_length, platform_start_y + platform_width_px)

    # The surrounding ring is the only lowered region.  Clamp every slice so
    # large curriculum gaps remain valid on small custom terrain patches.
    gap_value = -round(rng.uniform(*self.gap_depth) / self.vertical_scale)
    start_x = max(0, platform_start_x - gap_distance_px)
    end_x = min(inner_width, platform_end_x + gap_distance_px)
    start_y = max(0, platform_start_y - gap_distance_px)
    end_y = min(inner_length, platform_end_y + gap_distance_px)
    thickness = min(gap_distance_px, end_x - start_x, end_y - start_y)
    inner[start_x:end_x, start_y : start_y + thickness] = gap_value
    inner[start_x:end_x, end_y - thickness : end_y] = gap_value
    inner[start_x : start_x + thickness, start_y:end_y] = gap_value
    inner[end_x - thickness : end_x, start_y:end_y] = gap_value

    noise = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    if border_pixels:
      noise[border_pixels:-border_pixels, border_pixels:-border_pixels] = inner
    else:
      noise[:, :] = inner

    elevation_min = int(np.min(noise))
    elevation_max = int(np.max(noise))
    elevation_range = max(1, elevation_max - elevation_min)
    max_physical_height = elevation_range * self.vertical_scale
    base_thickness = max(
      max_physical_height * self.base_thickness_ratio,
      1e-3,
    )
    normalized = (noise - elevation_min) / elevation_range
    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[self.size[0] / 2, self.size[1] / 2, max_physical_height, base_thickness],
      nrow=noise.shape[0],
      ncol=noise.shape[1],
      userdata=normalized.flatten().astype(np.float32).tolist(),
    )
    # MuJoCo normalizes hfield samples to [0, 1].  Offset the field by its
    # deepest sample so the original zero-height surface stays at z=0 and the
    # ring remains a real trench below it.
    hfield_z_offset = -max_physical_height
    physical_heights = hfield_z_offset + normalized * max_physical_height
    material_name = color_by_height(spec, noise, unique_id, physical_heights)
    hfield_geom = spec.body("terrain").add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[self.size[0] / 2, self.size[1] / 2, hfield_z_offset],
      material=material_name,
    )
    origin = np.array([self.size[0] / 2, self.size[1] / 2, 0.0])
    flat_patches = _compute_flat_patches(
      noise,
      self.vertical_scale,
      self.horizontal_scale,
      hfield_z_offset,
      self.flat_patch_sampling,
      rng,
    )
    return TerrainOutput(
      origin=origin,
      geometries=[TerrainGeometry(geom=hfield_geom, hfield=field)],
      flat_patches=flat_patches,
    )


def _target_patches(*, x_range=(-1e6, 1e6), y_range=(-1e6, 1e6)):
  return {
    "target": FlatPatchSamplingCfg(
      num_patches=32,
      patch_radius=0.2,
      max_height_diff=0.05,
      x_range=x_range,
      y_range=y_range,
    )
  }


_WALL_RGBA = (0.3, 0.3, 0.3, 1.0)


def _wrap_sub_terrain_with_walls(
  cfg: SubTerrainCfg,
  *,
  patch_size: tuple[float, float],
  wall_prob: tuple[float, float, float, float],
  wall_height: float,
  wall_thickness: float,
  wall_rgba: tuple[float, float, float, float],
) -> None:
  """Wrap a sub-terrain's ``function`` so it emits InstinctMJ-style walls.

  Mirrors the InstinctMJ parkour ``generate_wall`` decorator: one box wall is
  placed just outside each side of the terrain patch (in the patch's local
  frame), independently present with probability ``wall_prob[i]``.  The wall
  boxes are appended to the ``TerrainOutput`` geometries, so the mjlab
  ``TerrainGenerator`` offsets them into world coordinates and treats them
  like any other terrain geometry.

  ``patch_size`` is captured explicitly because the mjlab generator overwrites
  ``cfg.size`` at construction time and ``copy.deepcopy`` of the config (done
  by the task registry) must not detach the wrapper from the real patch size.
  """
  orig_function = cfg.function

  @functools.wraps(orig_function)
  def function(difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    output = orig_function(difficulty, spec, rng)
    size_x, size_y = patch_size
    t = wall_thickness
    h = wall_height
    body = spec.body("terrain")
    walls: list[TerrainGeometry] = []

    def add_wall(prob: float, half_size: tuple, pos: tuple) -> None:
      if rng.uniform() < prob:
        geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=half_size,
          pos=pos,
          rgba=wall_rgba,
        )
        walls.append(TerrainGeometry(geom=geom))

    # Left / right walls span the full y extent; front / back span the x
    # extent.  Wall base sits on the patch ground plane (z in [0, h]).
    add_wall(wall_prob[0], (t / 2, size_y / 2, h / 2), (-t / 2, size_y / 2, h / 2))
    add_wall(wall_prob[1], (t / 2, size_y / 2, h / 2), (size_x + t / 2, size_y / 2, h / 2))
    add_wall(wall_prob[2], (size_x / 2, t / 2, h / 2), (size_x / 2, -t / 2, h / 2))
    add_wall(wall_prob[3], (size_x / 2, t / 2, h / 2), (size_x / 2, size_y + t / 2, h / 2))

    output.geometries.extend(walls)
    return output

  # Instance attribute shadows the class method; mjlab's TerrainGenerator
  # calls ``cfg.function(difficulty, spec, rng)`` which resolves to this.
  cfg.function = function


def apply_parkour_walls(
  gen: TerrainGeneratorCfg,
  *,
  wall_prob: tuple[float, float, float, float] = (0.3, 0.3, 0.3, 0.3),
  wall_height: float = 5.0,
  wall_thickness: float = 0.05,
  wall_rgba: tuple[float, float, float, float] = _WALL_RGBA,
) -> None:
  """Wrap every sub-terrain of ``gen`` with InstinctMJ-parkour boundary walls.

  Each terrain patch gets one box wall per side, independently present with
  probability ``wall_prob[i]`` (default matches the InstinctMJ G1 parkour
  terrain: 30% per side, 5 m tall, 5 cm thick).  Call this AFTER all
  ``dataclasses.replace`` steps on ``gen``: ``replace`` builds a fresh
  dataclass instance and would drop the wrapped ``function`` from new
  instances.
  """
  for sub_cfg in gen.sub_terrains.values():
    _wrap_sub_terrain_with_walls(
      sub_cfg,
      patch_size=gen.size,
      wall_prob=wall_prob,
      wall_height=wall_height,
      wall_thickness=wall_thickness,
      wall_rgba=wall_rgba,
    )


def parkour_terrain_generator_cfg(
  *,
  include_boxes: bool = True,
  play: bool = False,
) -> TerrainGeneratorCfg:
  """Return a fresh, curriculum-enabled Yidong terrain generator config."""

  rough_kwargs = {
    "proportion": 0.10,
    "noise_range": (0.0, 0.10),
    "noise_step": 0.02,
    "horizontal_scale": 0.10,
    "vertical_scale": 0.005,
    "border_width": 1.0,
    "flat_patch_sampling": _target_patches(),
  }
  # ``scale_with_difficulty`` is available in newer mjlab checkouts.  Keep
  # the configuration importable with the repository's declared mjlab 1.2.0,
  # where the native generator always uses its configured noise range.
  if "scale_with_difficulty" in signature(HfRandomUniformTerrainCfg).parameters:
    rough_kwargs["scale_with_difficulty"] = True
  rough = HfRandomUniformTerrainCfg(
    **rough_kwargs,
  )
  rough_stand = replace(rough, proportion=0.10)
  gaps = SquareGapsTerrainCfg(
    proportion=0.20,
    gap_distance_range=(0.1, 0.45),
    gap_depth=(0.3, 0.45),
    platform_width=2.5,
    border_width=1.0,
    flat_patch_sampling=_target_patches(x_range=(3.0, 3.7), y_range=(0.0, 0.0)),
  )
  stairs = BoxPyramidStairsTerrainCfg(
    proportion=0.30,
    step_height_range=(0.05, 0.23),
    step_width=0.35,
    platform_width=2.5,
    border_width=1.0,
    flat_patch_sampling=_target_patches(x_range=(3.0, 3.7), y_range=(0.0, 0.0)),
  )
  stairs_inv = BoxInvertedPyramidStairsTerrainCfg(
    proportion=0.30,
    step_height_range=(0.05, 0.23),
    step_width=0.35,
    platform_width=2.5,
    border_width=1.0,
    flat_patch_sampling=_target_patches(x_range=(3.0, 3.7), y_range=(0.0, 0.0)),
  )
  boxes = HfDiscreteObstaclesTerrainCfg(
    proportion=0.10,
    obstacle_height_mode="fixed",
    obstacle_width_range=(0.8, 1.5),
    obstacle_height_range=(0.05, 0.45),
    num_obstacles=20,
    platform_width=1.5,
    horizontal_scale=0.10,
    vertical_scale=0.005,
    border_width=1.0,
    flat_patch_sampling=_target_patches(),
  )
  dense_boxes = replace(
    boxes,
    proportion=0.10,
    obstacle_width_range=(0.30, 0.50),
    num_obstacles=120,
  )
  slope_inv = HfPyramidSlopedTerrainCfg(
    proportion=0.10,
    slope_range=(0.0, 0.7),
    platform_width=1.5,
    border_width=1.0,
    inverted=True,
    flat_patch_sampling=_target_patches(),
  )

  terrains = {
    "perlin_rough": rough,
    "perlin_rough_stand": rough_stand,
    "square_gaps": gaps,
    "pyramid_stairs": stairs,
    "pyramid_stairs_inv": stairs_inv,
    "hf_pyramid_slope_inv": slope_inv,
  }
  if include_boxes:
    terrains["boxes"] = boxes
    terrains["dense_boxes"] = dense_boxes

  generator = TerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=3.0,
    num_rows=4 if play else 10,
    num_cols=10 if play else 20,
    curriculum=True,
    add_lights=True,
    sub_terrains=terrains,
  )
  return generator


def parkour_terrain_cfg(*, include_boxes: bool = True, play: bool = False) -> TerrainEntityCfg:
  """Return the scene terrain entity for a Yidong parkour environment."""

  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=parkour_terrain_generator_cfg(
      include_boxes=include_boxes,
      play=play,
    ),
    max_init_terrain_level=5,
  )


# ---------------------------------------------------------------------------
# InstinctMJ/G1-compatible terrain preset
# ---------------------------------------------------------------------------

def _g1_patch(*, x_range: tuple[float, float] = (-1e6, 1e6),
              y_range: tuple[float, float] = (-1e6, 1e6),
              radii: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)) -> dict:
  """Use the same multi-radius, 50-candidate flat-patch search as G1."""
  return {
    "target": FlatPatchSamplingCfg(
      num_patches=50,
      patch_radius=list(radii),
      max_height_diff=0.05,
      x_range=x_range,
      y_range=y_range,
    )
  }


def _g1_perlin(noise_scale: float = 0.05) -> PerlinPlaneTerrainCfg:
  return PerlinPlaneTerrainCfg(
    noise_scale=noise_scale,
    noise_frequency=20,
    fractal_octaves=2,
    fractal_lacunarity=2.0,
    fractal_gain=0.25,
    centering=True,
  )


G1_PARKOUR_DEFAULT_PROPORTIONS = {
  "perlin_rough": 0.95,
  "perlin_rough_stand": 0.05,
  "square_gaps": 0.00,
  "pyramid_stairs": 0.00,
  "pyramid_stairs_high": 0.00,
  "pyramid_stairs_inv": 0.00,
  "pyramid_stairs_inv_high": 0.00,
  "boxes": 0.00,
  "dense_boxes": 0.00,
  "hf_pyramid_slope_inv": 0.00,
}


def g1_parkour_terrain_generator_cfg(
  *,
  play: bool = False,
  proportions: dict[str, float] | None = None,
) -> FiledTerrainGeneratorCfg:
  """Build the exact InstinctMJ G1 parkour terrain generator.

  This deliberately uses the copied InstinctMJ ``FiledTerrainGenerator`` and
  Perlin height-field configs.  Consequently the V1 task shares the G1
  0.07/0.005 discretization, noise synthesis, obstacle construction and
  nearest-valid flat-patch fallback instead of approximating them with mjlab's
  native generators.
  """
  wall = {"wall_prob": [0.0, 0.0, 0.0, 0.0] if play else [0.3, 0.3, 0.3, 0.3],
          "wall_height": 5.0, "wall_thickness": 0.05}
  target_center = {"x_range": (3.7, 3.7), "y_range": (-0.0, 0.0)}

  terrains = {
    "perlin_rough": PerlinPlaneTerrainCfg(
      proportion=0.50, noise_scale=[0.0, 0.1], noise_frequency=20,
      fractal_octaves=2, fractal_lacunarity=2.0, fractal_gain=0.25,
      centering=True, border_width=1.0, flat_patch_sampling=_g1_patch(), **wall,
    ),
    "perlin_rough_stand": PerlinPlaneTerrainCfg(
      proportion=0.05, noise_scale=[0.0, 0.1], noise_frequency=20,
      fractal_octaves=2, fractal_lacunarity=2.0, fractal_gain=0.25,
      centering=True, border_width=1.0, flat_patch_sampling=_g1_patch(), **wall,
    ),
    "square_gaps": PerlinSquareGapTerrainCfg(
      proportion=0.30, gap_distance_range=(0.1, 0.7), gap_depth=(0.4, 0.6),
      platform_width=2.5, border_width=1.0,
      flat_patch_sampling=_g1_patch(**target_center), **wall,
    ),
    "pyramid_stairs": PerlinPyramidStairsTerrainCfg(
      proportion=0.00, step_height_range=(0.05, 0.23), step_width=0.35,
      platform_width=2.5, border_width=1.0, perlin_cfg=_g1_perlin(),
      flat_patch_sampling=_g1_patch(**target_center), **wall,
    ),
    "pyramid_stairs_high": PerlinPyramidStairsTerrainCfg(
      proportion=0.00, step_height_range=(0.05, 0.45), step_width=1.54,
      platform_width=4.0, border_width=1.0, perlin_cfg=_g1_perlin(),
      flat_patch_sampling=_g1_patch(**target_center), **wall,
    ),
    "pyramid_stairs_inv": PerlinInvertedPyramidStairsTerrainCfg(
      proportion=0.00, step_height_range=(0.05, 0.23), step_width=0.35,
      platform_width=2.5, border_width=1.0, perlin_cfg=_g1_perlin(),
      flat_patch_sampling=_g1_patch(**target_center), **wall,
    ),
    "pyramid_stairs_inv_high": PerlinInvertedPyramidStairsTerrainCfg(
      proportion=0.00, step_height_range=(0.05, 0.45), step_width=1.54,
      platform_width=4.0, border_width=1.0, perlin_cfg=_g1_perlin(),
      flat_patch_sampling=_g1_patch(**target_center), **wall,
    ),
    "boxes": PerlinDiscreteObstaclesTerrainCfg(
      proportion=0.00, num_obstacles=20, obstacle_height_mode="fixed",
      obstacle_width_range=(0.8, 1.5), obstacle_height_range=(0.05, 0.45),
      platform_width=1.5, border_width=1.0, perlin_cfg=_g1_perlin(),
      flat_patch_sampling=_g1_patch(), **wall,
    ),
    "dense_boxes": PerlinDiscreteObstaclesTerrainCfg(
      proportion=0.00, num_obstacles=120, obstacle_height_mode="fixed",
      obstacle_width_range=(0.30, 0.50), obstacle_height_range=(0.05, 0.45),
      platform_width=1.5, border_width=1.0, perlin_cfg=_g1_perlin(),
      flat_patch_sampling=_g1_patch(radii=(0.05, 0.10, 0.15)), **wall,
    ),
    "hf_pyramid_slope_inv": PerlinInvertedPyramidSlopedTerrainCfg(
      proportion=0.15, slope_range=(0.0, 0.7), platform_width=1.5,
      border_width=1.0, perlin_cfg=_g1_perlin(noise_scale=0.0),
      flat_patch_sampling=_g1_patch(), **wall,
    ),
  }
  effective_proportions = (
    G1_PARKOUR_DEFAULT_PROPORTIONS if proportions is None else proportions
  )
  unknown = set(effective_proportions) - set(terrains)
  if unknown:
    raise ValueError(f"Unknown G1 parkour terrain types: {sorted(unknown)}")
  for name, proportion in effective_proportions.items():
    if proportion < 0.0:
      raise ValueError(f"Terrain proportion for {name!r} must be non-negative")
    terrains[name].proportion = float(proportion)
  # terrains = {
  #   "perlin_rough": PerlinPlaneTerrainCfg(
  #     proportion=0.05, noise_scale=[0.0, 0.1], noise_frequency=20,
  #     fractal_octaves=2, fractal_lacunarity=2.0, fractal_gain=0.25,
  #     centering=True, border_width=1.0, flat_patch_sampling=_g1_patch(), **wall,
  #   ),
  #   "perlin_rough_stand": PerlinPlaneTerrainCfg(
  #     proportion=0.05, noise_scale=[0.0, 0.1], noise_frequency=20,
  #     fractal_octaves=2, fractal_lacunarity=2.0, fractal_gain=0.25,
  #     centering=True, border_width=1.0, flat_patch_sampling=_g1_patch(), **wall,
  #   ),
  #   "square_gaps": PerlinSquareGapTerrainCfg(
  #     proportion=0.10, gap_distance_range=(0.1, 0.7), gap_depth=(0.4, 0.6),
  #     platform_width=2.5, border_width=1.0,
  #     flat_patch_sampling=_g1_patch(**target_center), **wall,
  #   ),
  #   "pyramid_stairs": PerlinPyramidStairsTerrainCfg(
  #     proportion=0.15, step_height_range=(0.05, 0.23), step_width=0.35,
  #     platform_width=2.5, border_width=1.0, perlin_cfg=_g1_perlin(),
  #     flat_patch_sampling=_g1_patch(**target_center), **wall,
  #   ),
  #   "pyramid_stairs_high": PerlinPyramidStairsTerrainCfg(
  #     proportion=0.10, step_height_range=(0.05, 0.45), step_width=1.54,
  #     platform_width=4.0, border_width=1.0, perlin_cfg=_g1_perlin(),
  #     flat_patch_sampling=_g1_patch(**target_center), **wall,
  #   ),
  #   "pyramid_stairs_inv": PerlinInvertedPyramidStairsTerrainCfg(
  #     proportion=0.15, step_height_range=(0.05, 0.23), step_width=0.35,
  #     platform_width=2.5, border_width=1.0, perlin_cfg=_g1_perlin(),
  #     flat_patch_sampling=_g1_patch(**target_center), **wall,
  #   ),
  #   "pyramid_stairs_inv_high": PerlinInvertedPyramidStairsTerrainCfg(
  #     proportion=0.10, step_height_range=(0.05, 0.45), step_width=1.54,
  #     platform_width=4.0, border_width=1.0, perlin_cfg=_g1_perlin(),
  #     flat_patch_sampling=_g1_patch(**target_center), **wall,
  #   ),
  #   "boxes": PerlinDiscreteObstaclesTerrainCfg(
  #     proportion=0.10, num_obstacles=20, obstacle_height_mode="fixed",
  #     obstacle_width_range=(0.8, 1.5), obstacle_height_range=(0.05, 0.45),
  #     platform_width=1.5, border_width=1.0, perlin_cfg=_g1_perlin(),
  #     flat_patch_sampling=_g1_patch(), **wall,
  #   ),
  #   "dense_boxes": PerlinDiscreteObstaclesTerrainCfg(
  #     proportion=0.10, num_obstacles=120, obstacle_height_mode="fixed",
  #     obstacle_width_range=(0.30, 0.50), obstacle_height_range=(0.05, 0.45),
  #     platform_width=1.5, border_width=1.0, perlin_cfg=_g1_perlin(),
  #     flat_patch_sampling=_g1_patch(radii=(0.05, 0.10, 0.15)), **wall,
  #   ),
  #   "hf_pyramid_slope_inv": PerlinInvertedPyramidSlopedTerrainCfg(
  #     proportion=0.00, slope_range=(0.0, 0.7), platform_width=1.5,
  #     border_width=1.0, perlin_cfg=_g1_perlin(noise_scale=0.0),
  #     flat_patch_sampling=_g1_patch(), **wall,
  #   ),
  # }
  generator = FiledTerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=3.0,
    num_rows=4 if play else 10,
    num_cols=10 if play else 20,
    horizontal_scale=0.07,
    vertical_scale=0.005,
    slope_threshold=1.0,
    curriculum=True,
    add_lights=True,
    sub_terrains=terrains,
  )
  if not play:
    generator.virtual_obstacles = {
      "edges": GreedyconcatEdgeCylinderCfg(
        cylinder_radius=0.05,
        min_points=2,
        component_workers=0,
        merge_collinear_gap=0.09,
        merge_collinear_angle_threshold=30.0,
        merge_collinear_line_distance=0.04,
      )
    }
  return generator
