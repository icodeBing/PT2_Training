"""Configuration for the local volume-point sensor."""

from dataclasses import MISSING, dataclass, field

from mjlab.sensor import SensorCfg

from .points_generator_cfg import PointsGeneratorCfg
from .volume_points import VolumePoints


@dataclass(kw_only=True)
class VolumePointsCfg(SensorCfg):
  class_type: type = VolumePoints
  entity_name: str = ""
  body_names: str | list[str] = ".*"
  filter_prim_paths_expr: list[str] = field(default_factory=list)
  points_generator: PointsGeneratorCfg = MISSING
  debug_vis: bool = False
  visualizer_cfg: object | None = None

  def build(self) -> VolumePoints:
    return self.class_type(self)
