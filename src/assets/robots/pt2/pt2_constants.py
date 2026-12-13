"""PT2 humanoid robot constants.

The PT2 MJCF is based on the model that the UMR retargeting pipeline maps the
SMPL-X motions onto (``UMR/assets/pt2/pt2.xml``).  For AMP training we keep the
source kinematics and body names, exclude same-side knee/ankle-roll contacts,
and re-declare the actuators:

* ``kp`` matches the source MJCF actuator's ``forcerange`` magnitude,
* ``kd`` (damping) is ``kp / 10``,
* effort limits retain the existing training torque limits,
* joint armature follows the MOBO motor-type mapping.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg
from src import SRC_PATH


PT2_XML: Path = (
  SRC_PATH / "assets" / "robots" / "pt2" / "xmls" / "pt2.xml"
)
assert PT2_XML.exists()


PT2_JOINT_NAMES = (
  "waist_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_pitch_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_pitch_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_pitch_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_pitch_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
)


# Training output torque limits, configured independently of the PD gains.
PT2_SHOULDER_TORQUE_LIMIT = 15.0
PT2_UPPER_TORQUE_LIMIT = 6.0
PT2_LEG_TORQUE_LIMIT = 30.0
PT2_ANKLE_TORQUE_LIMIT = 15.0
PT2_WAIST_TORQUE_LIMIT = 36.0

# Base position gains match the source XML's actuator force ceilings.
_PT2_KP_BY_JOINT_EXPR = {
  "waist_yaw_joint": 36.0,
  ".*_shoulder_pitch_joint": 22.0,
  ".*_shoulder_roll_joint": 22.0,
  ".*_shoulder_yaw_joint": 22.0,
  ".*_elbow_pitch_joint": 22.0,
  ".*_hip_pitch_joint": 36.0,
  ".*_hip_roll_joint": 36.0,
  ".*_hip_yaw_joint": 36.0,
  ".*_knee_pitch_joint": 36.0,
  ".*_ankle_pitch_joint": 36.0,
  ".*_ankle_roll_joint": 36.0,
}

# kd = kp / 10 for every joint group.
PT2_DAMPING_RATIO = 10.0

# A full policy action commands this fraction of the joint range.
PT2_ACTION_SCALE_VALUE = 0.25

# Joint-side motor inertias, matching pt1/dittle08/mobo_constants.py (kg m^2).
PT2_ARMATURE_RP40C = 0.00000818
PT2_ARMATURE_RP50L = 0.00002615
PT2_ARMATURE_RP50H = 0.00005866
PT2_ARMATURE_RP70L = 0.00007297

_PT2_ARMATURE_BY_JOINT_EXPR = {
  ".*_shoulder_pitch_joint": PT2_ARMATURE_RP50L,
  ".*_shoulder_roll_joint": PT2_ARMATURE_RP50L,
  ".*_shoulder_yaw_joint": PT2_ARMATURE_RP40C,
  ".*_elbow_pitch_joint": PT2_ARMATURE_RP40C,
  ".*_ankle_pitch_joint": PT2_ARMATURE_RP50L,
  ".*_ankle_roll_joint": PT2_ARMATURE_RP50L,
  ".*_hip_yaw_joint": PT2_ARMATURE_RP50L,
  ".*_hip_pitch_joint": PT2_ARMATURE_RP50H,
  ".*_hip_roll_joint": PT2_ARMATURE_RP50H,
  ".*_knee_pitch_joint": PT2_ARMATURE_RP50H,
  "waist_yaw_joint": PT2_ARMATURE_RP70L,
}


def _pt2_actuator(
  target_names_expr: tuple[str, ...], torque_limit: float
) -> BuiltinPositionActuatorCfg:
  """Use XML-based PD gains with the existing training torque limit."""
  kp = _PT2_KP_BY_JOINT_EXPR[target_names_expr[0]]
  return BuiltinPositionActuatorCfg(
    target_names_expr=target_names_expr,
    stiffness=kp,
    damping=kp / PT2_DAMPING_RATIO,
    effort_limit=torque_limit,
    armature=_PT2_ARMATURE_BY_JOINT_EXPR[target_names_expr[0]],
  )


PT2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    _pt2_actuator(("waist_yaw_joint",), PT2_WAIST_TORQUE_LIMIT),
    _pt2_actuator((".*_shoulder_pitch_joint",), PT2_SHOULDER_TORQUE_LIMIT),
    _pt2_actuator((".*_shoulder_roll_joint",), PT2_SHOULDER_TORQUE_LIMIT),
    _pt2_actuator((".*_shoulder_yaw_joint",), PT2_UPPER_TORQUE_LIMIT),
    _pt2_actuator((".*_elbow_pitch_joint",), PT2_UPPER_TORQUE_LIMIT),
    _pt2_actuator((".*_hip_pitch_joint",), PT2_LEG_TORQUE_LIMIT),
    _pt2_actuator((".*_hip_roll_joint",), PT2_LEG_TORQUE_LIMIT),
    _pt2_actuator((".*_hip_yaw_joint",), PT2_LEG_TORQUE_LIMIT),
    _pt2_actuator((".*_knee_pitch_joint",), PT2_LEG_TORQUE_LIMIT),
    _pt2_actuator((".*_ankle_pitch_joint",), PT2_ANKLE_TORQUE_LIMIT),
    _pt2_actuator((".*_ankle_roll_joint",), PT2_ANKLE_TORQUE_LIMIT),
  ),
  soft_joint_pos_limit_factor=0.9,
)

PT2_ACTION_SCALE: dict[str, float] = {
  actuator.target_names_expr[0]: PT2_ACTION_SCALE_VALUE
  for actuator in PT2_ARTICULATION.actuators
}


# Requested default (standing) joint configuration.  The base height puts the
# flat soles roughly 2 mm above the ground for this pose.  Joints not listed
# fall back to the resolver default of 0.0; do not add a leading ``".*"`` entry,
# because ``resolve_expr`` uses the first matching pattern.
PT2_STANDING_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.417),
  joint_pos={
    "left_shoulder_roll_joint": -1.30,
    "left_elbow_pitch_joint": 0.45,
    "right_shoulder_roll_joint": 1.30,
    "right_elbow_pitch_joint": -0.45,
    "left_hip_pitch_joint": -0.12,
    "left_knee_pitch_joint": 0.24,
    "left_ankle_pitch_joint": 0.12,
    "right_hip_pitch_joint": -0.12,
    "right_knee_pitch_joint": 0.24,
    "right_ankle_pitch_joint": 0.12,
  },
  joint_vel={".*": 0.0},
)


# Each foot has seven longitudinal capsules fitted to the sole mesh.
# Match every capsule so they all receive foot friction and contact priority.
# ``.*_collision`` also selects numbered suffixes via prefix matching.
PT2_FOOT_GEOM_EXPR = r"^(left|right)_foot_collision_\d+$"

# Keep non-foot body contacts available for self-collision detection, but make
# them frictionless so a shin brushing the terrain cannot create large tangential
# impulses.  Visual mesh geoms stay disabled (contype=0 in the XML), hence
# ``disable_other_geoms=False``.
PT2_FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={PT2_FOOT_GEOM_EXPR: 3, ".*_collision": 1},
  priority={PT2_FOOT_GEOM_EXPR: 1},
  friction={PT2_FOOT_GEOM_EXPR: (0.6,)},
  solref=(0.01, 1.0),
  disable_other_geoms=False,
)


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, PT2_XML.parent / "meshes", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(PT2_XML))
  spec.assets = get_assets(spec.meshdir)
  # The PT2 MJCF ships its own ``<position>`` motors (kp=force limit, kd=kp/10).
  # The AMP articulation supplies the position actuators with these gains
  # and the training torque limits. Leaving both in the model would make the
  # XML motors fight the configured ones, so drop them here.
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  return spec


def get_pt2_robot_cfg() -> EntityCfg:
  """Return the PT2 entity configuration used by the AMP tasks."""
  if not PT2_XML.exists():
    raise FileNotFoundError(f"PT2 robot XML not found: {PT2_XML}")
  return EntityCfg(
    init_state=PT2_STANDING_KEYFRAME,
    collisions=(PT2_FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=PT2_ARTICULATION,
  )
