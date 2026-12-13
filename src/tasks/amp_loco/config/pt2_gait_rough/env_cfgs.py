"""PT2_gait with the stair task's terrain curriculum and terrain-relative heights."""

from copy import deepcopy
from dataclasses import replace
from math import atan, radians, tan

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxRandomSpreadTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    TerrainEntityCfg,
)
from mjlab.terrains.config import ROUGH_TERRAINS_CFG

from src.instinct_mj.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg
from src.assets.robots.pt2.pt2_constants import PT2_JOINT_NAMES
from src.tasks.amp_loco import mdp
from .gait_base.env_cfgs import (
    _recovery_state_masks,
    _zero_reward_during_delay,
    pt2_gait_env_cfg,
)
from src.tasks.amp_loco.parkour.terrain import g1_parkour_terrain_generator_cfg
from src.tasks.amp_loco.parkour.mdp import tracking_exp_vel

from . import terrain_mdp
from .rewards import feet_contact_force_excess
from .pickup import (
    apply_compliant_pickup,
    pickup_joint_position_error,
    push_outside_pickup,
)

MAX_INIT_TERRAIN_LEVEL = 1
TERRAIN_LIN_VEL_THRESHOLD = (0.3, 0.6)

TERRAIN_PROPORTIONS = {
    "flat": 0.25,
    "perlin_rough": 0.25,
    "hf_pyramid_slope": 0.20,
    "hf_pyramid_slope_inv": 0.20,
    "discrete_steps": 0.10,
}
RECOVERY_JOINT_VELOCITY_WEIGHT = -0.05
RECOVERY_JOINT_COST_MULTIPLIER = 2.0
# Reference pickup_quiet: outer weight -4.0 times joint-position factor 8.0.
PICKUP_JOINT_POSITION_WEIGHT = -32.0
FEET_CONTACT_FORCE_WEIGHT = -1.0
FEET_CONTACT_FORCE_MAX_RATIO = 1.5


class PT2GaitPyramidSlopeCfg(HfPyramidSlopedTerrainCfg):
    """Interpolate slope angle with a midpoint at row 5 of the ten-row curriculum."""

    def function(self, difficulty, spec, rng):
        minimum_angle, maximum_angle = map(atan, self.slope_range)
        angle = np.interp(
            difficulty,
            (0.0, 5.0 / 9.0, 1.0),
            (minimum_angle, (minimum_angle + maximum_angle) / 2.0, maximum_angle),
        )
        gradient = tan(angle)
        tile_cfg = replace(self, slope_range=(gradient, gradient))
        return HfPyramidSlopedTerrainCfg.function(tile_cfg, difficulty, spec, rng)


class PT2GaitDiscreteStepsCfg(BoxRandomSpreadTerrainCfg):
    """Scatter single-height steps around a flat spawn area."""

    def function(self, difficulty, spec, rng):
        minimum_height, maximum_height = self.box_height_range
        height = minimum_height + difficulty * (maximum_height - minimum_height)
        if height == 0.0:
            return BoxFlatTerrainCfg(size=self.size).function(difficulty, spec, rng)
        # The base generator scales box height and count by difficulty. Fix its
        # difficulty at 1 so only the explicit height interpolation applies.
        tile_cfg = replace(self, box_height_range=(height, height))
        return BoxRandomSpreadTerrainCfg.function(tile_cfg, 1.0, spec, rng)


def pt2_gait_rough_terrain_generator_cfg(
    *, play: bool = False
) -> FiledTerrainGeneratorCfg:
    """Build the flat, rough, pyramid slope, and discrete step curriculum."""
    generator = g1_parkour_terrain_generator_cfg(play=play)
    rough = generator.sub_terrains["perlin_rough"]
    terrains = {
        "flat": replace(rough, noise_scale=[0.0, 0.0]),
        "perlin_rough": rough,
    }
    for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
        slope = PT2GaitPyramidSlopeCfg(**vars(ROUGH_TERRAINS_CFG.sub_terrains[name]))
        slope.slope_range = (0.0, tan(radians(20.0)))
        slope.horizontal_scale = generator.horizontal_scale
        slope.vertical_scale = generator.vertical_scale
        terrains[name] = slope
    terrains["discrete_steps"] = PT2GaitDiscreteStepsCfg(
        num_boxes=30,
        box_width_range=(0.35, 0.70),
        box_length_range=(0.35, 0.70),
        box_height_range=(0.0, 0.10),
        box_yaw_range=(0.0, 0.0),
        platform_width=1.5,
    )
    for name, proportion in TERRAIN_PROPORTIONS.items():
        terrains[name].proportion = proportion
    generator.sub_terrains = terrains
    generator.num_cols = len(terrains)
    # This task keeps PT2_gait's proprioceptive policy and has no edge sensors.
    generator.virtual_obstacles = {}
    return generator


def _scale_cost_during_recovery(env, *, cost_func, multiplier, **params) -> torch.Tensor:
    cost = cost_func(env, **params)
    if getattr(env, "_delay_reward_mask", None) is None:
        return cost
    fallen, lifted = _recovery_state_masks(env)
    return torch.where(fallen | lifted, cost * multiplier, cost)


def stand_joint_vel_l2(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize joint motion only when both planar and yaw commands are near zero."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    standing = (
        torch.linalg.vector_norm(command[:, :2], dim=1) < command_threshold
    ) & (command[:, 2].abs() < command_threshold)
    joint_vel = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return joint_vel.square().sum(dim=1) * standing.float()


def pt2_gait_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = pt2_gait_env_cfg(play=play)
    # Capture short foot impacts throughout all eight physics substeps.
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.history_length = cfg.decimation
    cfg.rewards["feet_contact_force_excess"] = RewardTermCfg(
        func=feet_contact_force_excess,
        weight=FEET_CONTACT_FORCE_WEIGHT,
        params={
            "sensor_name": "feet_ground_contact",
            "asset_cfg": SceneEntityCfg("robot"),
            "max_force_ratio": FEET_CONTACT_FORCE_MAX_RATIO,
        },
    )
    # Keep the original fixed 5% airborne subset, replacing only its pickup.
    lift = cfg.events["airborne_delay_reset"]
    if play:
        cfg.events.pop("airborne_delay_reset")
    else:
        lift.func = apply_compliant_pickup
        lift.params.pop("force_range")
        lift.params.update(
            env_ratio=0.05,
            lift_height_range_m=(0.25, 0.40),
            duration_s=(2.0, 3.5),
            cooldown_s=(8.0, 16.0),
        )
        cfg.events["push_robot"].func = push_outside_pickup
    # Strengthen body-frame roll-rate damping, keeping the inherited recovery mask.
    cfg.rewards["base_roll_ang_vel"].weight = -1.0
    cfg.rewards["stand_joint_vel_l2"] = RewardTermCfg(
        func=_zero_reward_during_delay(stand_joint_vel_l2),
        weight=-0.02,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "twist",
            "command_threshold": 0.05,
        },
    )
    cfg.rewards["recovery_joint_vel_l2"].weight = RECOVERY_JOINT_VELOCITY_WEIGHT
    cfg.rewards["pickup_joint_position_error"] = RewardTermCfg(
        func=pickup_joint_position_error,
        weight=PICKUP_JOINT_POSITION_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=PT2_JOINT_NAMES)},
    )
    for name in ("joint_acc_l2", "joint_pos_limits", "action_rate_l2"):
        term = cfg.rewards[name]
        term.params = {
            **term.params,
            "cost_func": term.func,
            "multiplier": RECOVERY_JOINT_COST_MULTIPLIER,
        }
        term.func = _scale_cost_during_recovery
    if not play:
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.5, 0.5),
            "y": (-0.25,0.25),
            "z": (-0.2, 0.2),
            "roll": (-0.26, 0.26),
            "pitch": (-0.26, 0.26),
            "yaw": (-0.39, 0.39),
        }
    # Keep actor/AMP inputs intact. The critic receives immediate simulator
    # root velocities in the body frame instead of delayed IMU observations.
    critic = cfg.observations["critic"]
    critic.terms = deepcopy(critic.terms)
    critic.terms["base_lin_vel"] = ObservationTermCfg(func=mdp.base_lin_vel)
    critic.terms["base_ang_vel"] = ObservationTermCfg(func=mdp.base_ang_vel)
    # Preserve inherited state histories, but use only the current terrain map.
    if critic.history_length is not None:
        for term in critic.terms.values():
            term.history_length = critic.history_length
            term.flatten_history_dim = critic.flatten_history_dim
        critic.history_length = None
    critic.terms["height_scan"] = ObservationTermCfg(
        func=terrain_mdp.local_terrain_height_grid,
        params={
            "x_points": terrain_mdp.HEIGHT_GRID_X,
            "y_points": terrain_mdp.HEIGHT_GRID_Y,
            "reference_height": terrain_mdp.HEIGHT_GRID_REFERENCE_HEIGHT,
        },
    )
    # 本任务独立调整两项速度跟踪；保留继承的计算函数和恢复期间奖励屏蔽。
    # weight 控制奖励强度，std 越小，对速度误差的要求越严格。
    linear_tracking = cfg.rewards["track_anchor_linear_velocity"]
    linear_tracking.weight = 3.0
    linear_tracking.params["std"] = 0.5
    angular_tracking = cfg.rewards["track_anchor_angular_velocity"]
    angular_tracking.weight = 2.0
    angular_tracking.params["std"] = 0.5

    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=pt2_gait_rough_terrain_generator_cfg(play=play),
        max_init_terrain_level=MAX_INIT_TERRAIN_LEVEL,
    )
    # Same tracking-based promotion/demotion as PT2_stairs / PT2_stair_v1,
    # with PT2_gait's unchanged command term name and velocity ranges.
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=tracking_exp_vel,
            params={
                "lin_vel_threshold": TERRAIN_LIN_VEL_THRESHOLD,
                "ang_vel_threshold": (0.0, 0.0),
                "command_name": "twist",
            },
        )
    }
    cfg.events["init_terrain_height_query"] = EventTermCfg(
        func=terrain_mdp.init_terrain_height_query,
        mode="startup",
    )
    # Run after both the default reset and the optional startup motion reset.
    cfg.events["reset_terrain_height"] = EventTermCfg(
        func=terrain_mdp.reset_root_height_on_terrain,
        mode="reset",
    )
    cfg.terminations["bad_base_height"] = TerminationTermCfg(
        func=terrain_mdp.root_height_below_terrain_minimum,
        params={"minimum_height": 0.25},
    )
    collision_termination = cfg.terminations.pop("self_collision")
    cfg.rewards["self_collisions"].params["force_threshold"] = collision_termination.params[
        "force_threshold"
    ]
    cfg.rewards["stand_base_height"].params[
        "ground_height_fn"
    ] = terrain_mdp.terrain_height
    cfg.terminations = {
        "non_finite_physics": TerminationTermCfg(func=mdp.non_finite_physics),
        **cfg.terminations,
    }
    cfg.events["init_delayed_reset"].params["immediate_termination_terms"] = ("non_finite_physics",)
    # The inherited clearance cost also used absolute world Z on flat ground.
    cfg.rewards["walk_swing_foot_clearance"].func = _zero_reward_during_delay(
        terrain_mdp.walk_swing_foot_clearance_terrain
    )
    # Landing tilt and airborne toe elevation follow the local support plane.
    cfg.rewards["flat_touchdown"].params[
        "ground_normal_fn"
    ] = terrain_mdp.terrain_normal
    # Remove disabled terms after all inherited reward overrides are applied.
    cfg.rewards = {
        name: term for name, term in cfg.rewards.items() if term.weight != 0.0
    }
    # The robot asset and mjlab terrain defaults contain mutable objects.
    return deepcopy(cfg)
