"""Compliant torso pickup for the rough task's fixed airborne subset."""

from __future__ import annotations

import math

import torch

from mjlab.envs.mdp.events import push_by_setting_velocity

from src.tasks.amp_loco.mdp.events import apply_vertical_lift


def pickup_joint_position_error(env, asset_cfg):
    """Mean squared deviation from nominal joint angles during pickup only."""
    data = env.scene[asset_cfg.name].data
    error = (
        data.joint_pos[:, asset_cfg.joint_ids]
        - data.default_joint_pos[:, asset_cfg.joint_ids]
    ).square().mean(dim=-1)
    runtime = getattr(env.termination_manager, "_runtime_delay_env_mask", None)
    if runtime is None:
        return torch.zeros_like(error)
    lifted = env._delay_reward_mask & runtime
    return torch.where(lifted, error, 0.0)


def push_outside_pickup(env, env_ids, velocity_range):
    """Keep velocity pushes from interrupting an externally supported pickup."""
    lift = env.event_manager.get_term_cfg("airborne_delay_reset").func
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids[~lift._active[env_ids]]
    if env_ids.numel():
        push_by_setting_velocity(env, env_ids, velocity_range)


class apply_compliant_pickup(apply_vertical_lift):
    """Use the reference pickup trajectory on a fixed, disjoint 5% subset.

    The inherited selector keeps the same environments across episode resets.
    Only its selection and random-sampling helpers are reused; support follows
    the reference pickup's mass-scaled vertical PD force and sinusoidal sway.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not isinstance(self._body_ids, list) or len(self._body_ids) != 1:
            raise ValueError("Pickup requires exactly one torso body.")
        self._lift_height_range = tuple(cfg.params["lift_height_range_m"])
        for name, bounds in (
            ("lift_height_range_m", self._lift_height_range),
            ("duration_s", self._duration_s),
            ("cooldown_s", self._cooldown_s),
        ):
            if (len(bounds) != 2 or not all(math.isfinite(v) for v in bounds)
                    or not 0.0 < bounds[0] <= bounds[1]):
                raise ValueError(f"{name} requires finite increasing positive bounds.")
        self.elapsed = torch.zeros(env.num_envs, device=env.device)
        self.duration = torch.zeros_like(self.elapsed)
        self.start_height = torch.zeros_like(self.elapsed)
        self.lift_height = torch.zeros_like(self.elapsed)
        self.sway_frequency = torch.zeros_like(self.elapsed)
        self.sway_phase = torch.zeros(env.num_envs, 2, device=env.device)
        self.sway_force = torch.zeros_like(self.sway_phase)
        self.sway_torque = torch.zeros_like(self.sway_phase)

    def _before_fall(self, env):
        # Evaluate current physics, including terrain-relative height, rather
        # than the preceding termination pass's cached predicates.
        fallen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for name in ("bad_orientation", "bad_base_height"):
            term = env.cfg.terminations[name]
            fallen |= term.func(env, **term.params)
        return ~fallen

    def _set_runtime_mask(self, env):
        manager = env.termination_manager
        runtime = self._active.clone()
        manager._runtime_delay_env_mask = runtime
        # Termination runs before rewards and before the next step event. Read
        # current contacts there too, so touchdown changes rewards this step.
        manager._runtime_delay_reward_mask_fn = self.reward_mask
        # Publishing the lift state must not erase another row's fallen window.
        combined = self.reward_mask() | (
            manager._delay_env_mask & (manager._delay_counters > 0)
        )
        env._delay_reward_mask = combined
        env.extras["delay_reward_mask"] = combined
        env.extras["airborne_delay_mask"] = runtime

    def reward_mask(self):
        """Reference pickup rewards apply only without two-foot ground contact.

        Support and termination protection remain active independently until
        the original duration/stable-touchdown conditions end the event.
        """
        env = self._env
        found = env.scene["feet_ground_contact"].data.found
        both_contact = found.reshape(env.num_envs, 2, -1).any(dim=-1).all(dim=-1)
        return self._active & ~both_contact & self._before_fall(env)

    def __call__(self, env, env_ids, **kwargs):
        del env_ids, kwargs
        self._select_envs(env)
        self.elapsed[self._active] += self._step_dt
        self._cooldown_remaining[~self._active] -= self._step_dt
        before_fall = self._before_fall(env)
        feet = env.scene["feet_ground_contact"].data
        contact = feet.found.reshape(env.num_envs, 2, -1).any(dim=-1)
        stable = contact.all(dim=-1)
        if feet.current_contact_time is not None:
            stable &= (
                feet.current_contact_time.reshape(env.num_envs, 2, -1).amax(dim=-1)
                >= 0.04
            ).all(dim=-1)
        expired = self._active & (
            ((self.elapsed >= self.duration) & stable) | ~before_fall
        )
        expired_ids = expired.nonzero(as_tuple=False).flatten()
        self._clear_force(expired_ids)
        self._active[expired_ids] = False
        self._cooldown_remaining[expired_ids] = self._sample(
            self._cooldown_s, len(expired_ids)
        )

        eligible = (
            self._selected & ~self._active & before_fall
            & (self._cooldown_remaining <= 0.0)
        )
        ids = eligible.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self._active[ids] = True
            self.elapsed[ids] = 0.0
            self.duration[ids] = self._sample(self._duration_s, len(ids))
            self.start_height[ids] = self._asset.data.root_link_pos_w[ids, 2]
            self.lift_height[ids] = self._sample(self._lift_height_range, len(ids))
            self.sway_frequency[ids] = self._sample((0.45, 0.9), len(ids))
            self.sway_phase[ids] = torch.rand(len(ids), 2, device=env.device) * (2 * math.pi)
            self.sway_force[ids] = torch.empty(len(ids), 2, device=env.device).uniform_(-12, 12)
            self.sway_torque[ids] = torch.empty(len(ids), 2, device=env.device).uniform_(-0.6, 0.6)
        self._write_support(env, self._active.nonzero(as_tuple=False).flatten())
        self._set_runtime_mask(env)

    def _write_support(self, env, env_ids):
        if env_ids.numel() == 0:
            return
        asset = self._asset
        elapsed = self.elapsed[env_ids]
        duration = self.duration[env_ids]
        ramp = torch.minimum(torch.full_like(duration, 0.45), duration * 0.22)
        rise_phase = (elapsed / ramp).clamp(0.0, 1.0)
        rise = rise_phase.square() * (3.0 - 2.0 * rise_phase)
        rise_velocity = (
            self.lift_height[env_ids]
            * (6.0 * rise_phase - 6.0 * rise_phase.square()) / ramp
        )
        lower_phase = ((elapsed - (duration - ramp)) / ramp).clamp(0.0, 1.0)
        lower = lower_phase.square() * (3.0 - 2.0 * lower_phase)
        lower_velocity = -(
            self.lift_height[env_ids]
            * (6.0 * lower_phase - 6.0 * lower_phase.square()) / ramp
        )
        lowering = elapsed > (duration - ramp)
        fraction = torch.where(lowering, 1.0 - lower, rise)
        target_velocity = torch.where(lowering, lower_velocity, rise_velocity)
        target_height = self.start_height[env_ids] + self.lift_height[env_ids] * fraction

        mass = env.sim.model.body_mass[
            env_ids[:, None], asset.indexing.body_ids[None, :]
        ].sum(dim=1)
        gravity = abs(float(env.cfg.sim.mujoco.gravity[2]))
        position = asset.data.root_link_pos_w[env_ids, 2]
        velocity = asset.data.root_link_lin_vel_w[env_ids, 2]
        acceleration = (
            gravity + 18.0 * (target_height - position)
            + 8.0 * (target_velocity - velocity)
        ).clamp(min=0.0, max=2.2 * gravity)
        force_z = mass * acceleration
        angle = (
            (2.0 * math.pi * self.sway_frequency[env_ids] * elapsed)[:, None]
            + self.sway_phase[env_ids]
        )
        force_x = self.sway_force[env_ids, 0] * torch.sin(angle[:, 0])
        force_y = self.sway_force[env_ids, 1] * torch.sin(angle[:, 1])
        torque_x = self.sway_torque[env_ids, 0] * torch.sin(angle[:, 1])
        torque_y = self.sway_torque[env_ids, 1] * torch.sin(angle[:, 0])
        forces = torch.stack((force_x, force_y, force_z), dim=-1)[:, None, :]
        torques = torch.stack((torque_x, torque_y, torch.zeros_like(torque_x)), dim=-1)[:, None, :]
        asset.write_external_wrench_to_sim(
            forces, torques, env_ids=env_ids, body_ids=self._body_ids,
        )

    def reset(self, env_ids=None):
        ids = torch.arange(self._active.numel(), device=self._active.device)
        if env_ids is not None:
            ids = ids[env_ids]
        self._clear_force(ids[self._active[ids]])
        self._active[ids] = False
        self.elapsed[ids] = 0.0
        self.duration[ids] = 0.0
        self._cooldown_remaining[ids] = self._sample(self._cooldown_s, len(ids))
        self._set_runtime_mask(self._env)
