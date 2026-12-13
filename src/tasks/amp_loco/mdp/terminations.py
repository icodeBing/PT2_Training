from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.termination_manager import TerminationManager

from src.tasks.velocity.mdp.terminations import illegal_contact

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def vertical_lift_finished(env: ManagerBasedRlEnv, event_name: str) -> torch.Tensor:
    """Truncate after the last step with lift force, before simulating release."""
    events = env.event_manager
    if event_name not in events.active_terms.get("step", ()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return events.get_term_cfg(event_name).func.finished_this_step()


def illegal_contact_outside_delayed_reset(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_threshold: float = 10.0,
    fall_termination_terms: tuple[str, ...] = ("bad_orientation", "bad_base_height"),
) -> torch.Tensor:
    """Ignore contact failures during fallen and lifted recovery windows.

    Evaluate the current fall predicates instead of the previous step's delay
    mask, so a fall and contact in the same step cannot bypass recovery. A
    fixed delay environment that is still upright keeps normal contact resets.
    Contact penalties are computed separately and remain active.
    """
    collision = illegal_contact(env, sensor_name, force_threshold)
    manager = getattr(env, "termination_manager", None)
    if getattr(manager, "_max_delay_steps", 0) <= 0:
        return collision

    recovery = torch.zeros_like(collision)
    runtime_mask = getattr(manager, "_runtime_delay_env_mask", None)
    if isinstance(runtime_mask, torch.Tensor):
        recovery |= runtime_mask

    fixed_mask = getattr(manager, "_delay_env_mask", None)
    if isinstance(fixed_mask, torch.Tensor):
        fallen = torch.zeros_like(collision)
        for name in fall_termination_terms:
            term = manager.get_term_cfg(name)
            fallen |= term.func(env, **term.params)
        recovery |= fixed_mask & fallen

    return collision & ~recovery


def non_finite_physics(
    env: ManagerBasedRlEnv,
    abs_limits: dict[str, float] | None = None,
) -> torch.Tensor:
    """Terminate environments with invalid or explosive MuJoCo state values.

    The termination manager evaluates this term before mjlab's per-environment
    auto-reset. The mask is also exposed through ``env.extras`` so the runner can
    discard the corresponding PPO and AMP transition.

    ``abs_limits`` is optional for backwards compatibility with tasks that only
    need a NaN/Inf guard.  Tasks with difficult contact dynamics can provide
    per-field finite limits; those rows are treated exactly like non-finite rows
    and are excluded from learning by the finite-safe AMP runner.

    The limits must be *explosion*-scale, not *impact*-scale.  A foot landing on
    a stair edge at 1 m/s is stopped within a 0.0025 s physics step, which is
    already ~400 m/s^2 of linear and thousands of rad/s^2 of joint acceleration;
    ``qacc_warmstart`` is the solver's warm-start guess and routinely reaches
    large values in contact-rich scenes without anything being wrong.  Calibrating
    the limits to "normal PT2 values" therefore flags ordinary stair contacts as
    explosions: PT2_stairs at 1e2/1e3/1e3/1e4 reported ~33% of 3072 environments
    as out-of-range at *every* step, from iteration 0, and dropped ~24k of ~74k
    transitions per iteration.
    """
    data = env.sim.data
    non_finite = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    out_of_range = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    out_of_range_by_field: dict[str, torch.Tensor] = {}
    # Per-env detail for the bad-data recorder: which field flagged a row and
    # how large the offending value actually was.
    field_invalid: dict[str, torch.Tensor] = {}
    field_max_abs: dict[str, torch.Tensor] = {}
    for field_name in ("qpos", "qvel", "qacc", "qacc_warmstart", "sensordata"):
        field = getattr(data, field_name, None)
        if field is None:
            continue
        field_rows = field.reshape(env.num_envs, -1)
        finite_rows = torch.isfinite(field_rows).all(dim=1)
        non_finite |= ~finite_rows
        limit = None if abs_limits is None else abs_limits.get(field_name)
        invalid_rows = ~finite_rows
        if limit is not None:
            field_out_of_range = (
                torch.isfinite(field_rows)
                & (torch.abs(field_rows) > float(limit))
            ).any(dim=1)
            out_of_range |= field_out_of_range
            out_of_range_by_field[field_name] = field_out_of_range
            invalid_rows = invalid_rows | field_out_of_range
        field_invalid[field_name] = invalid_rows
        if bool(invalid_rows.any()):
            field_max_abs[field_name] = torch.abs(field_rows).amax(dim=1)

    invalid = non_finite | out_of_range

    log = env.extras.setdefault("log", {})
    log["Metrics/non_finite_physics_envs"] = non_finite.sum().to(dtype=torch.float32)
    log["Metrics/large_physics_envs"] = out_of_range.sum().to(dtype=torch.float32)
    log["Metrics/invalid_physics_envs"] = invalid.sum().to(dtype=torch.float32)
    # Per-field counters: a single aggregate number cannot tell which limit is
    # firing, which is exactly what hid the stair-contact false positives.
    for field_name, field_mask in out_of_range_by_field.items():
        log[f"Metrics/large_physics_{field_name}_envs"] = field_mask.sum().to(
            dtype=torch.float32
        )
    env.extras["non_finite_transition_mask"] = invalid
    # Detailed per-field/per-env report consumed by the runner's bad-data
    # recorder.  It is dropped again as soon as every row is healthy so a
    # later failure cannot read a stale report.
    if bool(invalid.any()):
        env.extras["non_finite_physics_detail"] = {
            "fields": {
                name: mask.nonzero(as_tuple=False).flatten()
                for name, mask in field_invalid.items()
                if bool(mask.any())
            },
            "max_abs": {
                name: field_max_abs[name][field_invalid[name]]
                for name in field_max_abs
            },
        }
    else:
        env.extras.pop("non_finite_physics_detail", None)
    return invalid


class DelayedTerminationManager(TerminationManager):
    """TerminationManager subclass that delays reset for a subset of envs.

    For delay envs, when a termination is triggered the reset signal is
    suppressed and a counter starts incrementing. Once the counter reaches
    ``max_delay_steps``, the reset signal is released and the counter resets.
    Terms in ``immediate_termination_terms`` always bypass this delay.
    """

    def __init__(
        self,
        base: TerminationManager,
        delay_env_mask: torch.Tensor,
        max_delay_steps: int,
        immediate_termination_terms: tuple[str, ...] = (),
    ) -> None:
        unknown = set(immediate_termination_terms) - set(base.active_terms)
        if unknown:
            raise ValueError(f"Unknown immediate termination terms: {sorted(unknown)}")
        # Steal all internal state from the base manager (avoid re-init).
        self.__dict__.update(base.__dict__)
        self._delay_env_mask = delay_env_mask          # (num_envs,) bool
        self._runtime_delay_env_mask = torch.zeros_like(delay_env_mask)
        self._delay_counters = torch.zeros_like(delay_env_mask, dtype=torch.long)
        self._max_delay_steps = max_delay_steps
        self._immediate_termination_terms = immediate_termination_terms

    def compute(self) -> torch.Tensor:
        dones = super().compute()  # fills _truncated_buf, _terminated_buf

        if self._max_delay_steps <= 0:
            self._env._delay_reward_mask = torch.zeros_like(self._delay_env_mask)
            self._env.extras["delay_reward_mask"] = self._env._delay_reward_mask
            return dones

        # For delay envs that just got a done signal, increment counter.
        runtime_mask = getattr(self, "_runtime_delay_env_mask", None)
        if not isinstance(runtime_mask, torch.Tensor):
            runtime_mask = torch.zeros_like(self._delay_env_mask)
        immediate_dones = torch.zeros_like(dones)
        for name in getattr(self, "_immediate_termination_terms", ()):
            immediate_dones |= self.get_term(name)
        delay_mask = (self._delay_env_mask | runtime_mask) & ~immediate_dones
        delay_and_done = delay_mask & dones
        self._delay_counters[delay_and_done] += 1

        # Delay envs whose counter hasn't reached threshold: suppress reset.
        not_ready = delay_and_done & (self._delay_counters < self._max_delay_steps)
        # self._truncated_buf[not_ready] = False
        self._terminated_buf[not_ready] = False

        # Delay envs whose counter reached threshold: allow reset, clear counter.
        ready = delay_and_done & (self._delay_counters >= self._max_delay_steps)
        self._delay_counters[ready] = 0

        # Clear counters for delay envs that are NOT done (env recovered on its own).
        self._delay_counters[delay_mask & ~dones] = 0
        # A runtime disturbance may end while the robot is still marked done;
        # do not carry that partial counter into a later lift episode.
        self._delay_counters[~delay_mask] = 0

        # A pickup can retain support/reset protection after touchdown while
        # restoring locomotion rewards. Other tasks keep their existing mask.
        reward_mask_fn = getattr(self, "_runtime_delay_reward_mask_fn", None)
        runtime_reward_mask = runtime_mask if reward_mask_fn is None else reward_mask_fn()
        active_delay = (
            (self._delay_env_mask & (self._delay_counters > 0)) | runtime_reward_mask
        ) & ~immediate_dones
        self._env._delay_reward_mask = active_delay
        self._env.extras["delay_reward_mask"] = active_delay

        return self._truncated_buf | self._terminated_buf

    def reset(self, env_ids: torch.Tensor | slice | None = None):
        info = super().reset(env_ids)
        indices = slice(None) if env_ids is None else env_ids
        self._delay_counters[indices] = 0
        self._runtime_delay_env_mask[indices] = False
        delay_reward_mask = getattr(self._env, "_delay_reward_mask", None)
        if isinstance(delay_reward_mask, torch.Tensor):
            delay_reward_mask[indices] = False
        return info
