"""Opt-in bilateral kick-actuator experiment, NOT anatomical engine foot support.

No PlayerProfile, state, action schema, contact solver or physics is changed.
The authored factors below are design priors, not measured football values.
An identity registry follows registered bench players into their current slots.
Only currently reachable low FOOT releases are eligible; headers, hand actions,
throws, held-GK punts, control/tackles and movement retain their native controls.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.config.action import ActionScale
from footballworld.config.geometry import Ball, Stadium
from footballworld.config.reach import Reach
from footballworld.core.action_mapping import linf_radial_decode, linf_radial_encode
from footballworld.core.constants import NO_TEAM, RK_GK_HOLD, RK_NONE, RK_THROWIN
from footballworld.core.contact import INTENT_CLEAR, INTENT_PASS, INTENT_SHOT
from footballworld.policies.player import PlayerPolicyStep, validate_player_policy

SCHEMA = "footballworld.experimental-footedness/1"


def _real(name, value, lower, upper):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a non-boolean real")
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be finite in [{lower}, {upper}]")


@dataclass(frozen=True, slots=True)
class FootPreference:
    team_id: int
    player_id: int
    preferred_foot: str

    def __post_init__(self):
        for name, value in (("team_id", self.team_id), ("player_id", self.player_id)):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be a non-boolean integer")
        if self.team_id not in (0, 1):
            raise ValueError("team_id must be 0 or 1")
        if not 0 <= self.player_id <= 2**31 - 1:
            raise ValueError("player_id must fit the nonnegative int32 identity domain")
        if self.preferred_foot not in ("left", "right"):
            raise ValueError("preferred_foot must be 'left' or 'right'")
        object.__setattr__(self, "team_id", int(self.team_id))
        object.__setattr__(self, "player_id", int(self.player_id))


@dataclass(frozen=True, slots=True)
class FootednessConfig:
    enabled: bool = False
    weak_power_factor: float = 0.85
    weak_spin_factor: float = 0.85
    weak_aim_degrees: float = 3.0
    centre_band_m: float = 0.05

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be bool")
        _real("weak_power_factor", self.weak_power_factor, 0.1, 1.0)
        _real("weak_spin_factor", self.weak_spin_factor, 0.0, 1.0)
        _real("weak_aim_degrees", self.weak_aim_degrees, 0.0, 10.0)
        _real("centre_band_m", self.centre_band_m, 0.0, 0.25)


def validate_registry(profiles):
    """Equal registered handedness budgets, including every supplied bench ID."""
    if type(profiles) is not tuple or not profiles:
        raise TypeError("profiles must be a nonempty immutable tuple")
    if any(type(profile) is not FootPreference for profile in profiles):
        raise TypeError("profiles must contain FootPreference values")
    identities = [(profile.team_id, profile.player_id) for profile in profiles]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate team/player identity in foot registry")
    budgets = [
        Counter(p.preferred_foot for p in profiles if p.team_id == team)
        for team in (0, 1)
    ]
    if not budgets[0] or budgets[0] != budgets[1]:
        raise ValueError("both teams must have identical registered foot distributions")


def footedness_metadata(profiles, config=FootednessConfig()):
    validate_registry(profiles)
    if type(config) is not FootednessConfig:
        raise TypeError("config must be FootednessConfig")
    return {
        "schema": SCHEMA,
        "config": asdict(config),
        "profiles": [
            asdict(p) for p in sorted(profiles, key=lambda p: (p.team_id, p.player_id))
        ],
        "scope": "bilateral low-foot release actuator adapter; not native biomechanics",
        "coefficient_provenance": "authored design priors, uncalibrated",
        "production_default": "OFF; no production factory imports this module",
    }


class FootednessTrace(NamedTuple):
    registry_complete: jax.Array
    selected_foot: jax.Array  # +1 left, -1 right, in observed body frame
    weak_foot: jax.Array
    eligible: jax.Array
    applied: jax.Array


def adapt_footedness(
    observations,
    roster,
    action,
    profiles,
    config=FootednessConfig(),
    *,
    ball=Ball(),
    stadium=Stadium(),
    reach=Reach(),
    scale=ActionScale(),
):
    """Return public kick controls and diagnostic masks; never mutate inputs.

    Left/right is the signed cross product of observed body-facing and ball
    offset, not pitch y or team number. A centred ball uses the preferred foot.
    Weak-foot aim has a small deterministic outward bias, not sampled accuracy.
    Missing/duplicate active identities disable the experiment for BOTH teams.
    """
    validate_registry(profiles)
    if type(config) is not FootednessConfig:
        raise TypeError("config must be FootednessConfig")
    n = observations.valid.shape[0]
    zero = jnp.zeros(n, jnp.bool_)
    if not config.enabled:
        return action, FootednessTrace(
            jnp.bool_(False), jnp.zeros(n, jnp.int32), zero, zero, zero
        )
    if action.intent.shape != (n,) or action.force_to_ball.shape != (n, 2):
        raise ValueError("actions must have the observation row axis")
    index = observations.self_state.player_index
    count = roster.player_id.shape[0]
    rows = jnp.arange(n)
    valid_index = (index >= 0) & (index < count)
    safe = jnp.clip(index, 0, count - 1)
    teams = jnp.asarray([p.team_id for p in profiles], jnp.int32)
    ids = jnp.asarray([p.player_id for p in profiles], jnp.int32)
    feet = jnp.asarray(
        [1 if p.preferred_foot == "left" else -1 for p in profiles], jnp.int32
    )
    matches = (roster.team_id[:, None] == teams) & (roster.player_id[:, None] == ids)
    known = jnp.sum(matches, axis=-1) == 1
    duplicate = (roster.player_id[:, None] == roster.player_id[None, :]) & (
        roster.team_id[:, None] == roster.team_id[None, :]
    )
    active = jnp.any(
        observations.players.on_pitch & ~observations.players.sent_off, axis=0
    )
    unique_active = jnp.sum(duplicate & active[None, :], axis=-1) == 1
    complete = jnp.all(~active | (known & unique_active))
    preferred = jnp.sum(matches * feet[None, :], axis=-1)[safe]
    body = jnp.stack(
        (
            observations.players.facing_cos[rows, safe],
            observations.players.facing_sin[rows, safe],
        ),
        axis=-1,
    )
    body_norm = jnp.linalg.norm(body, axis=-1)
    body_unit = body / jnp.maximum(body_norm[:, None], 1e-6)
    relative = observations.ball.relative_state
    lateral = body_unit[:, 0] * relative[:, 1] - body_unit[:, 1] * relative[:, 0]
    selected = jnp.where(
        jnp.abs(lateral) <= config.centre_band_m,
        preferred,
        jnp.where(lateral > 0, 1, -1),
    )
    weak = selected != preferred
    height = relative[:, 2]
    velocity = relative[:, 3:5] + observations.self_state.velocity
    foot_reachable = (
        (
            jnp.linalg.norm(relative[:, :2], axis=-1)
            <= reach.carry_radius_m + ball.radius
        )
        & (height >= 0)
        & (height <= roster.height[safe] * scale.pelvis_height_factor + ball.radius)
        & (
            jnp.linalg.norm(velocity, axis=-1)
            + reach.height_speed_penalty_mps_per_m * height
            <= reach.block_speed_limit_mps
        )
    )
    position = observations.self_state.position + relative[:, :2]
    own_depth = stadium.half_length + position[:, 0]
    own_area = (
        (own_depth >= 0)
        & (own_depth <= stadium.penalty_area_length)
        & (jnp.abs(position[:, 1]) <= stadium.penalty_area_width / 2)
    )
    restricted = (observations.match.gk_handling_restricted_team != NO_TEAM) & (
        observations.match.gk_handling_restricted_team == roster.team_id[safe]
    )
    hand_clear = (
        roster.is_goalkeeper[safe]
        & own_area
        & ~restricted
        & (action.intent == INTENT_CLEAR)
        & (observations.restart.kind == RK_NONE)
    )
    controls = linf_radial_decode(action.force_to_ball)
    finite = (
        jnp.all(jnp.isfinite(relative[:, :6]), axis=-1)
        & jnp.all(jnp.isfinite(body), axis=-1)
        & jnp.all(jnp.isfinite(observations.self_state.position), axis=-1)
        & jnp.all(jnp.isfinite(observations.self_state.velocity), axis=-1)
        & jnp.all(jnp.isfinite(action.as_continuous_array()), axis=-1)
    )
    ready = observations.players.contact_may_occur_this_frame[rows, safe]
    for name in (
        "aerial_recovery_substeps",
        "contact_lock_substeps",
        "possession_loss_lock_substeps",
    ):
        ready = ready & (getattr(observations.players, name)[rows, safe] == 0)
    eligible = (
        complete
        & observations.valid
        & valid_index
        & active[safe]
        & finite
        & (body_norm > 1e-6)
        & foot_reachable
        & ready
        & (
            (action.intent == INTENT_PASS)
            | (action.intent == INTENT_SHOT)
            | (action.intent == INTENT_CLEAR)
        )
        & (observations.ball.live | (observations.restart.kind != RK_NONE))
        & (observations.restart.kind != RK_THROWIN)
        & (observations.restart.kind != RK_GK_HOLD)
        & ~hand_clear
        & (controls.power > 0)
        & (controls.power <= 1)
    )
    applied = eligible & weak
    angle = jnp.deg2rad(jnp.float32(config.weak_aim_degrees)) * selected
    sine, cosine = jnp.sin(angle), jnp.cos(angle)
    direction = controls.direction
    rotated = jnp.stack(
        (
            cosine * direction[:, 0] - sine * direction[:, 1],
            sine * direction[:, 0] + cosine * direction[:, 1],
        ),
        axis=-1,
    )
    force = linf_radial_encode(rotated, controls.power * config.weak_power_factor)
    adapted = action._replace(
        force_to_ball=jnp.where(applied[:, None], force, action.force_to_ball),
        spin=jnp.where(
            applied[:, None], action.spin * config.weak_spin_factor, action.spin
        ),
    )
    return adapted, FootednessTrace(complete, selected, weak, eligible, applied)


@dataclass(frozen=True, slots=True)
class FootednessPolicy:
    """Experimental PlayerPolicy wrapper; no additional recurrent state."""

    base: object
    profiles: tuple[FootPreference, ...]
    config: FootednessConfig = FootednessConfig()
    ball: Ball = field(default_factory=Ball)
    stadium: Stadium = field(default_factory=Stadium)
    reach: Reach = field(default_factory=Reach)
    scale: ActionScale = field(default_factory=ActionScale)

    def __post_init__(self):
        validate_player_policy(self.base)
        validate_registry(self.profiles)
        if type(self.config) is not FootednessConfig:
            raise TypeError("config must be FootednessConfig")
        for name in ("refresh_roster_state", "apply_management_tactics"):
            callback = getattr(self.base, name, None)
            if callback is not None and not callable(callback):
                raise TypeError(f"base.{name} must be callable")

    def initialize(self, observations, roster):
        return self.base.initialize(observations, roster)

    def step(self, observations, roster, state, match_key):
        result = self.base.step(observations, roster, state, match_key)
        if not self.config.enabled:
            return result
        action, _ = adapt_footedness(
            observations,
            roster,
            result.action,
            self.profiles,
            self.config,
            ball=self.ball,
            stadium=self.stadium,
            reach=self.reach,
            scale=self.scale,
        )
        return PlayerPolicyStep(action, result.state)

    def refresh_roster_state(self, env, rollout, previous_roster, roster, state):
        from footballworld.policies.rule_based.policy import RuleBasedPolicy
        from footballworld.rollout import refresh_policy_state

        if isinstance(self.base, RuleBasedPolicy):
            return refresh_policy_state(
                env, self.base, rollout, previous_roster, roster, state
            )
        callback = getattr(self.base, "refresh_roster_state", None)
        return (
            state
            if callback is None
            else callback(env, rollout, previous_roster, roster, state)
        )

    def apply_management_tactics(self, env, rollout, management, roster, state):
        from footballworld.policies.rule_based.policy import RuleBasedPolicy
        from footballworld.rollout import apply_management_tactics

        if isinstance(self.base, RuleBasedPolicy):
            return apply_management_tactics(
                env, self.base, rollout, management, roster, state
            )
        callback = getattr(self.base, "apply_management_tactics", None)
        return (
            state
            if callback is None
            else callback(env, rollout, management, roster, state)
        )


def wrap_footedness(env, base, profiles, config=FootednessConfig()):
    return FootednessPolicy(
        base, profiles, config, env.ball, env.stadium, env.reach, env.action_scale
    )
