"""Alonso-inspired 2023/24 role policy, not a fitted historical team model.

Retained: FootballWorld's seeded rule policy owns legal contact selection,
passing/receiving, shooting, goalkeeper play, loose balls and restarts.
Changed: one explicitly selected XI gets staggered 3-2-5 support in possession,
a 5-2-2-1 block, and a bounded, cover-aware press. All coordinates and thresholds
below are DESIGN PRIORS. No physics, reward, ability or opponent is modified.
The optional manager is deliberately not required; roles belong to XI slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from numbers import Real
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.config.roster import Player, PlayerProfile
from footballworld.core.action_mapping import linf_radial_encode
from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_MOVE
from footballworld.core.numeric import require_float32_representable
from footballworld.environment.observation import Observation, RosterMetadata
from footballworld.policies.player import PlayerPolicyStep
from footballworld.policies.rule_based import (
    RulePolicyConfig,
    RulePolicyState,
    make_rule_based_policy,
)
from footballworld.policies.rule_based.context import build_rule_policy_context

# Ordered within the chosen team's roster, not keyed to historical player IDs.
LEVERKUSEN_ROLES = (
    "goalkeeper",
    "left_centre_back",
    "central_centre_back",
    "right_centre_back",
    "left_wingback",
    "left_pivot",
    "right_pivot",
    "right_wingback",
    "left_number_10",
    "right_number_10",
    "striker",
)
_ENGINE_ROLES = (0, 1, 1, 1, 4, 3, 3, 4, 3, 3, 5)
_OPENING_METRES = (
    (-50.0, 0.0),
    (-32.0, -18.0),
    (-35.0, 0.0),
    (-32.0, 18.0),
    (-18.0, -28.0),
    (-22.0, -8.0),
    (-22.0, 8.0),
    (-18.0, 28.0),
    (-9.0, -11.0),
    (-9.0, 11.0),
    (-2.0, 0.0),
)
# Fractions of pitch half-extents, never measured player tracking coordinates.
_ATTACK = (
    (-0.94, 0.0),
    (-0.40, -0.48),
    (-0.48, 0.0),
    (-0.40, 0.48),
    (0.45, -0.86),
    (-0.10, -0.25),
    (-0.04, 0.25),
    (0.53, 0.86),
    (0.28, -0.36),
    (0.32, 0.36),
    (0.62, 0.0),
)
_DEFEND = (
    (-0.94, 0.0),
    (-0.56, -0.35),
    (-0.59, 0.0),
    (-0.56, 0.35),
    (-0.53, -0.70),
    (-0.31, -0.21),
    (-0.31, 0.21),
    (-0.53, 0.70),
    (-0.08, -0.28),
    (-0.08, 0.28),
    (0.12, 0.0),
)


@dataclass(frozen=True, slots=True)
class LeverkusenConfig:
    """Explicit, uncalibrated tactical controls; seconds/metres as named."""

    ball_shift_gain: float = 0.42
    lateral_shift_gain: float = 0.18
    counterpress_seconds: float = 3.0
    press_radius_m: float = 13.0
    cover_radius_m: float = 18.0
    wide_trigger_fraction: float = 0.60
    rest_defence_gap_m: float = 10.0
    pivot_safety_gap_m: float = 5.0
    offside_margin_m: float = 1.0
    arrival_radius_m: float = 6.0
    support_power: float = 0.42
    press_power: float = 0.85
    contact_preserve_radius_m: float = 3.5

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field.name} must be a finite real number")
            if not math.isfinite(value) or value <= 0 or value > 1e6:
                raise ValueError(f"{field.name} must be positive and bounded")
            require_float32_representable(field.name, value)
        for name in (
            "ball_shift_gain",
            "lateral_shift_gain",
            "wide_trigger_fraction",
            "support_power",
            "press_power",
        ):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.cover_radius_m < self.press_radius_m:
            raise ValueError("cover radius must contain the pressing radius")


def leverkusen_team(identity_base: int = 1000) -> tuple[Player, ...]:
    """Synthetic equal-ability 3-4-2-1 XI; player names do not imply real ratings."""
    if isinstance(identity_base, bool) or not isinstance(identity_base, int):
        raise TypeError("identity_base must be an integer")
    if not 0 <= identity_base <= 2_147_483_647 - 10:
        raise ValueError("eleven player IDs must fit non-negative int32")
    return tuple(
        Player(
            PlayerProfile(
                player_id=identity_base + slot,
                is_goalkeeper=slot == 0,
                preferred_roles=(_ENGINE_ROLES[slot],),
            ),
            position,
        )
        for slot, position in enumerate(_OPENING_METRES)
    )


def _roles(roster, self_index, controlled_team):
    selected = roster.team_id == controlled_team
    ordinal = jnp.cumsum(selected.astype(jnp.int32)) - 1
    role = jnp.clip(ordinal[self_index], 0, 10)
    first_is_keeper = jnp.any(selected & (ordinal == 0) & roster.is_goalkeeper)
    valid_xi = (
        (jnp.sum(selected) == 11)
        & first_is_keeper
        & (jnp.sum(selected & roster.is_goalkeeper) == 1)
    )
    enabled = selected[self_index] & valid_xi
    return role, enabled, ordinal


class LeverkusenTargets(NamedTuple):
    target: jax.Array
    enabled: jax.Array
    pressing: jax.Array
    attacking: jax.Array
    role_index: jax.Array


def leverkusen_targets(
    observations: Observation,
    roster: RosterMetadata,
    state: RulePolicyState,
    *,
    controlled_team: int = 0,
    half_length: float = 52.5,
    half_width: float = 34.0,
    control_fps: float = 10.0,
    config: LeverkusenConfig = LeverkusenConfig(),
) -> LeverkusenTargets:
    """Pure observation-local targets; static state supplies causal baseline phase.

    Rows never borrow another observer's kinematics. Unsupported XI shapes
    disable the overlay and retain the baseline, including after a GK change.
    """
    ctx = build_rule_policy_context(observations, roster)
    role, configured, ordinal = _roles(roster, ctx.self_index, controlled_team)
    ball = ctx.ball_position[:, :2]
    scale = jnp.asarray((half_length, half_width), dtype=jnp.float32)
    attack = jnp.asarray(_ATTACK, dtype=jnp.float32)[role] * scale
    defend = jnp.asarray(_DEFEND, dtype=jnp.float32)[role] * scale
    shift = jnp.clip(
        config.ball_shift_gain * ball[:, 0], -0.28 * half_length, 0.28 * half_length
    )
    attack = attack.at[:, 0].add(shift)
    defend = defend.at[:, 0].add(0.55 * shift)
    lateral = jnp.clip(
        config.lateral_shift_gain * ball[:, 1], -0.15 * half_width, 0.15 * half_width
    )
    # Wingbacks keep the touchline lanes; the central block shifts together.
    wingback = (role == 4) | (role == 7)
    attack = attack.at[:, 1].add(jnp.where(wingback, 0.0, lateral))
    defend = defend.at[:, 1].add(lateral)
    centre_back = (role >= 1) & (role <= 3)
    pivot = (role == 5) | (role == 6)
    safety_gap = jnp.where(
        centre_back, config.rest_defence_gap_m, config.pivot_safety_gap_m
    )
    attack = attack.at[:, 0].set(
        jnp.where(
            centre_back | pivot,
            jnp.minimum(attack[:, 0], ball[:, 0] - safety_gap),
            attack[:, 0],
        )
    )

    # Conservative current-state offside margin, not a future offside oracle.
    opponent_x = jnp.where(ctx.opponent, ctx.player_position[:, :, 0], -half_length)
    second_last = jnp.sort(opponent_x, axis=-1)[:, -2]
    offside_limit = jnp.maximum(0.0, jnp.maximum(ball[:, 0], second_last))
    attack = attack.at[:, 0].set(
        jnp.minimum(
            attack[:, 0], jnp.maximum(0.0, offside_limit - config.offside_margin_m)
        )
    )

    possessing = observations.players.possessor & ctx.participating
    unique = jnp.sum(possessing, axis=-1) == 1
    own_control = unique & jnp.any(possessing & ctx.same_team, axis=-1)
    opponent_control = unique & ~own_control
    # The stock policy re-derives this phase from public PASS/CONTROL lineage.
    # In flight we leave pursuit/receiving untouched, including non-MOVE intents.
    attacking = (state.possession_team == ctx.self_team) & (state.possession_age >= 0)
    target = jnp.where(attacking[:, None], attack, defend)

    distance2 = jnp.sum(
        (ctx.player_position[:, :, :2] - ball[:, None, :]) ** 2, axis=-1
    )
    own_outfield = ctx.same_team & ctx.participating & ~roster.is_goalkeeper[None, :]
    nearby = own_outfield & (distance2 <= config.cover_radius_m**2)
    opposition_nearby = ctx.opponent & (distance2 <= config.cover_radius_m**2)
    # Do not break the block for an isolated press with no local teammate cover.
    cover = (jnp.sum(nearby, axis=-1) >= 2) & (
        jnp.sum(nearby, axis=-1) >= jnp.sum(opposition_nearby, axis=-1)
    )
    recent_loss = (state.counterpress_age >= 0) & (
        state.counterpress_age < config.counterpress_seconds * control_fps
    )
    side = jnp.where(ordinal[None, :] == 4, -1.0, 1.0)
    wide_slot = (ordinal[None, :] == 4) | (ordinal[None, :] == 7)
    wide_trigger = (
        jnp.abs(ball[:, 1]) >= config.wide_trigger_fraction * half_width
    ) & (ball[:, 0] > -0.65 * half_length)
    # Settled pressure is a ball-side wingback jump. After loss, nearest eligible
    # midfielder/forward may jump, while the three centre backs protect depth.
    not_back_three = ordinal[None, :] >= 4
    permitted = jnp.where(
        recent_loss[:, None],
        not_back_three,
        wide_slot & (side * ball[:, 1, None] > 0.0),
    )
    candidates = own_outfield & permitted & (distance2 <= config.press_radius_m**2)
    presser = jnp.argmin(jnp.where(candidates, distance2, jnp.inf), axis=-1)
    pressing = (
        opponent_control
        & cover
        & (recent_loss | wide_trigger)
        & jnp.any(candidates, axis=-1)
        & (ctx.self_index == presser)
    )
    target = jnp.where(pressing[:, None], ball, target)
    # Small pitch / corner cases remain inside the field with a relative margin.
    target = jnp.clip(target, -0.96 * scale, 0.96 * scale).astype(jnp.float32)
    live = observations.ball.live & (observations.restart.kind == RK_NONE)
    enabled = (
        configured & observations.valid & ctx.self_active & ~ctx.self_goalkeeper & live
    )
    return LeverkusenTargets(
        target, enabled, pressing & enabled, attacking & enabled, role.astype(jnp.int32)
    )


@dataclass(frozen=True)
class LeverkusenPolicy:
    """Additive PlayerPolicy adapter; the other team remains byte-for-byte stock."""

    baseline: object
    config: LeverkusenConfig
    controlled_team: int
    half_length: float
    half_width: float
    control_fps: float

    def support_phase(self, observations, roster, state):
        """Legacy ground-controller gate; specialized policies may opt in."""
        del roster, state
        return (jnp.sum(observations.players.possessor, axis=-1) == 1) & (
            observations.ball.relative_state[:, 2] <= 0.5
        )

    def initialize(self, observations, roster):
        state = self.baseline.initialize(observations, roster)
        role, enabled, _ = _roles(
            roster, observations.self_state.player_index, self.controlled_team
        )
        # Three CBs must not become fullbacks merely because they are wide in
        # the deepest line. This changes policy roles, never environment rules.
        return state._replace(
            role=jnp.where(
                enabled, jnp.asarray(_ENGINE_ROLES, dtype=jnp.int32)[role], state.role
            )
        )

    def targets(self, observations, roster, state):
        return leverkusen_targets(
            observations,
            roster,
            state,
            controlled_team=self.controlled_team,
            half_length=self.half_length,
            half_width=self.half_width,
            control_fps=self.control_fps,
            config=self.config,
        )

    def step(self, observations, roster, state, match_key):
        base = self.baseline.step(observations, roster, state, match_key)
        plan = self.targets(observations, roster, base.state)
        row = jnp.arange(observations.valid.shape[0], dtype=jnp.int32)
        self_index = observations.self_state.player_index
        is_carrier = observations.players.possessor[row, self_index]
        ball_distance = jnp.linalg.norm(
            observations.ball.relative_state[:, :2], axis=-1
        )
        # Only ordinary support MOVE is replaced. Protect existing legal
        # contact, carriers, close-ball separation, receivers, chasers and GK.
        preserve_receiver = (base.state.planned_receiver == self_index) | (
            base.state.loose_chaser == self_index
        )
        support_phase = self.support_phase(observations, roster, base.state)
        replace = (
            plan.enabled
            & (base.action.intent == INTENT_MOVE)
            & ~is_carrier
            & ~preserve_receiver
            & support_phase
            & (ball_distance > self.config.contact_preserve_radius_m)
        )
        delta = plan.target - observations.self_state.position
        distance = jnp.linalg.norm(delta, axis=-1)
        power = jnp.minimum(distance / self.config.arrival_radius_m, 1.0) * jnp.where(
            plan.pressing, self.config.press_power, self.config.support_power
        )
        move = linf_radial_encode(delta, power)
        # Under MOVE force_to_ball is body-facing, not a kick. Face the ball
        # while taking the independent movement command toward the support slot.
        face = linf_radial_encode(
            observations.ball.relative_state[:, :2], jnp.ones_like(power)
        )
        action = base.action._replace(
            move=jnp.where(replace[:, None], move, base.action.move),
            force_to_ball=jnp.where(replace[:, None], face, base.action.force_to_ball),
        )
        return PlayerPolicyStep(action, base.state)


def make_leverkusen_policy(
    env,
    *,
    controlled_team: int = 0,
    config: LeverkusenConfig = LeverkusenConfig(),
    baseline_config: RulePolicyConfig = RulePolicyConfig(),
) -> LeverkusenPolicy:
    if isinstance(controlled_team, bool) or controlled_team not in (0, 1):
        raise ValueError("controlled_team must be integer 0 or 1")
    if not isinstance(controlled_team, int):
        raise TypeError("controlled_team must be integer 0 or 1")
    if not isinstance(config, LeverkusenConfig):
        raise TypeError("config must be LeverkusenConfig")
    return LeverkusenPolicy(
        make_rule_based_policy(env, baseline_config),
        config,
        controlled_team,
        float(env.stadium.half_length),
        float(env.stadium.half_width),
        float(env.timebase.control_fps),
    )


__all__ = [
    "LEVERKUSEN_ROLES",
    "LeverkusenConfig",
    "LeverkusenPolicy",
    "LeverkusenTargets",
    "leverkusen_targets",
    "leverkusen_team",
    "make_leverkusen_policy",
]
