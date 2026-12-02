"""Observation-local movement candidates around native defensive decisions.

Retained: native choice zero, pressure/marking/cover geometry, keeper urgent
responses, and every contact/action field other than movement. Changed: small
fixed-shape steering/urgency alternatives and threat-aware actor features.
Bounds and normalization constants are DESIGN PRIORS, not fitted football data.
This module neither samples actions nor updates parameters or football physics.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.action_mapping import linf_radial_decode, linf_radial_encode
from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_MOVE

MOTION_FEATURE_NAMES = (
    "bias",
    "self_x",
    "self_y",
    "self_vx",
    "self_vy",
    "ball_dx",
    "ball_dy",
    "ball_z",
    "ball_dvx",
    "ball_dvy",
    "ball_vz",
    "native_move_x",
    "native_move_y",
    "nearest_opponent_dx",
    "nearest_opponent_dy",
    "nearest_opponent_dvx",
    "nearest_opponent_dvy",
    "carrier_dx",
    "carrier_dy",
    "carrier_dvx",
    "carrier_dvy",
    "runner_dx",
    "runner_dy",
    "runner_dvx",
    "runner_dvy",
    "nearest_teammate_dx",
    "nearest_teammate_dy",
    "nearest_teammate_dvx",
    "nearest_teammate_dvy",
    "goal_dx",
    "goal_dy",
    "stamina_long",
    "stamina_short",
    "own_control",
    "opponent_control",
    "has_nearest_opponent",
    "has_carrier",
    "has_runner",
    "has_nearest_teammate",
    "is_goalkeeper",
    *(f"xi_slot_{slot}" for slot in range(11)),
)
MOTION_FEATURE_COUNT = len(MOTION_FEATURE_NAMES)
MOTION_ACTION_COUNT = 5
DEFENSE_ACTION_NAMES = (
    "native",
    "native_urgency",
    "goalward_shade",
    "ball_side_shade",
    "runner_shade",
)
KEEPER_ACTION_NAMES = (
    "native",
    "native_urgency",
    "goalward_steer",
    "ball_side_steer",
    "goal_center_steer",
)


class MovementChoices(NamedTuple):
    features: jax.Array
    moves: jax.Array
    defense_eligible: jax.Array
    keeper_eligible: jax.Array


def attack_only_targets(plan):
    """V3-only wrapper seam: preserve native defence in BOTH support overlays.

    The caller must use this for the authored base's ``targets`` as well as
    the residual learner. Masking only the latter is too late: native marking
    would already have been replaced by the authored base.
    """
    return plan._replace(
        enabled=plan.enabled & plan.attacking,
        pressing=plan.pressing & plan.attacking,
    )


def _encode_velocity(velocity):
    return linf_radial_encode(velocity, jnp.linalg.norm(velocity, axis=-1))


def _field_moves(native, ball_delta, runner_delta, has_runner):
    control = linf_radial_decode(native)
    velocity = control.direction * control.power[:, None]
    vx, vy = velocity[:, 0], velocity[:, 1]
    urgency = linf_radial_encode(
        control.direction, jnp.minimum(control.power + 0.15, 1)
    )
    # Preserve the native lateral component while adding only goalward motion.
    minimum_x = -jnp.sqrt(jnp.maximum(1 - vy * vy, 0))
    goalward = velocity.at[:, 0].set(jnp.maximum(vx - 0.15, minimum_x))
    # Lateral shades preserve EXACT native x velocity, including goalward cover.
    # A unit-disc bound avoids a later normalization reducing that component.
    max_y = jnp.sqrt(jnp.maximum(1 - vx * vx, 0))
    ball_side = velocity.at[:, 1].set(
        jnp.clip(vy + 0.12 * jnp.sign(ball_delta[:, 1]), -max_y, max_y)
    )
    runner_side = velocity.at[:, 1].set(
        jnp.clip(
            vy + 0.15 * jnp.where(has_runner, jnp.sign(runner_delta[:, 1]), 0),
            -max_y,
            max_y,
        )
    )
    return jnp.stack(
        (
            native,
            urgency,
            _encode_velocity(goalward),
            _encode_velocity(ball_side),
            _encode_velocity(runner_side),
        ),
        axis=1,
    )


def _keeper_steer(control, desired):
    """At most 15 degrees from native heading; native holds move at <=0.1."""
    desired_control = linf_radial_decode(desired)
    has_desired = jnp.linalg.norm(desired, axis=-1) > 1e-6
    unit = jnp.where(has_desired[:, None], desired_control.direction, control.direction)
    cross = control.direction[:, 0] * unit[:, 1] - control.direction[:, 1] * unit[:, 0]
    dot = jnp.sum(control.direction * unit, axis=-1)
    angle = jnp.clip(jnp.arctan2(cross, dot), -math.pi / 12, math.pi / 12)
    sine, cosine = jnp.sin(angle), jnp.cos(angle)
    rotated = jnp.stack(
        (
            cosine * control.direction[:, 0] - sine * control.direction[:, 1],
            sine * control.direction[:, 0] + cosine * control.direction[:, 1],
        ),
        axis=-1,
    )
    moving = control.power > 1e-6
    direction = jnp.where(moving[:, None], rotated, unit)
    power = jnp.where(moving, control.power, jnp.where(has_desired, 0.1, 0))
    return linf_radial_encode(direction, power)


def _keeper_moves(native, ball_delta, goal_delta):
    control = linf_radial_decode(native)
    urgency = linf_radial_encode(
        control.direction,
        jnp.where(control.power > 1e-6, jnp.minimum(control.power + 0.05, 1), 0),
    )
    goalward = jnp.broadcast_to(jnp.asarray((-1.0, 0.0), jnp.float32), native.shape)
    lateral = jnp.stack((jnp.zeros_like(ball_delta[:, 1]), ball_delta[:, 1]), axis=-1)
    return jnp.stack(
        (
            native,
            urgency,
            _keeper_steer(control, goalward),
            _keeper_steer(control, lateral),
            _keeper_steer(control, goal_delta),
        ),
        axis=1,
    )


def movement_choices(
    observations,
    roster,
    native_action,
    controlled_team,
    *,
    half_length=52.5,
    half_width=34.0,
    keeper_max_native_power=0.65,
):
    """Return F51 features, five native-relative moves and PRE-draw masks.

    Coordinates are each observer's attack-local frame; goalward is negative x.
    Features depend on ``native_action`` ONLY in columns ``native_move_x/y``
    (11, 12). A critic may zero those columns and use a dummy native action to
    bootstrap without a second native policy evaluation. XI-slot one-hots are
    ordinal, not inferred engine roles; checkpoint metadata must bind tactics.

    Own receiver/chaser masks may additionally be applied by the caller using
    policy state. Do not condition learning credit on the sampled alternative.
    Ineligible rows expose native-only moves. Choice zero is never re-encoded.
    """
    if isinstance(controlled_team, bool) or not isinstance(controlled_team, int):
        raise TypeError("controlled_team must be integer 0 or 1")
    if controlled_team not in (0, 1):
        raise ValueError("controlled_team must be integer 0 or 1")
    for name, value in (
        ("half_length", half_length),
        ("half_width", half_width),
        ("keeper_max_native_power", keeper_max_native_power),
    ):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if keeper_max_native_power > 1:
        raise ValueError("keeper_max_native_power must not exceed one")
    n = observations.valid.shape[0]
    if native_action.move.shape != (n, 2) or native_action.intent.shape != (n,):
        raise ValueError("native action must have one row per observer")
    if roster.team_id.shape != (n,) or observations.players.relative_position.shape != (
        n,
        n,
        2,
    ):
        raise ValueError("roster and observation axes must agree")
    rows = jnp.arange(n, dtype=jnp.int32)
    index = jnp.clip(observations.self_state.player_index, 0, n - 1)
    valid_index = (observations.self_state.player_index >= 0) & (
        observations.self_state.player_index < n
    )
    players = observations.players
    participating = players.on_pitch & ~players.sent_off
    same = roster.team_id[None, :] == roster.team_id[index, None]
    self_slot = rows[None, :] == index[:, None]
    self_keeper = roster.is_goalkeeper[index]
    position = observations.self_state.position
    velocity = observations.self_state.velocity
    relative = players.relative_position
    relative_velocity = players.relative_velocity
    ball = observations.ball.relative_state
    finite_geometry = (
        jnp.all(jnp.isfinite(position), axis=-1)
        & jnp.all(jnp.isfinite(velocity), axis=-1)
        & jnp.all(jnp.isfinite(ball), axis=-1)
        & jnp.all(
            jnp.all(jnp.isfinite(relative) & jnp.isfinite(relative_velocity), axis=-1)
            | ~participating,
            axis=-1,
        )
        & jnp.isfinite(players.stamina_long[rows, index])
        & jnp.isfinite(players.stamina_short[rows, index])
    )
    observed = observations.valid & valid_index & finite_geometry
    opponent = ~same & participating
    teammate = same & participating & ~self_slot
    possession = players.possessor & participating
    unique = jnp.sum(possession, axis=-1) == 1
    own_control = unique & jnp.any(possession & same, axis=-1)
    opponent_control = unique & ~own_control
    carrier = possession & unique[:, None]
    runner = opponent & ~roster.is_goalkeeper[None, :] & ~possession
    distance2 = jnp.sum(relative * relative, axis=-1)
    selections = jnp.stack(
        (
            jnp.argmin(jnp.where(opponent, distance2, jnp.inf), axis=-1),
            jnp.argmax(carrier, axis=-1),
            jnp.argmin(jnp.where(runner, relative[:, :, 0], jnp.inf), axis=-1),
            jnp.argmin(jnp.where(teammate, distance2, jnp.inf), axis=-1),
        ),
        axis=-1,
    )
    presence = jnp.stack(
        tuple(jnp.any(mask, axis=-1) for mask in (opponent, carrier, runner, teammate)),
        axis=-1,
    )
    selected_position = relative[rows[:, None], selections]
    selected_velocity = relative_velocity[rows[:, None], selections]
    scale = jnp.asarray((half_length, half_width), jnp.float32)
    entities = jnp.concatenate(
        (selected_position / (2 * scale), selected_velocity / 20), axis=-1
    )
    entities = jnp.where(presence[:, :, None], entities, 0).reshape(n, 16)
    goal_delta = jnp.asarray((-half_length, 0), jnp.float32) - position
    team_slots = jnp.sum(
        (roster.team_id[:, None] == roster.team_id[None, :])
        & (rows[None, :] < rows[:, None]),
        axis=-1,
    )
    features = jnp.concatenate(
        (
            jnp.ones((n, 1), jnp.float32),
            position / scale,
            velocity / 10,
            ball[:, :2] / (2 * scale),
            ball[:, 2:3] / 5,
            ball[:, 3:5] / 30,
            ball[:, 5:6] / 30,
            jnp.nan_to_num(native_action.move),
            entities,
            goal_delta / (2 * scale),
            players.stamina_long[rows, index, None],
            players.stamina_short[rows, index, None],
            own_control[:, None],
            opponent_control[:, None],
            presence,
            self_keeper[:, None],
            jax.nn.one_hot(team_slots[index], 11),
        ),
        axis=-1,
    )
    features = jnp.where(
        observed[:, None], jnp.clip(jnp.nan_to_num(features), -2, 2), 0
    ).astype(jnp.float32)
    native = jnp.nan_to_num(native_action.move)
    predicted_runner_delta = selected_position[:, 2] + 0.35 * selected_velocity[:, 2]
    field = _field_moves(native, ball[:, :2], predicted_runner_delta, presence[:, 2])
    keeper = _keeper_moves(native, ball[:, :2], goal_delta)
    moves = jnp.where(self_keeper[:, None, None], keeper, field)
    # Eligibility has no dependency on the eventual sampled action. Structural
    # contact permission is NOT evidence of physical contact and is not tested.
    ready = jnp.ones((n,), jnp.bool_)
    for name in (
        "challenge_recovery_substeps",
        "contact_lock_substeps",
        "aerial_recovery_substeps",
        "possession_loss_lock_substeps",
    ):
        ready = ready & (getattr(players, name)[rows, index] == 0)
    common = (
        observed
        & (roster.team_id[index] == controlled_team)
        & participating[rows, index]
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & (native_action.intent == INTENT_MOVE)
        & jnp.all(jnp.isfinite(native_action.move), axis=-1)
        & (jnp.max(jnp.abs(native), axis=-1) <= 1)
        & (jnp.linalg.norm(ball[:, :2], axis=-1) > 3.5)
        & ready
    )
    defense_eligible = (
        common
        & ~self_keeper
        & opponent_control
        & (ball[:, 2] <= 0.5)
        & (ball[:, 2] >= 0)
    )
    absolute_ball = ball[:, :2] + position
    absolute_ball_vx = ball[:, 3] + velocity[:, 0]
    goal_eta = (-half_length - absolute_ball[:, 0]) / jnp.minimum(
        absolute_ball_vx, -1e-6
    )
    imminent = (absolute_ball_vx < -0.1) & (goal_eta >= 0) & (goal_eta <= 1.0)
    # Native urgent rush / sweeper claim use pressure power (normally 1.0),
    # above ordinary goalkeeper cover's 0.65. Keep those actions untouched.
    keeper_eligible = (
        common
        & self_keeper
        & ~own_control
        & (jnp.sum(possession, axis=-1) <= 1)
        & ~imminent
        & (jnp.max(jnp.abs(native), axis=-1) <= keeper_max_native_power)
    )
    different = jnp.any(jnp.abs(moves[:, 1:] - native[:, None, :]) > 1e-6, axis=(1, 2))
    defense_eligible = defense_eligible & different
    keeper_eligible = keeper_eligible & different
    moves = jnp.where(
        (defense_eligible | keeper_eligible)[:, None, None],
        moves,
        native_action.move[:, None, :],
    )
    moves = moves.at[:, 0, :].set(native_action.move)
    return MovementChoices(features, moves, defense_eligible, keeper_eligible)


__all__ = [
    "DEFENSE_ACTION_NAMES",
    "KEEPER_ACTION_NAMES",
    "MOTION_ACTION_COUNT",
    "MOTION_FEATURE_COUNT",
    "MOTION_FEATURE_NAMES",
    "MovementChoices",
    "attack_only_targets",
    "movement_choices",
]
