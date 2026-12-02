"""Bounded, observation-local short outlets for the authored 4-1-2-3 prior.

Retained: single-DM cover, far-side width, native contact/receiver/restart
authority and the caller's final offside/field clamps. Changed: a ball-side
CM and fullback can support the observed carrier on two distinct short rays
instead of merely translating their formation anchors with the ball.

All distances, angles and scores below are uncalibrated DESIGN PRIORS. This
is not a learned manager, a full tiki-taka policy, a pass command or a reward.
The three fixed candidate pairs use each observer's public geometry only;
no future trajectories, hidden state, cross-observer fills or runtime search.
"""

from __future__ import annotations

import math
from numbers import Real

import jax.numpy as jnp

from footballworld.core.constants import RK_NONE

TRIANGLE_SCHEMA = "footballworld.positional-triangles/1"
CANDIDATE_COUNT = 3

# CM ahead/inside; FB behind/outside. Near the centre, CM stays on its own
# flank instead of crossing the pitch centre to manufacture an inward angle.
_CM_X = (8.0, 5.0, 10.0)
_CM_Y = (6.0, 10.0, 4.0)
_FB_X = (-8.0, -10.0, -5.0)
_FB_Y = (10.0, 6.0, 13.0)
_LANE_CLEARANCE_M = 1.75
_MAX_TRAVEL_M = 24.0
_MIN_CM_AHEAD_DM_M = 3.0
_MIN_ANGLE_COS = 0.80  # at least ~37 degrees between the two outlet rays


def triangle_support(
    observations,
    roster,
    state,
    ctx,
    role_index,
    attack,
    *,
    controlled_team,
    half_length,
    half_width,
):
    """Return [observer, xy] targets; unchanged if no safe pair is available.

    Coordinates are already attack-local. Only physical slots 3/4 and 6/8
    may change; slot 5 remains the single pivot. A committed/carrier outlet
    keeps its original target, so this does not promise two new outlets on
    every frame. The normal policy mask also protects its actual action.
    """
    if type(controlled_team) is not int or controlled_team not in (0, 1):
        raise ValueError("controlled_team must be 0 or 1")
    for extent in (half_length, half_width):
        if (
            isinstance(extent, bool)
            or not isinstance(extent, Real)
            or not math.isfinite(extent)
            or not 0 < extent <= 1e6
        ):
            raise ValueError("pitch half extents must be finite positive host scalars")
    n = observations.valid.shape[0]
    if attack.shape != (n, 2) or role_index.shape != (n,):
        raise ValueError("triangle targets/roles must match the observer axis")
    if not jnp.issubdtype(role_index.dtype, jnp.integer):
        raise TypeError("triangle roles must be integer slots")

    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    active = ctx.participating & ctx.player_visible
    possessing = observations.players.possessor & active
    carrier = jnp.argmax(possessing, axis=-1)
    rows = jnp.arange(n)
    own_control = (jnp.sum(possessing, axis=-1) == 1) & own[carrier]
    full_xi = (
        (jnp.sum(own) == 11)
        & (jnp.sum(own & roster.is_goalkeeper) == 1)
        & jnp.any(own & (ordinal == 0) & roster.is_goalkeeper)
        & (jnp.sum(ctx.participating & own[None, :], axis=-1) == 11)
    )
    # A visible nonfinite coordinate is not a clear lane. Ignore only truly
    # absent participants; never manufacture geometry for an active player.
    finite_players = jnp.all(
        ~active | jnp.all(jnp.isfinite(ctx.player_position), axis=-1), axis=-1
    )
    finite = (
        finite_players
        & jnp.all(jnp.isfinite(ctx.ball_position), axis=-1)
        & jnp.all(jnp.isfinite(attack), axis=-1)
    )
    position = jnp.nan_to_num(ctx.player_position, nan=0.0, posinf=0.0, neginf=0.0)
    source = position[rows, carrier, :2]
    side = jnp.where(source[:, 1] < 0.0, -1.0, 1.0)
    cm_role = jnp.where(side < 0, 8, 6)
    fb_role = jnp.where(side < 0, 3, 4)
    cm_slot = jnp.argmax(own[None, :] & (ordinal[None, :] == cm_role[:, None]), axis=-1)
    fb_slot = jnp.argmax(own[None, :] & (ordinal[None, :] == fb_role[:, None]), axis=-1)
    dm_slot = jnp.argmax(own & (ordinal == 5))
    geometry_visible = (
        active[rows, carrier]
        & active[rows, cm_slot]
        & active[rows, fb_slot]
        & active[:, dm_slot]
    )
    near_wide = jnp.abs(source[:, 1]) >= 10.0
    cm_y = side[:, None] * jnp.where(near_wide[:, None], -1.0, 1.0) * jnp.asarray(_CM_Y)
    fb_y = side[:, None] * jnp.asarray(_FB_Y)
    cm_offset = jnp.stack(
        (jnp.broadcast_to(jnp.asarray(_CM_X), (n, CANDIDATE_COUNT)), cm_y), axis=-1
    )
    fb_offset = jnp.stack(
        (jnp.broadcast_to(jnp.asarray(_FB_X), (n, CANDIDATE_COUNT)), fb_y), axis=-1
    )
    offsets = jnp.stack((cm_offset, fb_offset), axis=2)
    candidates = source[:, None, None, :] + offsets

    # Each pair is evaluated together: both outlets must be on the field,
    # separated in angle, reachable from their present positions, and clear.
    extents = jnp.asarray((half_length, half_width), jnp.float32)
    within_field = jnp.all(jnp.abs(candidates) <= 0.94 * extents, axis=(-1, -2))
    # Pre-reject pairs that the reviewed final 1 m offside cap would flatten.
    # Fewer than two observed opponents cannot establish this conservative
    # line. Unseen players are never treated as defenders at invented zeros.
    opponents = ctx.opponent & active
    opponent_x = jnp.where(opponents, position[:, :, 0], -half_length)
    second_last = jnp.sort(opponent_x, axis=-1)[:, -2]
    offside_limit = jnp.maximum(
        0.0, jnp.maximum(ctx.ball_position[:, 0], second_last) - 1.0
    )
    onside = (jnp.sum(opponents, axis=-1) >= 2)[:, None] & jnp.all(
        candidates[:, :, :, 0] <= offside_limit[:, None, None], axis=-1
    )
    current = jnp.stack(
        (position[rows, cm_slot, :2], position[rows, fb_slot, :2]), axis=1
    )
    travel2 = jnp.sum((candidates - current[:, None, :, :]) ** 2, axis=-1)
    reachable = jnp.all(travel2 <= _MAX_TRAVEL_M**2, axis=-1)
    cm_ahead = (
        candidates[:, :, 0, 0] >= position[:, dm_slot, 0, None] + _MIN_CM_AHEAD_DM_M
    )
    lengths2 = jnp.sum(offsets**2, axis=-1)
    cosine = jnp.sum(cm_offset * fb_offset, axis=-1) / jnp.sqrt(
        lengths2[:, :, 0] * lengths2[:, :, 1]
    )
    angled = cosine <= _MIN_ANGLE_COS

    # [observer, candidate pair, outlet, roster slot, xy], all fixed/bounded.
    relative = position[:, None, None, :, :2] - source[:, None, None, None, :]
    projection = jnp.clip(
        jnp.sum(relative * offsets[:, :, :, None, :], axis=-1)
        / lengths2[:, :, :, None],
        0.0,
        1.0,
    )
    separation = relative - projection[..., None] * offsets[:, :, :, None, :]
    distance2 = jnp.sum(separation**2, axis=-1)
    clearance2 = jnp.min(
        jnp.where(opponents[:, None, None, :], distance2, jnp.inf), axis=-1
    )
    pair_clearance2 = jnp.min(clearance2, axis=-1)
    safe = (
        within_field
        & onside
        & reachable
        & cm_ahead
        & angled
        & (pair_clearance2 >= _LANE_CLEARANCE_M**2)
    )
    # Favor clear paths, then small movement and stable first-candidate ties.
    score = (
        jnp.minimum(pair_clearance2, 36.0)
        - 0.01 * jnp.sum(travel2, axis=-1)
        - 0.05 * jnp.arange(CANDIDATE_COUNT)
    )
    choice = jnp.argmax(jnp.where(safe, score, -jnp.inf), axis=-1)
    selected = candidates[rows, choice]
    is_cm = role_index == cm_role
    is_fb = role_index == fb_role
    target = jnp.where(is_cm[:, None], selected[:, 0], selected[:, 1])
    committed = (state.planned_receiver == ctx.self_index) | (
        state.loose_chaser == ctx.self_index
    )
    grounded = (ctx.ball_position[:, 2] >= 0.0) & (ctx.ball_position[:, 2] <= 0.5)
    enabled = (
        observations.valid
        & ctx.ball_visible
        & ctx.self_active
        & ~ctx.self_goalkeeper
        & (ctx.self_team == controlled_team)
        & own_control
        & full_xi
        & finite
        & geometry_visible
        & (state.possession_team == controlled_team)
        & (state.possession_age >= 10)
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & ~(
            observations.restart_release.active & observations.restart_release.untouched
        )
        & grounded
        & (ctx.self_index != carrier)
        & ~committed
        & (role_index == ordinal[ctx.self_index])
        & (is_cm | is_fb)
        & jnp.any(safe, axis=-1)
    )
    fallback = jnp.where(
        jnp.isfinite(attack),
        attack,
        jnp.nan_to_num(ctx.self_position, nan=0.0, posinf=0.0, neginf=0.0),
    )
    return jnp.where(enabled[:, None], target, fallback).astype(jnp.float32)


__all__ = ["CANDIDATE_COUNT", "TRIANGLE_SCHEMA", "triangle_support"]
