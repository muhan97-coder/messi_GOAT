"""Versioned inverted-LB possession rotations, not a learned manager.

Authored design priors: base 3-2-4-1, a second forward in 3-2-3-2,
and an advancing RB/right-wingback in 2-2-2-4. Physical slots, player
abilities, legal contacts and non-possession marking are unchanged. Public
ball position/possession and RB availability gate the options; no opponent
policy identity, future state or time-scripted historical choreography.
"""

from __future__ import annotations

import jax.numpy as jnp

from footballworld.core.constants import RK_NONE

SHAPE_NAMES = ("3-2-4-1", "3-2-3-2", "2-2-2-4")
ROTATION_SCHEMA = "footballworld.inverted-rotation/1"

# Attack-local fractions of pitch half extents. GK, LCB, RCB, LB, RB,
# original left DM, right DM, LW, CAM, RW, ST. All three have 10 outfield
# slots: the left DM advances, never a duplicate invented player.
ATTACK_TEMPLATES = (
    (
        (-0.94, 0.0),
        (-0.42, -0.40),
        (-0.45, 0.0),
        (-0.08, -0.25),
        (-0.42, 0.40),
        (0.30, -0.34),
        (-0.08, 0.25),
        (0.37, -0.85),
        (0.30, 0.34),
        (0.37, 0.85),
        (0.64, 0.0),
    ),
    (
        (-0.94, 0.0),
        (-0.42, -0.40),
        (-0.45, 0.0),
        (-0.08, -0.25),
        (-0.42, 0.40),
        (0.30, -0.28),
        (-0.08, 0.25),
        (0.37, -0.85),
        (0.61, 0.26),
        (0.37, 0.85),
        (0.64, -0.18),
    ),
    (
        (-0.94, 0.0),
        (-0.43, -0.32),
        (-0.43, 0.32),
        (-0.08, -0.25),
        (0.52, 0.85),
        (0.24, -0.30),
        (-0.08, 0.25),
        (0.53, -0.85),
        (0.24, 0.30),
        (0.56, 0.32),
        (0.64, -0.22),
    ),
)


def rotation_mode(
    observations,
    roster,
    state,
    *,
    controlled_team,
    half_length,
    half_width,
    movement_repair=False,
):
    """Small observation-local option selector; each row uses its own knowledge.

    Ten valid outfield players and a fit active RB are required to release
    him. These conservative thresholds are authored, not fitted constants.
    They select movement targets, not an instant formation teleport.
    """
    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    rb = own & (ordinal == 4)
    active = observations.players.on_pitch & ~observations.players.sent_off
    has_rb = jnp.any(rb[None, :] & active, axis=-1)
    rb_stamina = jnp.max(
        jnp.where(rb[None, :] & active, observations.players.stamina_long, 0.0),
        axis=-1,
    )
    full_xi = jnp.sum(own[None, :] & active, axis=-1) == 11
    possessing = observations.players.possessor & active
    own_ball = (jnp.sum(possessing, axis=-1) == 1) & jnp.any(
        possessing & own[None, :], axis=-1
    )
    grounded = observations.ball.relative_state[:, 2] <= 0.5
    if movement_repair:
        from footballworld.policies.leverkusen_movement import own_support_phase

        own_ball = own_support_phase(observations, roster, state, controlled_team)
        grounded = jnp.ones_like(own_ball)
    ball = observations.self_state.position + observations.ball.relative_state[:, :2]
    settled = (
        observations.valid
        & own_ball
        & (state.possession_team == controlled_team)
        & (state.possession_age >= 10)
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & grounded
        & full_xi
    )
    advanced = settled & (ball[:, 0] >= 0.20 * half_length)
    right_release = (
        advanced
        & (ball[:, 0] >= 0.30 * half_length)
        & (ball[:, 1] >= 0.15 * half_width)
        & has_rb
        & (rb_stamina >= 0.65)
    )
    return jnp.where(right_release, 2, jnp.where(advanced, 1, 0)).astype(jnp.int32)


def cover_masks(role_index, mode):
    back = (role_index == 1) | (role_index == 2) | ((role_index == 4) & (mode != 2))
    pivots = (role_index == 3) | (role_index == 6)
    return back, pivots


def cover_limit(ball_x, pivots, gap, *, half_length, ball_shift_gain):
    """Allow midfield outlets ahead of a deep ball, retain two pivot anchors.

    Unconditional ball-minus-five previously collapsed LB and CBs onto the
    same goal-line depth during buildup. A bounded midfield outlet band is
    allowed for the two pivots; centre backs retain the old behind-ball cap.
    Callers still apply the unchanged offside and field envelopes afterwards.
    """
    shift = jnp.clip(ball_shift_gain * ball_x, -0.28 * half_length, 0.28 * half_length)
    # A deep CB/GK still needs a reachable short outlet, not a pivot standing
    # thirty metres away. Twelve metres is an authored support-distance cap.
    outlet_band = jnp.minimum(-0.08 * half_length + shift, ball_x + 12.0)
    behind_ball = ball_x - gap
    return jnp.where(pivots, jnp.maximum(behind_ball, outlet_band), behind_ball)
