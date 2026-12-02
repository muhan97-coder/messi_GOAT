"""New central-DM buildup variant; the old dropping-pivot prior is unchanged.

This is an authored movement-only 3-2-5 prior, not a learned manager or a
measured historical formation. The default retains the observed-CB-midpoint
variant exactly. The opt-in movement repair gives both CBs and DM one shared
intended back line, avoiding a moving-midpoint pursuit. Fullbacks wait until
observed central cover has arrived.
Native contact, carrier, receiver, restart and non-possession authority and
the caller's final offside/field envelopes remain outside this helper.

All distances below are design priors. Geometry is observer-local and causal;
there is no teleportation, future possession, cross-observer visibility fill,
extra player, ability change, or change to ``pivot_drop_4231``.
"""

from __future__ import annotations

import math
from numbers import Real

import jax.numpy as jnp

from footballworld.core.constants import RK_NONE
from footballworld.policies.rule_based.context import build_rule_policy_context

PIVOT_SCHEMA = "footballworld.central-pivot/1"
MIN_CB_WIDTH_M = 8.0
COVER_ARRIVAL_M = 4.0
DEPTH_ALIGNMENT_M = 6.0
FULLBACK_STAGING_AHEAD_M = 6.0
CONTACT_PRESERVE_M = 3.5


def _validate(
    observations,
    role_index,
    controlled_team,
    half_length,
    half_width,
    movement_repair=False,
):
    if type(movement_repair) is not bool:
        raise TypeError("movement_repair must be bool")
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
    if role_index.shape != observations.valid.shape:
        raise ValueError("pivot roles must match the observer axis")
    if not jnp.issubdtype(role_index.dtype, jnp.integer):
        raise TypeError("pivot roles must be integer slots")


def _geometry(
    observations,
    roster,
    state,
    ctx,
    role_index,
    controlled_team,
    *,
    half_length,
    half_width,
    movement_repair=False,
):
    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    cb1 = jnp.argmax(own & (ordinal == 1))
    cb2 = jnp.argmax(own & (ordinal == 2))
    dm = jnp.argmax(own & (ordinal == 5))
    active = ctx.participating
    visible_active = active & ctx.player_visible
    # Do not turn two public possessor flags into a false unique owner by
    # dropping a hidden row. Geometry still requires the unique carrier seen.
    possessing = observations.players.possessor & active
    own_control = (
        (jnp.sum(possessing, axis=-1) == 1)
        & jnp.any(possessing & own[None, :], axis=-1)
        & jnp.any(possessing & ctx.player_visible, axis=-1)
    )
    full_xi = (jnp.sum(own) == 11) & (jnp.sum(active & own[None, :], axis=-1) == 11)
    keeper_layout = jnp.all(~own | (roster.is_goalkeeper == (ordinal == 0)))
    finite = jnp.all(
        ~visible_active | jnp.all(jnp.isfinite(ctx.player_position), axis=-1), axis=-1
    ) & jnp.all(jnp.isfinite(ctx.ball_position), axis=-1)
    required_visible = (
        visible_active[:, cb1] & visible_active[:, cb2] & visible_active[:, dm]
    )
    positions = jnp.nan_to_num(ctx.player_position, nan=0.0, posinf=0.0, neginf=0.0)
    centre = (positions[:, cb1] + positions[:, cb2]) * 0.5
    spacing = jnp.abs(positions[:, cb1, 1] - positions[:, cb2, 1]) >= MIN_CB_WIDTH_M
    phase = (
        own_control
        & (state.possession_team == controlled_team)
        & (state.possession_age >= 0)
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & ~(
            observations.restart_release.active & observations.restart_release.untouched
        )
        & (ctx.ball_position[:, 2] <= 0.5)
    )
    if movement_repair:
        from footballworld.policies.leverkusen_movement import own_support_phase

        phase = own_support_phase(observations, roster, state, controlled_team)
        # The three backs share INTENDED coordinates. Observed CB motion is
        # used below for safe WB release, never fed back into this destination.
        shift = jnp.clip(
            0.42 * ctx.ball_position[:, 0], -0.28 * half_length, 0.28 * half_length
        )
        lateral = jnp.clip(
            0.18 * ctx.ball_position[:, 1], -0.15 * half_width, 0.15 * half_width
        )
        centre = jnp.stack((-0.39 * half_length + shift, lateral), axis=-1)
    enabled = (
        observations.valid
        & ctx.self_active
        & ~ctx.self_goalkeeper
        & (ctx.self_team == controlled_team)
        & (role_index == ordinal[ctx.self_index])
        & full_xi
        & required_visible
        & keeper_layout
        & finite
        & phase
    )
    dm_committed = (
        possessing[:, dm]
        | (state.planned_receiver == dm)
        | (state.loose_chaser == dm)
        | (
            jnp.sum((positions[:, dm] - ctx.ball_position[:, :2]) ** 2, axis=-1)
            <= CONTACT_PRESERVE_M**2
        )
    )
    arrived = (
        spacing
        & ~dm_committed
        & (jnp.sum((positions[:, dm] - centre) ** 2, axis=-1) <= COVER_ARRIVAL_M**2)
        & (
            jnp.sum((positions[:, dm] - positions[:, cb1]) ** 2, axis=-1)
            >= (MIN_CB_WIDTH_M * 0.5) ** 2
        )
        & (
            jnp.sum((positions[:, dm] - positions[:, cb2]) ** 2, axis=-1)
            >= (MIN_CB_WIDTH_M * 0.5) ** 2
        )
    )
    if movement_repair:
        # Merely being near the intended centre is insufficient if both CBs
        # are still on one side or far ahead/behind. Check EACH CB's depth:
        # averaging opposite offsets would falsely manufacture a formed line.
        # The six-metre design tolerance allows a naturally staggered line;
        # it is not a measured constant or byte-exact collinearity requirement.
        arrived &= (
            (
                positions[:, dm, 1]
                >= jnp.minimum(positions[:, cb1, 1], positions[:, cb2, 1])
            )
            & (
                positions[:, dm, 1]
                <= jnp.maximum(positions[:, cb1, 1], positions[:, cb2, 1])
            )
            & (jnp.abs(positions[:, cb1, 0] - positions[:, dm, 0]) <= DEPTH_ALIGNMENT_M)
            & (jnp.abs(positions[:, cb2, 0] - positions[:, dm, 0]) <= DEPTH_ALIGNMENT_M)
        )
    rows = jnp.arange(observations.valid.shape[0])
    self_committed = (
        possessing[rows, ctx.self_index]
        | (state.planned_receiver == ctx.self_index)
        | (state.loose_chaser == ctx.self_index)
        | (
            jnp.sum((ctx.self_position - ctx.ball_position[:, :2]) ** 2, axis=-1)
            <= CONTACT_PRESERVE_M**2
        )
    )
    return centre, enabled, spacing, arrived, self_committed


def pivot_cover_masks(
    observations,
    roster,
    state,
    role_index,
    *,
    controlled_team,
    half_length,
    half_width,
    movement_repair=False,
):
    """3-2-5 cover plus staged FBs, shared by tactical, coach and RL clamps."""
    _validate(
        observations,
        role_index,
        controlled_team,
        half_length,
        half_width,
        movement_repair,
    )
    ctx = build_rule_policy_context(observations, roster)
    _, enabled, _, arrived, committed = _geometry(
        observations,
        roster,
        state,
        ctx,
        role_index,
        controlled_team,
        half_length=half_length,
        half_width=half_width,
        movement_repair=movement_repair,
    )
    stage_fb = enabled & ~arrived & ~committed & ((role_index == 3) | (role_index == 4))
    back = (role_index == 1) | (role_index == 2) | (role_index == 5) | stage_fb
    midfield = (role_index == 6) | (role_index == 8)
    return back, midfield


def pivot_support(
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
    movement_repair=False,
):
    """Change only DM5 and FB3/4 targets using the observer's current CB pair.

    An uncommitted DM targets the exact CB midpoint when at least eight metres
    of lateral CB width gives him four metres of clearance from either CB.
    Both fullbacks retain their wide authored y coordinates, but their x
    targets wait no more than six metres ahead of the midpoint until the DM
    has arrived within four metres without an existing ball commitment.
    Inactive/invalid/restart/opponent rows and committed actors remain exact.

    With movement_repair=True, CB1/2 and DM5 instead share the intended
    symmetric back line. Actual CB spacing gates WB release, not whether the
    three backs are allowed to start moving to that line. Only the new version
    can continue during the shared helper's causally verified own-pass phase.
    """
    _validate(
        observations,
        role_index,
        controlled_team,
        half_length,
        half_width,
        movement_repair,
    )
    if attack.shape != (observations.valid.shape[0], 2):
        raise ValueError("pivot targets must have shape (observers, 2)")
    centre, enabled, spacing, arrived, committed = _geometry(
        observations,
        roster,
        state,
        ctx,
        role_index,
        controlled_team,
        half_length=half_length,
        half_width=half_width,
        movement_repair=movement_repair,
    )
    enabled &= ~committed & jnp.all(jnp.isfinite(attack), axis=-1)
    dm = enabled & (role_index == 5) & (True if movement_repair else spacing)
    stage_fb = enabled & ~arrived & ((role_index == 3) | (role_index == 4))
    target = jnp.where(dm[:, None], centre, attack)
    if movement_repair:
        cb = enabled & ((role_index == 1) | (role_index == 2))
        side = jnp.where(role_index == 1, -1.0, 1.0)
        cb_target = centre.at[:, 1].add(side * 0.47 * half_width)
        target = jnp.where(cb[:, None], cb_target, target)
    stage_x = jnp.minimum(attack[:, 0], centre[:, 0] + FULLBACK_STAGING_AHEAD_M)
    return target.at[:, 0].set(jnp.where(stage_fb, stage_x, target[:, 0]))


def pivot_cover_limit(
    observations,
    roster,
    state,
    role_index,
    old_limit,
    *,
    controlled_team,
    half_length,
    half_width,
    movement_repair=False,
):
    """DM follows the CB midpoint; staged FBs share the same x ceiling as base.

    This is a ceiling, not permission for residual support to move ahead of
    the actual back-line midpoint. Invalid/committed rows retain their old
    limit. Match this with ``pivot_cover_masks`` so a residual or late coach
    posture cannot push a waiting fullback past its staging target. The caller
    still owns offside and field bounds.

    The repaired version applies the intended line to CB1/2 as well as DM5,
    allowing short outlets ahead of a deep GK instead of ball-minus-ten
    collapsing the whole back line onto the goal line.
    """
    _validate(
        observations,
        role_index,
        controlled_team,
        half_length,
        half_width,
        movement_repair,
    )
    if old_limit.shape != observations.valid.shape:
        raise ValueError("pivot cover limit must match the observer axis")
    ctx = build_rule_policy_context(observations, roster)
    centre, enabled, spacing, arrived, committed = _geometry(
        observations,
        roster,
        state,
        ctx,
        role_index,
        controlled_team,
        half_length=half_length,
        half_width=half_width,
        movement_repair=movement_repair,
    )
    dm = enabled & spacing & ~committed & (role_index == 5)
    if movement_repair:
        dm = (
            enabled
            & ~committed
            & ((role_index == 1) | (role_index == 2) | (role_index == 5))
        )
    stage_fb = enabled & ~arrived & ~committed & ((role_index == 3) | (role_index == 4))
    limit = jnp.where(dm, centre[:, 0], old_limit)
    return jnp.where(stage_fb, centre[:, 0] + FULLBACK_STAGING_AHEAD_M, limit)


__all__ = [
    "PIVOT_SCHEMA",
    "pivot_cover_limit",
    "pivot_cover_masks",
    "pivot_support",
]
