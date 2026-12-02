"""Opt-in Alonso channels and box occupation from public geometry only.

Retained: role IDs, opponent policy, physics, carrier/receiver/chaser authority,
three CBs and two covering pivots, and final caller offside/field constraints.
Changed: the five attacking slots can coordinate a wide outlet, a half-space
link/run, near-post striker, weak-side wingback and cutback number ten.

All coefficients are authored DESIGN PRIORS, not measured tracking data or a
new learned head. A 'CB–FB channel' means an observed adjacent deep-defender
gap, never privileged knowledge of opponents' role labels. Pass-flight runs
use the latest actual PASS actor; once CONTROL replaces that contact there is
no persistent previous-passer claim or secretly reconstructed A–B–C memory.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.action_mapping import linf_radial_decode, linf_radial_encode
from footballworld.core.constants import NO_PLAYER
from footballworld.core.contact import INTENT_MOVE, INTENT_PASS, OUTCOME_RELEASE
from footballworld.policies.leverkusen_movement import own_support_phase

CHANNEL_SCHEMA = "footballworld.leverkusen-alonso-channels/1"
CHANNEL_MIN_WIDTH_M = 5.0
CHANNEL_MAX_WIDTH_M = 24.0
BACKLINE_DEPTH_SPAN_M = 9.0
LANE_CLEARANCE_M = 1.5
CONTACT_PRESERVE_M = 3.5
MAX_LINK_DISTANCE_M = 22.0
MAX_ATTACK_SUPPORT_POWER = 0.72
PHASE_NONE, PHASE_LINK, PHASE_CHANNEL, PHASE_BOX = range(4)


class AlonsoChannelTargets(NamedTuple):
    target: jax.Array
    enabled: jax.Array
    channel_valid: jax.Array
    channel_midpoint: jax.Array
    channel_defenders: jax.Array
    phase: jax.Array
    last_passer: jax.Array
    give_go: jax.Array
    third_man: jax.Array
    far_post: jax.Array


def _validate(observations, role_index, attack, controlled_team, dimensions):
    if type(controlled_team) is not int or controlled_team not in (0, 1):
        raise ValueError("controlled_team must be 0 or 1")
    for value in dimensions:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or not 0 < value <= 1e6
        ):
            raise ValueError("pitch dimensions must be finite positive host scalars")
    n = observations.valid.shape[0]
    if role_index.shape != (n,) or attack.shape != (n, 2):
        raise ValueError("Alonso targets/roles must match observer axes")
    if not jnp.issubdtype(role_index.dtype, jnp.integer):
        raise TypeError("Alonso roles must be integer team-local slots")


def _lane_clearance(source, target, position, opponent):
    """Current segment clearance, not a forecast of a successful pass."""
    delta = target - source[:, None, :]
    relative = position[:, None, :, :] - source[:, None, None, :]
    length2 = jnp.maximum(jnp.sum(delta * delta, axis=-1), 1.0e-6)
    fraction = jnp.clip(
        jnp.sum(relative * delta[:, :, None, :], axis=-1) / length2[:, :, None],
        0.0,
        1.0,
    )
    separation = relative - fraction[..., None] * delta[:, :, None, :]
    return jnp.min(
        jnp.where(opponent[:, None, :], jnp.sum(separation**2, axis=-1), jnp.inf),
        axis=-1,
    )


class _ChannelGeometry(NamedTuple):
    valid: jax.Array
    target: jax.Array
    midpoint: jax.Array
    defenders: jax.Array
    offside: jax.Array


def _observed_channel_geometry(
    ball, position, opponent, is_goalkeeper, *, half_length, half_width
):
    """Shared adjacent visible-defender gap math; no tactic-role assumptions."""
    row = jnp.arange(ball.shape[0], dtype=jnp.int32)
    side = jnp.where(ball[:, 1] < 0.0, -1.0, 1.0)
    # Sort the visible deep outfield line laterally and test only adjacent
    # pairs. This is geometry, not a guessed FB/CB role assignment. No hidden
    # player is filled from another observer or treated as a zero-position gap.
    outfield = opponent & ~is_goalkeeper[None, :]
    deepest = jnp.max(jnp.where(outfield, position[:, :, 0], -half_length), axis=-1)
    back = outfield & (position[:, :, 0] >= deepest[:, None] - BACKLINE_DEPTH_SPAN_M)
    back &= position[:, :, 0] > 0.0
    order = jnp.argsort(
        jnp.where(back, side[:, None] * position[:, :, 1], jnp.inf), axis=-1
    )
    sorted_xy = position[row[:, None], order]
    sorted_valid = back[row[:, None], order]
    inner, outer = sorted_xy[:, :-1], sorted_xy[:, 1:]
    width = side[:, None] * (outer[:, :, 1] - inner[:, :, 1])
    midpoint = (inner + outer) * 0.5
    lateral = side[:, None] * midpoint[:, :, 1]
    pair_valid = (
        sorted_valid[:, :-1]
        & sorted_valid[:, 1:]
        & (width >= CHANNEL_MIN_WIDTH_M)
        & (width <= CHANNEL_MAX_WIDTH_M)
        & (jnp.abs(outer[:, :, 0] - inner[:, :, 0]) <= BACKLINE_DEPTH_SPAN_M)
        & (lateral >= 4.0)
        & (lateral <= 0.70 * half_width)
        & (side[:, None] * inner[:, :, 1] >= -4.0)
    )
    # Stage just in front of the line, progressing with an advanced ball.
    # Pre-cap before clearance testing so the caller's offside cap does not
    # move a supposedly clear endpoint back onto an untested defender.
    opponent_x = jnp.where(opponent, position[:, :, 0], -half_length)
    second_last = jnp.sort(opponent_x, axis=-1)[:, -2]
    offside = jnp.maximum(0.0, jnp.maximum(ball[:, 0], second_last) - 1.0)
    channel_x = jnp.maximum(midpoint[:, :, 0] - 2.0, ball[:, 0, None] + 6.0)
    channel_x = jnp.minimum(channel_x, jnp.minimum(offside, half_length - 5.0)[:, None])
    channels = jnp.stack((channel_x, midpoint[:, :, 1]), axis=-1)
    clearance = _lane_clearance(ball, channels, position, opponent)
    pair_valid &= (clearance >= LANE_CLEARANCE_M**2) & (
        jnp.sum(opponent, axis=-1) >= 2
    )[:, None]
    # Prefer a clear ball-side half-space near its 0.38-width lane; stable
    # sorted-index ties preserve exact left/right reflection away from y=0.
    score = jnp.minimum(clearance, 36.0) - 0.5 * jnp.abs(lateral - 0.38 * half_width)
    pair = jnp.argmax(jnp.where(pair_valid, score, -jnp.inf), axis=-1)
    channel_valid = jnp.any(pair_valid, axis=-1)
    channel = channels[row, pair]
    chosen_midpoint = midpoint[row, pair]
    defenders = jnp.stack((order[row, pair], order[row, pair + 1]), axis=-1)
    return _ChannelGeometry(channel_valid, channel, chosen_midpoint, defenders, offside)


def alonso_channel_targets(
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
    goal_width=7.32,
    penalty_area_length=16.5,
    penalty_area_width=40.32,
):
    """Return fixed-shape observer-local targets and non-execution diagnostics.

    The caller must still preserve every non-MOVE native action and apply its
    final offside/cover clamps. ``enabled`` means a support target was offered,
    not that a player moved, arrived, received a pass, or completed a sequence.
    """
    _validate(
        observations,
        role_index,
        attack,
        controlled_team,
        (half_length, half_width, goal_width, penalty_area_length, penalty_area_width),
    )
    n = observations.valid.shape[0]
    row = jnp.arange(n, dtype=jnp.int32)
    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    active = ctx.participating & ctx.player_visible
    finite_position = jnp.all(jnp.isfinite(ctx.player_position), axis=-1)
    finite = jnp.all(~active | finite_position, axis=-1) & jnp.all(
        jnp.isfinite(attack), axis=-1
    )
    position = jnp.nan_to_num(ctx.player_position, nan=0.0, posinf=0.0, neginf=0.0)
    ball = jnp.nan_to_num(ctx.ball_position[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    side = jnp.where(ball[:, 1] < 0.0, -1.0, 1.0)
    near_wb = jnp.where(side < 0, 4, 7)
    near_ten = jnp.where(side < 0, 8, 9)
    far_wb = jnp.where(side < 0, 7, 4)
    far_ten = jnp.where(side < 0, 9, 8)
    full_xi = (
        (jnp.sum(own) == 11)
        & jnp.all(~own | (roster.is_goalkeeper == (ordinal == 0)))
        & (jnp.sum(ctx.participating & own[None, :], axis=-1) == 11)
    )
    phase_ok = (
        own_support_phase(observations, roster, state, controlled_team)
        & full_xi
        & finite
    )
    phase_ok &= role_index == ordinal[ctx.self_index]
    possessor = observations.players.possessor
    carrier = jnp.argmax(possessor, axis=-1)
    has_carrier = jnp.sum(possessor, axis=-1) == 1
    phase_ok &= ~has_carrier | active[row, carrier]
    carrier_role = ordinal[carrier]
    committed = (state.planned_receiver == ctx.self_index) | (
        state.loose_chaser == ctx.self_index
    )
    protected = committed | (has_carrier & (ctx.self_index == carrier))
    protected |= (
        jnp.linalg.norm(ctx.ball_position[:, :2] - ctx.self_position, axis=-1)
        <= CONTACT_PRESERVE_M
    )

    opponent = ctx.opponent & active & finite_position
    geometry = _observed_channel_geometry(
        ball,
        position,
        opponent,
        roster.is_goalkeeper,
        half_length=half_length,
        half_width=half_width,
    )
    channel_valid = geometry.valid & phase_ok
    channel = geometry.target
    chosen_midpoint = geometry.midpoint
    defenders = geometry.defenders
    offside = geometry.offside

    # A link is ahead/inside the observed ball, while the WB remains a separate
    # outside outlet. Pivots retain their input cover targets, including when
    # they themselves receive; no back-five role is converted into a runner.
    link_y = side * jnp.clip(jnp.abs(ball[:, 1]) - 10.0, 6.0, 0.52 * half_width)
    link_x = jnp.minimum(ball[:, 0] + 6.0, offside)
    link = jnp.stack((link_x, link_y), axis=-1)
    advanced = ball[:, 0] >= max(
        0.25 * half_length, half_length - 2.0 * penalty_area_length
    )
    wide_ball = jnp.abs(ball[:, 1]) >= 0.30 * half_width
    box_phase = advanced & wide_ball
    channel_phase = (
        channel_valid
        & (ball[:, 0] >= 0.0)
        & (jnp.linalg.norm(channel - ball, axis=-1) <= MAX_LINK_DISTANCE_M)
        & (wide_ball | (has_carrier & ((carrier_role == 5) | (carrier_role == 6))))
    )
    near_ten_target = jnp.where(channel_phase[:, None], channel, link)
    wide_x = jnp.minimum(ball[:, 0] + 8.0, half_length - 3.0)
    wide_y = side * jnp.minimum(0.86 * half_width, half_width - 2.0)
    wide_target = jnp.stack((wide_x, wide_y), axis=-1)
    # The weak-side WB and striker use distinct goal corridors; the other ten
    # remains a return/cutback option instead of five players chasing the ball.
    post_y = jnp.minimum(0.45 * goal_width, 0.5 * penalty_area_width - 2.0)
    far_post_target = jnp.stack(
        (jnp.full(n, half_length - 6.0), -side * post_y), axis=-1
    )
    striker_target = jnp.stack((jnp.full(n, half_length - 9.0), side * post_y), axis=-1)
    cutback_target = jnp.stack(
        (
            jnp.full(n, half_length - penalty_area_length - 2.0),
            -side * jnp.minimum(7.0, 0.22 * half_width),
        ),
        axis=-1,
    )
    target = jnp.where((role_index == near_wb)[:, None], wide_target, attack)
    target = jnp.where((role_index == near_ten)[:, None], near_ten_target, target)
    target = jnp.where(
        (box_phase & (role_index == far_wb))[:, None], far_post_target, target
    )
    target = jnp.where(
        (box_phase & (role_index == 10))[:, None], striker_target, target
    )
    target = jnp.where(
        (box_phase & (role_index == far_ten))[:, None], cutback_target, target
    )

    # Causal give-and-go during an actual unowned ground pass. The latest
    # contact is not assumed to survive a receiver's later CONTROL. Native
    # intended receiver/chaser remain protected and cannot be the third runner.
    contact = observations.possession.last_contact
    actor_flags = observations.players.last_actor
    passer = jnp.argmax(actor_flags, axis=-1)
    pass_flight = (
        phase_ok
        & ~has_carrier
        & (jnp.sum(possessor, axis=-1) == 0)
        & (jnp.sum(actor_flags, axis=-1) == 1)
        & own[passer]
        & active[row, passer]
        & (contact.intent == INTENT_PASS)
        & (contact.outcome == OUTCOME_RELEASE)
        & contact.kick_applied
    )
    passer_role = ordinal[passer]
    attacking_passer = (passer_role == 4) | (passer_role == 7) | (passer_role >= 8)
    give_go_context = (
        pass_flight & attacking_passer & channel_valid & (ball[:, 0] >= 0.0)
    )
    give_go = give_go_context & (ctx.self_index == passer)
    # Give the passer the outer shoulder, leaving at least 5m lateral space
    # for a distinct third runner in the channel, even if offside flattens x.
    give_target = channel + jnp.stack((jnp.full(n, 4.0), side * 5.0), axis=-1)
    target = jnp.where(give_go[:, None], give_target, target)
    third_roles = jnp.stack((near_ten, far_ten, jnp.full(n, 10)), axis=-1)
    third_slots = jnp.argmax(
        own[None, None, :] & (ordinal[None, None, :] == third_roles[:, :, None]),
        axis=-1,
    )
    third_valid = active[row[:, None], third_slots] & (third_slots != passer[:, None])
    third_valid &= (third_slots != state.planned_receiver[:, None]) & (
        third_slots != state.loose_chaser[:, None]
    )
    third_slot = third_slots[row, jnp.argmax(third_valid, axis=-1)]
    third_man = (
        give_go_context & jnp.any(third_valid, axis=-1) & (ctx.self_index == third_slot)
    )
    target = jnp.where(third_man[:, None], channel, target)

    offered = (role_index == near_wb) | (role_index == near_ten)
    offered |= box_phase & (
        (role_index == far_wb) | (role_index == far_ten) | (role_index == 10)
    )
    offered |= give_go | third_man
    enabled = phase_ok & offered & ~protected & (jnp.sum(opponent, axis=-1) >= 2)
    extents = jnp.asarray((half_length, half_width), jnp.float32)
    target = target.at[:, 0].set(jnp.minimum(target[:, 0], offside))
    target = jnp.clip(target, -0.96 * extents, 0.96 * extents)
    fallback = jnp.where(
        jnp.isfinite(attack),
        attack,
        jnp.nan_to_num(ctx.self_position, nan=0.0, posinf=0.0, neginf=0.0),
    )
    target = jnp.where(enabled[:, None], target, fallback).astype(jnp.float32)
    phase = jnp.where(
        box_phase, PHASE_BOX, jnp.where(channel_phase, PHASE_CHANNEL, PHASE_LINK)
    )
    return AlonsoChannelTargets(
        target,
        enabled,
        channel_valid,
        jnp.where(channel_valid[:, None], chosen_midpoint, 0.0),
        jnp.where(channel_valid[:, None], defenders, NO_PLAYER).astype(jnp.int32),
        jnp.where(enabled, phase, PHASE_NONE).astype(jnp.int32),
        jnp.where(pass_flight, passer, NO_PLAYER).astype(jnp.int32),
        give_go & enabled,
        third_man & enabled,
        box_phase & (role_index == far_wb) & ~give_go & ~third_man & enabled,
    )


def accelerate_alonso_support(
    observations,
    roster,
    support_state,
    action,
    *,
    controlled_team,
    base_power=0.42,
):
    """Scale actual eligible attacking MOVE power, never its chosen direction.

    The 0.72 cap and 0.40/0.75 stamina thresholds are authored DESIGN PRIORS.
    Decode the *post-residual* action, including hold, so the learner's chosen
    direction and the original near-arrival slowdown remain authoritative.
    This is not a speed/ability mutation or a new learned action head.
    """
    if type(controlled_team) is not int or controlled_team not in (0, 1):
        raise ValueError("controlled_team must be 0 or 1")
    if (
        isinstance(base_power, bool)
        or not isinstance(base_power, Real)
        or not math.isfinite(base_power)
        or not 0.0 < base_power <= MAX_ATTACK_SUPPORT_POWER
    ):
        raise ValueError("base_power must be finite and in (0, 0.72]")
    n = observations.valid.shape[0]
    rows = jnp.arange(n, dtype=jnp.int32)
    index = observations.self_state.player_index
    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    role = ordinal[index]
    attackers = (role == 4) | (role == 7) | ((role >= 8) & (role <= 10))
    native = support_state.base_state
    long = observations.players.stamina_long[rows, index]
    short = observations.players.stamina_short[rows, index]
    stamina = jnp.minimum(long, short)
    eligible = (
        support_state.eligible
        & observations.valid
        & (index == rows)
        & own[index]
        & attackers
        & observations.players.on_pitch[rows, index]
        & ~observations.players.sent_off[rows, index]
        & ~roster.is_goalkeeper[index]
        & (action.intent == INTENT_MOVE)
        & ~observations.players.possessor[rows, index]
        & (native.planned_receiver != index)
        & (native.loose_chaser != index)
        & (
            jnp.linalg.norm(observations.ball.relative_state[:, :2], axis=-1)
            > CONTACT_PRESERVE_M
        )
        & jnp.all(jnp.isfinite(action.move), axis=-1)
        & jnp.isfinite(long)
        & jnp.isfinite(short)
        & (stamina > 0.40)
    )
    fraction = jnp.clip((stamina - 0.40) / (0.75 - 0.40), 0.0, 1.0)
    peak_power = base_power + (MAX_ATTACK_SUPPORT_POWER - base_power) * fraction
    decoded = linf_radial_decode(action.move)
    power = jnp.minimum(
        decoded.power * (peak_power / base_power), MAX_ATTACK_SUPPORT_POWER
    )
    move = linf_radial_encode(decoded.direction, power)
    return action._replace(move=jnp.where(eligible[:, None], move, action.move))


__all__ = [
    "CHANNEL_SCHEMA",
    "AlonsoChannelTargets",
    "accelerate_alonso_support",
    "alonso_channel_targets",
]
