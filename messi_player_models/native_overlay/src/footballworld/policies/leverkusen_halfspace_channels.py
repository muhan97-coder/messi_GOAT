"""Conservative opt-in half-space support for three distinct four-back priors.

Shared with Alonso: adjacent *observed* deep-defender gap geometry, not hidden
CB/FB labels. Retained: each tactic's native roles, authored wide outlets,
existing cover masks, carrier/receiver/chaser/contact and restart authority.
Changed: a tactic-specific advanced midfielder/winger may become a short
channel outlet, with causal PASS-flight give-go and a distinct third runner.

The 22 m link, 24 m travel and 5 m runner separation limits are DESIGN PRIORS,
not measured constants, a pass command, a new learned head or a manager.
There is no persistent A-B-C memory after a new contact replaces the passer.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.constants import NO_PLAYER
from footballworld.core.contact import INTENT_PASS, OUTCOME_RELEASE
from footballworld.policies.leverkusen_alonso_channels import (
    CONTACT_PRESERVE_M,
    MAX_LINK_DISTANCE_M,
    PHASE_CHANNEL,
    PHASE_NONE,
    _observed_channel_geometry,
)
from footballworld.policies.leverkusen_movement import own_support_phase

HALFSPACE_SCHEMA = "footballworld.leverkusen-halfspace-channels/1"
MAX_SUPPORT_TRAVEL_M = 24.0
SUPPORTED_TACTICS = ("inverted_4231", "pivot_central_4231", "positional_433")


class HalfspaceTargets(NamedTuple):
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


def _validate(obs, roles, attack, back, pivot, mode, tactic, team, dimensions):
    if tactic not in SUPPORTED_TACTICS:
        raise ValueError("unsupported four-back halfspace tactic")
    if type(team) is not int or team not in (0, 1):
        raise ValueError("controlled_team must be 0 or 1")
    for value in dimensions:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or not 0 < value <= 1e6
        ):
            raise ValueError("pitch dimensions must be finite positive host scalars")
    shape = obs.valid.shape
    if roles.shape != shape or attack.shape != (*shape, 2):
        raise ValueError("halfspace targets/roles must match observer axes")
    if not jnp.issubdtype(roles.dtype, jnp.integer):
        raise TypeError("halfspace roles must be integer team-local slots")
    if back.shape != shape or pivot.shape != shape:
        raise ValueError("actual cover masks must match observer axes")
    if back.dtype != jnp.bool_ or pivot.dtype != jnp.bool_:
        raise TypeError("actual cover masks must be boolean")
    if mode is not None and (
        mode.shape != shape or not jnp.issubdtype(mode.dtype, jnp.integer)
    ):
        raise ValueError("rotation mode must be an integer per observer")


def four_back_channel_targets(
    observations,
    roster,
    state,
    ctx,
    role_index,
    attack,
    *,
    tactic,
    controlled_team,
    half_length,
    half_width,
    back_mask,
    pivot_mask,
    rotation_mode=None,
):
    """Return support proposals; existing cover/offside clamps still apply.

    Call after the old pivot/triangle helpers, with the exact cover masks the
    caller uses for its final clamps. ``enabled`` is a target proposal, never
    a claim of an executed move/pass, arrival, or completed multi-pass sequence.
    The input ``attack`` affects only finite validation and exact fallback.
    """
    _validate(
        observations,
        role_index,
        attack,
        back_mask,
        pivot_mask,
        rotation_mode,
        tactic,
        controlled_team,
        (half_length, half_width),
    )
    n = observations.valid.shape[0]
    rows = jnp.arange(n, dtype=jnp.int32)
    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    active = ctx.participating & ctx.player_visible
    finite_position = jnp.all(jnp.isfinite(ctx.player_position), axis=-1)
    finite = jnp.all(~active | finite_position, axis=-1)
    finite &= jnp.all(jnp.isfinite(attack), axis=-1)
    position = jnp.nan_to_num(ctx.player_position, nan=0.0, posinf=0.0, neginf=0.0)
    ball = jnp.nan_to_num(ctx.ball_position[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    side = jnp.where(ball[:, 1] < 0.0, -1.0, 1.0)
    mode = jnp.zeros(n, jnp.int32) if rotation_mode is None else rotation_mode
    full_xi = (
        (jnp.sum(own) == 11)
        & jnp.all(~own | (roster.is_goalkeeper == (ordinal == 0)))
        & (jnp.sum(ctx.participating & own[None, :], axis=-1) == 11)
    )
    phase_ok = (
        own_support_phase(observations, roster, state, controlled_team)
        & full_xi
        & finite
        & (role_index == ordinal[ctx.self_index])
    )
    if tactic == "inverted_4231":
        phase_ok &= (mode >= 0) & (mode <= 2)
    possessors = observations.players.possessor
    has_carrier = jnp.sum(possessors, axis=-1) == 1
    carrier = jnp.argmax(possessors, axis=-1)
    phase_ok &= ~has_carrier | active[rows, carrier]
    protected = (
        back_mask
        | pivot_mask
        | (has_carrier & (ctx.self_index == carrier))
        | (state.planned_receiver == ctx.self_index)
        | (state.loose_chaser == ctx.self_index)
        | (
            jnp.linalg.norm(ctx.ball_position[:, :2] - ctx.self_position, axis=-1)
            <= CONTACT_PRESERVE_M
        )
    )

    # Tactic-specific semantics, never Alonso's hard-coded WM slots copied to
    # a four-back XI. The protected back/pivot masks remain authoritative.
    if tactic == "positional_433":
        left_runner, right_runner = jnp.full(n, 8), jnp.full(n, 6)
        # Existing fullback triangle outlets and single DM stay exact.
        attack_slots = (role_index >= 6) & (role_index <= 10)
    elif tactic == "inverted_4231":
        left_runner = jnp.full(n, 5)
        right_runner = jnp.where(mode == 2, 9, 8)
        attack_slots = (
            (role_index == 5) | (role_index >= 7) | ((role_index == 4) & (mode == 2))
        ) & (role_index <= 10)
    else:
        left_runner, right_runner = jnp.full(n, 7), jnp.full(n, 9)
        # DM5/CB1,2, covering6/8 and the *observed-cover-gated* FB3/4 remain
        # wholly owned by the existing central-pivot mechanism.
        attack_slots = (role_index == 7) | (role_index == 9) | (role_index == 10)
    near_runner = jnp.where(side < 0, left_runner, right_runner)
    far_runner = jnp.where(side < 0, right_runner, left_runner)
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
    short_channel = jnp.linalg.norm(channel - ball, axis=-1) <= MAX_LINK_DISTANCE_M
    channel_context = channel_valid & (ball[:, 0] >= 0.0) & short_channel
    offered = channel_context & (role_index == near_runner)
    target = jnp.where(offered[:, None], channel, attack)

    contact = observations.possession.last_contact
    actor_flags = observations.players.last_actor
    passer = jnp.argmax(actor_flags, axis=-1)
    pass_flight = (
        phase_ok
        & ~has_carrier
        & (jnp.sum(possessors, axis=-1) == 0)
        & (jnp.sum(actor_flags, axis=-1) == 1)
        & own[passer]
        & active[rows, passer]
        & (contact.intent == INTENT_PASS)
        & (contact.outcome == OUTCOME_RELEASE)
        & contact.kick_applied
    )
    passer_role = ordinal[passer]
    if tactic == "positional_433":
        attacking_passer = (passer_role >= 6) & (passer_role <= 10)
    elif tactic == "inverted_4231":
        attacking_passer = (
            (passer_role == 5)
            | ((passer_role >= 7) & (passer_role <= 10))
            | ((passer_role == 4) & (mode == 2))
        )
    else:
        attacking_passer = (passer_role == 7) | (passer_role == 9) | (passer_role == 10)
    give_context = pass_flight & attacking_passer & channel_context
    give_go = give_context & (ctx.self_index == passer)
    give_target = channel + jnp.stack((jnp.full(n, 4.0), side * 5.0), axis=-1)
    target = jnp.where(give_go[:, None], give_target, target)
    # Choose a distinct uncommitted advanced role, never a defending pivot or
    # fullback borrowed from a different observer's state.
    candidates = jnp.stack((near_runner, jnp.full(n, 10), far_runner), axis=-1)
    slots = jnp.argmax(
        own[None, None, :] & (ordinal[None, None, :] == candidates[:, :, None]), axis=-1
    )
    valid = (
        active[rows[:, None], slots]
        & (slots != passer[:, None])
        & (slots != state.planned_receiver[:, None])
        & (slots != state.loose_chaser[:, None])
    )
    selected = slots[rows, jnp.argmax(valid, axis=-1)]
    third_man = give_context & jnp.any(valid, axis=-1) & (ctx.self_index == selected)
    target = jnp.where(third_man[:, None], channel, target)
    offered |= give_go | third_man
    target = target.at[:, 0].set(jnp.minimum(target[:, 0], geometry.offside))
    extents = jnp.asarray((half_length, half_width), jnp.float32)
    target = jnp.clip(target, -0.96 * extents, 0.96 * extents)
    reachable = (
        jnp.linalg.norm(target - ctx.self_position, axis=-1) <= MAX_SUPPORT_TRAVEL_M
    )
    enabled = phase_ok & attack_slots & offered & ~protected & reachable
    fallback = jnp.where(
        jnp.isfinite(attack),
        attack,
        jnp.nan_to_num(ctx.self_position, nan=0.0, posinf=0.0, neginf=0.0),
    )
    return HalfspaceTargets(
        jnp.where(enabled[:, None], target, fallback).astype(jnp.float32),
        enabled,
        channel_valid,
        jnp.where(channel_valid[:, None], geometry.midpoint, 0.0),
        jnp.where(channel_valid[:, None], geometry.defenders, NO_PLAYER).astype(
            jnp.int32
        ),
        jnp.where(enabled, PHASE_CHANNEL, PHASE_NONE).astype(jnp.int32),
        jnp.where(pass_flight, passer, NO_PLAYER).astype(jnp.int32),
        give_go & enabled,
        third_man & enabled,
        jnp.zeros(n, jnp.bool_),
    )


__all__ = ["HALFSPACE_SCHEMA", "HalfspaceTargets", "four_back_channel_targets"]
