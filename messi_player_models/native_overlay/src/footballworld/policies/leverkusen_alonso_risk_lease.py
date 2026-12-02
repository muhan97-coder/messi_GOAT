"""Singleton Alonso runner permission from common public signals only.

This is an authored coordination prior, not learned management or hidden team
vision. Current SI observations expose the whole pitch to every valid observer
(environment/observation.py); we nevertheless require common-signal agreement.
No player position, stamina, native row memory or opponent geometry is pooled.
Local planning/contact safety remains the caller's responsibility. Only the
far wingback is nominated; near-wingback underlaps are explicitly deferred.
"""

from __future__ import annotations

import math
import numbers
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_PASS, OUTCOME_RELEASE
from footballworld.policies.leverkusen_movement import MAX_OWN_PASS_HEIGHT_M

LEASE_SCHEMA = "footballworld.alonso-risk-lease/1"
SIDE_DEADBAND_M = 4.0
SIDE_CONFIRM_SECONDS = 0.5
MIN_COMMIT_SECONDS = 1.5
EXPIRY_SECONDS = 2.5
# Reconstruction self_xy + relative_ball incurs float32 rounding. This is an
# agreement tolerance, not permission to merge different observers' estimates.
PUBLIC_BALL_TOLERANCE_M = 1e-4


class RiskLease(NamedTuple):
    side: jax.Array
    candidate_side: jax.Array
    candidate_since_tick: jax.Array
    runner_slot: jax.Array
    runner_player_id: jax.Array
    runner_generation: jax.Array
    lease_epoch: jax.Array
    commit_until_tick: jax.Array
    expiry_tick: jax.Array
    last_tick: jax.Array
    last_period: jax.Array
    public_valid: jax.Array
    own_support: jax.Array
    last_release_actor: jax.Array
    release_latched: jax.Array
    last_owner: jax.Array
    armed: jax.Array
    defensive_side: jax.Array
    defensive_candidate_side: jax.Array
    defensive_candidate_since_tick: jax.Array


def initial_risk_lease():
    """Empty scalar PyTree; recurrent memory is separate from all 20 weights."""
    return RiskLease(
        *(jnp.int32(x) for x in (0, 0, -1, -1, -1, -1, 0, -1, -1, -1, -1)),
        jnp.bool_(False),
        jnp.bool_(False),
        jnp.int32(-1),
        jnp.bool_(False),
        jnp.int32(-1),
        jnp.bool_(False),
        jnp.int32(0),
        jnp.int32(0),
        jnp.int32(-1),
    )


def advance_risk_lease(observations, roster, state, *, controlled_team, control_fps):
    """Advance once per real decision and broadcast the returned single token.

    Repeating the same input tick is idempotent (invalid public input still
    revokes). Skipped/backward ticks, period changes, identity changes and any
    unsupported possession revoke before commitment. A persistent PASS contact
    does not renew expiry: renewal requires a new release edge. Expired leases
    cannot immediately recreate themselves under unchanged continuous control.
    """
    if type(controlled_team) is not int or controlled_team not in (0, 1):
        raise ValueError("controlled_team must be integer 0 or 1")
    if (
        isinstance(control_fps, bool)
        or not isinstance(control_fps, numbers.Real)
        or not math.isfinite(control_fps)
        or not 0 < control_fps <= 10000
    ):
        raise ValueError("control_fps must be finite and positive, at most 10000")
    if not isinstance(state, RiskLease):
        raise TypeError("state must be RiskLease")
    confirm = max(1, math.ceil(SIDE_CONFIRM_SECONDS * control_fps))
    commit = max(1, math.ceil(MIN_COMMIT_SECONDS * control_fps))
    lifetime = max(1, math.ceil(EXPIRY_SECONDS * control_fps))
    n = roster.team_id.shape[0]
    index = observations.self_state.player_index
    safe_index = jnp.clip(index, 0, n - 1)
    own_slots = roster.team_id == controlled_team
    own_row = (index >= 0) & (index < n) & own_slots[safe_index]
    available = own_row & observations.valid
    canonical = jnp.argmin(jnp.where(available, safe_index, n))
    active = observations.players.on_pitch & ~observations.players.sent_off
    participating = active[canonical] & own_slots
    rows = own_row & participating[safe_index]
    # Every participating own slot must have exactly one valid observer row.
    coverage = jnp.sum(
        (index[:, None] == jnp.arange(n)[None, :]) & observations.valid[:, None],
        axis=0,
    )
    valid = (
        jnp.any(available)
        & (jnp.sum(own_slots) == 11)
        & jnp.any(participating)
        & jnp.all(jnp.where(participating, coverage == 1, True))
        & jnp.all(jnp.where(rows, observations.valid, True))
    )

    def agrees(value):
        agreement = value == value[canonical]
        if value.ndim > 1:
            agreement = jnp.all(agreement, axis=tuple(range(1, value.ndim)))
        return jnp.all(jnp.where(rows, agreement, True))

    ball = jnp.concatenate(
        (
            observations.self_state.position + observations.ball.relative_state[:, :2],
            observations.ball.relative_state[:, 2:3],
        ),
        axis=-1,
    )
    finite_ball = jnp.all(jnp.isfinite(ball), axis=-1)
    valid &= jnp.all(
        jnp.where(
            rows,
            finite_ball
            & jnp.all(
                jnp.abs(ball - ball[canonical]) <= PUBLIC_BALL_TOLERANCE_M, axis=-1
            ),
            True,
        )
    )
    # Exact consensus only for the common fields used by this state machine.
    public = (
        observations.players.on_pitch,
        observations.players.sent_off,
        observations.players.possessor,
        observations.players.last_actor,
        observations.ball.live,
        observations.match.control_tick,
        observations.match.clock.period,
        observations.restart.kind,
        observations.restart.team,
        observations.restart_release.active,
        observations.restart_release.untouched,
        observations.possession.previous_team,
        observations.possession.control_ticks,
        *observations.possession.last_contact,
    )
    for value in public:
        valid &= agrees(value)
    tick = observations.match.control_tick[canonical]
    period = observations.match.clock.period[canonical]
    valid &= (tick >= 0) & (tick < jnp.iinfo(jnp.int32).max - lifetime)
    valid &= (period == 1) | (period == 2)
    # Reject identity aliasing rather than silently assigning a slot fallback.
    duplicates = roster.player_id[:, None] == roster.player_id[None, :]
    valid &= ~jnp.any(
        duplicates
        & participating[:, None]
        & participating[None, :]
        & ~jnp.eye(n, dtype=bool)
    )
    valid &= jnp.all(jnp.where(participating, roster.player_id >= 0, True))
    valid &= jnp.all(jnp.where(participating, roster.slot_generation >= 0, True))
    p = observations.players.possessor[canonical]
    actor_flags = observations.players.last_actor[canonical]
    owner = jnp.where(jnp.sum(p) == 1, jnp.argmax(p), -1)
    actor = jnp.where(jnp.sum(actor_flags) == 1, jnp.argmax(actor_flags), -1)
    own_control = (jnp.sum(p) == 1) & jnp.any(p & participating)
    contact = observations.possession.last_contact
    release = (
        (actor >= 0)
        & jnp.any(actor_flags & participating)
        & (contact.intent[canonical] == INTENT_PASS)
        & (contact.outcome[canonical] == OUTCOME_RELEASE)
        & contact.kick_applied[canonical]
        & (observations.possession.previous_team[canonical] == controlled_team)
    )
    ground_pass = (
        (jnp.sum(p) == 0) & release & (ball[canonical, 2] <= MAX_OWN_PASS_HEIGHT_M)
    )
    support = (
        valid
        & observations.ball.live[canonical]
        & (observations.restart.kind[canonical] == RK_NONE)
        & ~(
            observations.restart_release.active[canonical]
            & observations.restart_release.untouched[canonical]
        )
        & (ball[canonical, 2] >= 0)
        & (ball[canonical, 2] <= 0.5)
        & (own_control | ground_pass)
    )
    fresh = state.last_tick < 0
    continuous = (tick == state.last_tick + 1) | (tick == state.last_tick)
    clock_ok = fresh | (continuous & (period == state.last_period))
    old_runner = jnp.clip(state.runner_slot, 0, n - 1)
    identity_ok = (state.runner_slot < 0) | (
        participating[old_runner]
        & (roster.player_id[old_runner] == state.runner_player_id)
        & (roster.slot_generation[old_runner] == state.runner_generation)
        & ~roster.is_goalkeeper[old_runner]
    )
    revoked = ~support | ~clock_ok | ~identity_ok
    new_release = release & (
        ~state.release_latched | (actor != state.last_release_actor)
    )
    new_control = own_control & (~state.own_support | (owner != state.last_owner))
    armed = (state.armed | new_control | new_release) & ~revoked
    raw_side = jnp.where(
        ball[canonical, 1] > SIDE_DEADBAND_M,
        1,
        jnp.where(ball[canonical, 1] < -SIDE_DEADBAND_M, -1, 0),
    ).astype(jnp.int32)
    # A public lateral responsibility is NOT an attacking-run permission.
    # Keep its own clock so losing possession immediately revokes the runner
    # without making the stoppers swap on every +/- central-ball fluctuation.
    # Ownerless/aerial intervals fail closed; no old possession is invented.
    defensive_valid = (
        valid
        & clock_ok
        & observations.ball.live[canonical]
        & (observations.restart.kind[canonical] == RK_NONE)
        & ~(
            observations.restart_release.active[canonical]
            & observations.restart_release.untouched[canonical]
        )
        & (owner >= 0)
        & active[canonical, jnp.clip(owner, 0, n - 1)]
        & (ball[canonical, 2] >= 0)
        & (ball[canonical, 2] <= MAX_OWN_PASS_HEIGHT_M)
    )
    defensive_candidate = jnp.where(defensive_valid, raw_side, 0).astype(jnp.int32)
    defensive_since = jnp.where(
        (defensive_candidate != 0)
        & (defensive_candidate == state.defensive_candidate_side),
        state.defensive_candidate_since_tick,
        jnp.where(defensive_candidate != 0, tick, -1),
    ).astype(jnp.int32)
    defensive_confirmed = (defensive_candidate != 0) & (
        tick - defensive_since >= confirm
    )
    defensive_side = jnp.where(
        defensive_valid,
        jnp.where(defensive_confirmed, defensive_candidate, state.defensive_side),
        0,
    ).astype(jnp.int32)
    candidate = jnp.where(revoked, 0, raw_side)
    since = jnp.where(
        (candidate != 0) & (candidate == state.candidate_side),
        state.candidate_since_tick,
        jnp.where(candidate != 0, tick, -1),
    )
    confirmed = (candidate != 0) & (tick - since >= confirm)
    may_switch = (state.runner_slot < 0) | (tick >= state.commit_until_tick)
    side = jnp.where(
        revoked, 0, jnp.where(confirmed & may_switch, candidate, state.side)
    ).astype(jnp.int32)
    ordinal = jnp.cumsum(own_slots.astype(jnp.int32)) - 1
    desired_role = jnp.where(side < 0, 7, 4)
    nominee = jnp.argmax(own_slots & (ordinal == desired_role))
    nominee_ok = participating[nominee] & ~roster.is_goalkeeper[nominee] & (side != 0)
    expired = (state.runner_slot >= 0) & (tick >= state.expiry_tick)
    expiry = jnp.where(
        new_release & ~revoked & ~expired & (state.runner_slot >= 0),
        tick + lifetime,
        state.expiry_tick,
    )
    retained = (state.runner_slot >= 0) & ~revoked & ~expired
    issue = (state.runner_slot < 0) & armed & nominee_ok & (ball[canonical, 0] >= 0)
    switch = retained & confirmed & may_switch & (nominee != state.runner_slot)
    switch &= nominee_ok
    runner = jnp.where(
        issue | switch, nominee, jnp.where(retained, state.runner_slot, -1)
    ).astype(jnp.int32)
    active_runner = runner >= 0
    safe_runner = jnp.clip(runner, 0, n - 1)
    result = RiskLease(
        side,
        candidate,
        since.astype(jnp.int32),
        runner,
        jnp.where(active_runner, roster.player_id[safe_runner], -1).astype(jnp.int32),
        jnp.where(active_runner, roster.slot_generation[safe_runner], -1).astype(
            jnp.int32
        ),
        state.lease_epoch + (runner != state.runner_slot).astype(jnp.int32),
        jnp.where(
            issue | switch,
            tick + commit,
            jnp.where(active_runner, state.commit_until_tick, -1),
        ).astype(jnp.int32),
        jnp.where(issue, tick + lifetime, jnp.where(active_runner, expiry, -1)).astype(
            jnp.int32
        ),
        tick.astype(jnp.int32),
        period.astype(jnp.int32),
        valid,
        support,
        jnp.where(release, actor, -1).astype(jnp.int32),
        release & valid,
        owner.astype(jnp.int32),
        armed & ~active_runner & (~expired | new_release | new_control),
        defensive_side,
        defensive_candidate,
        defensive_since,
    )
    # Duplicate reads may not age, mint, or extend a lease. Still fail closed if
    # a duplicate-tick public snapshot becomes contradictory or unsafe.
    same_tick = (tick == state.last_tick) & ~revoked
    result = jax.tree.map(
        lambda new, old: jnp.where(same_tick, old, new), result, state
    )
    # Defense can be unsafe while the legacy <=.5m own-control runner gate is
    # still valid. Its duplicate-tick rule must therefore revoke independently.
    same_defensive_tick = (tick == state.last_tick) & defensive_valid
    return result._replace(
        defensive_side=jnp.where(
            same_defensive_tick, state.defensive_side, defensive_side
        ),
        defensive_candidate_side=jnp.where(
            same_defensive_tick, state.defensive_candidate_side, defensive_candidate
        ),
        defensive_candidate_since_tick=jnp.where(
            same_defensive_tick,
            state.defensive_candidate_since_tick,
            defensive_since,
        ),
    )


__all__ = ["LEASE_SCHEMA", "RiskLease", "advance_risk_lease", "initial_risk_lease"]
