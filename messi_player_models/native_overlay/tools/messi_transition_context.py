"""Isolated observation-causal turnover context; no native-policy modification.

This module deliberately lives outside the pinned FootballWorld source manifest.
It neither executes a football action nor changes weights, rewards, or services.
Durations and normalization horizons are explicit experiment design choices.

Loss/regain mean CONFIRMED changes between observed controlled teams. A loose
ball, including a pass in flight, preserves the last reliably controlled side;
it does not itself manufacture a turnover. Ages start at confirmation, not at
an inferred earlier instant. Public ``previous_team`` and ``control_ticks`` are
not turnover clocks and are intentionally unused. Every observation row evolves
independently; only public roster identity changes invalidate all rows together.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_PASS, OUTCOME_RELEASE

TRANSITION_SCHEMA = "messi.observed-transition-context/1"
UNKNOWN_CONTROL, OWN_CONTROL, OPPONENT_CONTROL = range(3)
TRANSITION_FEATURE_NAMES = (
    "own_control",
    "opponent_control",
    "loose_ball",
    "own_pass_in_flight",
    "last_control_own",
    "last_control_opponent",
    "confirmed_loss",
    "confirmed_regain",
    "loss_age_valid",
    "loss_age_fraction",
    "regain_age_valid",
    "regain_age_fraction",
    "context_valid",
    "context_invalid",
)
TRANSITION_FEATURE_COUNT = len(TRANSITION_FEATURE_NAMES)


class TransitionMemory(NamedTuple):
    """Fixed-shape PyTree; row fields and public roster signatures have size N."""

    last_tick: jax.Array
    last_period: jax.Array
    observer_player_id: jax.Array
    observer_generation: jax.Array
    observer_team: jax.Array
    last_control_class: jax.Array
    loss_tick: jax.Array
    regain_tick: jax.Array
    loss_event: jax.Array
    regain_event: jax.Array
    observed_class: jax.Array
    own_pass_in_flight: jax.Array
    context_valid: jax.Array
    discontinuity: jax.Array
    roster_player_id: jax.Array
    roster_generation: jax.Array
    roster_team: jax.Array


class TransitionContext(NamedTuple):
    memory: TransitionMemory
    features: jax.Array
    loss_event: jax.Array
    regain_event: jax.Array
    loss_age_seconds: jax.Array
    regain_age_seconds: jax.Array
    loss_age_valid: jax.Array
    regain_age_valid: jax.Array
    last_control_class: jax.Array
    own_pass_in_flight: jax.Array
    loose_ball: jax.Array
    invalid: jax.Array
    discontinuity: jax.Array


def initial_transition_memory(player_count: int) -> TransitionMemory:
    """Initialize an episode with no inferred prior control or event."""
    if type(player_count) is not int or player_count <= 0:
        raise ValueError("player_count must be a positive integer")
    unknown = jnp.full((player_count,), -1, jnp.int32)
    control = jnp.zeros((player_count,), jnp.int32)
    false = jnp.zeros((player_count,), jnp.bool_)
    return TransitionMemory(
        last_tick=unknown,
        last_period=unknown,
        observer_player_id=unknown,
        observer_generation=unknown,
        observer_team=unknown,
        last_control_class=control,
        loss_tick=unknown,
        regain_tick=unknown,
        loss_event=false,
        regain_event=false,
        observed_class=unknown,
        own_pass_in_flight=false,
        context_valid=false,
        discontinuity=false,
        roster_player_id=unknown,
        roster_generation=unknown,
        roster_team=unknown,
    )


def _require_array(name, value, shape, dtype):
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")


def _validate_static_inputs(observations, roster, memory):
    """Shape/dtype checks only: safe during tracing, without host array copies."""
    if not isinstance(memory, TransitionMemory):
        raise TypeError("memory must be TransitionMemory")
    n = observations.valid.shape[0]
    if n <= 0:
        raise ValueError("observations must contain at least one observer")
    vectors = (
        ("valid", observations.valid, jnp.bool_),
        ("player_index", observations.self_state.player_index, jnp.int32),
        ("control_tick", observations.match.control_tick, jnp.int32),
        ("period", observations.match.clock.period, jnp.int32),
        ("ball.live", observations.ball.live, jnp.bool_),
        ("restart.kind", observations.restart.kind, jnp.int32),
        ("restart_release.active", observations.restart_release.active, jnp.bool_),
        (
            "restart_release.untouched",
            observations.restart_release.untouched,
            jnp.bool_,
        ),
        ("last_contact.intent", observations.possession.last_contact.intent, jnp.int32),
        (
            "last_contact.outcome",
            observations.possession.last_contact.outcome,
            jnp.int32,
        ),
        (
            "last_contact.kick_applied",
            observations.possession.last_contact.kick_applied,
            jnp.bool_,
        ),
        ("roster.player_id", roster.player_id, jnp.int32),
        ("roster.slot_generation", roster.slot_generation, jnp.int32),
        ("roster.team_id", roster.team_id, jnp.int32),
    )
    for name, value, dtype in vectors:
        _require_array(name, value, (n,), dtype)
    for name in ("on_pitch", "sent_off", "possessor", "last_actor"):
        _require_array(name, getattr(observations.players, name), (n, n), jnp.bool_)
    _require_array(
        "ball.relative_state", observations.ball.relative_state, (n, 9), jnp.float32
    )
    booleans = {
        "loss_event",
        "regain_event",
        "own_pass_in_flight",
        "context_valid",
        "discontinuity",
    }
    for name, value in zip(memory._fields, memory, strict=True):
        _require_array(name, value, (n,), jnp.bool_ if name in booleans else jnp.int32)
    return n


def advance_transition_context(
    observations,
    roster,
    memory: TransitionMemory,
    *,
    control_fps: float,
    horizon_seconds: float = 10.0,
    reset=False,
) -> TransitionContext:
    """Advance exactly once per observed control frame, without private state.

    ``reset`` is a boolean scalar or N-vector. Callers MUST reset at each fresh
    episode: no public episode identifier distinguishes two episodes with the
    same clock and roster. Tick gaps/backtracking, period or identity changes,
    malformed/invalid observations, dead balls and restarts discard history.
    A discontinuity seeds present reliable ownership but emits no turnover.

    Identical duplicate ticks retain the same event bits and ages; they are not
    new training samples. Conflicting duplicate control/flight facts revoke
    history. Invalid or restart inputs revoke even on a duplicate tick. Bootstrap
    callers may use this pure result without committing its returned memory.

    Both event ages record the most recent confirmed event of that kind, remain
    valid after the other kind, and saturate at ``horizon_seconds``. Their valid
    bits distinguish a real event at age zero from an unavailable event. Loose
    ball is a valid observed no-owner state; invalid is NEVER encoded as loose.
    A missing/stale last-contact actor disables pass-flight attribution, not
    independently valid current possession. Unmanaged roster generation -1 is
    supported: changed player IDs still revoke, but same-ID reuse with unknown
    generation is unobservable and requires an explicit caller reset.
    """
    for name, value in (
        ("control_fps", control_fps),
        ("horizon_seconds", horizon_seconds),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a static finite real number")
        # A subnormal positive divisor may flush to zero on a JAX backend.
        if not math.isfinite(value) or not 2.0**-126 <= value <= 10000:
            raise ValueError(f"{name} must be positive normal float32 and <= 10000")
    n = _validate_static_inputs(observations, roster, memory)
    reset = jnp.asarray(reset)
    if reset.dtype != jnp.bool_ or reset.shape not in ((), (n,)):
        raise ValueError("reset must be a boolean scalar or observer vector")

    rows = jnp.arange(n, dtype=jnp.int32)
    index = observations.self_state.player_index
    index_valid = (index >= 0) & (index < n)
    safe = jnp.clip(index, 0, n - 1)
    coverage = jnp.bincount(safe, weights=index_valid.astype(jnp.int32), length=n)
    team = roster.team_id[safe]
    identity = roster.player_id[safe]
    generation = roster.slot_generation[safe]
    participating = observations.players.on_pitch & ~observations.players.sent_off
    possessor = observations.players.possessor
    count = jnp.sum(possessor, axis=-1)
    same_team = roster.team_id[None, :] == team[:, None]
    own = (count == 1) & jnp.any(possessor & same_team, axis=-1)
    opponent = (count == 1) & ~own
    tick = observations.match.control_tick
    period = observations.match.clock.period
    roster_valid = (
        jnp.all((roster.team_id == 0) | (roster.team_id == 1))
        & jnp.all(roster.player_id >= 0)
        & jnp.all(roster.slot_generation >= -1)
        & jnp.all(jnp.diff(jnp.sort(roster.player_id)) != 0)
    )
    valid = (
        observations.valid
        & index_valid
        & (coverage[safe] == 1)
        & participating[rows, safe]
        & roster_valid
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & ~(
            observations.restart_release.active & observations.restart_release.untouched
        )
        & ((period == 1) | (period == 2))
        & (tick >= 0)
        & (tick < jnp.iinfo(jnp.int32).max)
        & (count <= 1)
        & ~jnp.any(possessor & ~participating, axis=-1)
        & jnp.all(jnp.isfinite(observations.ball.relative_state), axis=-1)
    )
    last_actor = observations.players.last_actor
    actor_count = jnp.sum(last_actor, axis=-1)
    contact = observations.possession.last_contact
    pass_release = (
        (contact.intent == INTENT_PASS)
        & (contact.outcome == OUTCOME_RELEASE)
        & contact.kick_applied
    )
    actor_valid = (actor_count == 1) & ~jnp.any(last_actor & ~participating, axis=-1)
    own_flight = (
        valid
        & (count == 0)
        & pass_release
        & actor_valid
        & jnp.any(last_actor & same_team, axis=-1)
    )
    current = jnp.where(
        own,
        OWN_CONTROL,
        jnp.where(opponent, OPPONENT_CONTROL, UNKNOWN_CONTROL),
    ).astype(jnp.int32)
    current = jnp.where(valid, current, -1).astype(jnp.int32)
    roster_changed = (
        jnp.any(roster.player_id != memory.roster_player_id)
        | jnp.any(roster.slot_generation != memory.roster_generation)
        | jnp.any(roster.team_id != memory.roster_team)
    )
    identity_same = (
        (identity == memory.observer_player_id)
        & (generation == memory.observer_generation)
        & (team == memory.observer_team)
        & ~roster_changed
    )
    duplicate = tick == memory.last_tick
    previous_tick = jnp.clip(memory.last_tick, -1, jnp.iinfo(jnp.int32).max - 1)
    consecutive = (
        (memory.last_tick >= 0)
        & (memory.last_tick < jnp.iinfo(jnp.int32).max)
        & (tick == previous_tick + jnp.int32(1))
    )
    same_facts = (current == memory.observed_class) & (
        own_flight == memory.own_pass_in_flight
    )
    continuous = (
        valid
        & memory.context_valid
        & identity_same
        & (period == memory.last_period)
        & ~reset
        & (consecutive | (duplicate & same_facts))
    )
    advancing = continuous & consecutive
    discontinuity = jnp.where(continuous & duplicate, memory.discontinuity, ~continuous)
    loss = (
        advancing
        & (memory.last_control_class == OWN_CONTROL)
        & (current == OPPONENT_CONTROL)
    )
    regain = (
        advancing
        & (memory.last_control_class == OPPONENT_CONTROL)
        & (current == OWN_CONTROL)
    )
    loss = loss | (continuous & duplicate & memory.loss_event)
    regain = regain | (continuous & duplicate & memory.regain_event)
    last_control = jnp.where(
        valid & (current != UNKNOWN_CONTROL),
        current,
        jnp.where(continuous, memory.last_control_class, UNKNOWN_CONTROL),
    ).astype(jnp.int32)
    loss_tick = jnp.where(
        loss, tick, jnp.where(continuous, memory.loss_tick, -1)
    ).astype(jnp.int32)
    regain_tick = jnp.where(
        regain, tick, jnp.where(continuous, memory.regain_tick, -1)
    ).astype(jnp.int32)

    def age(event_tick):
        available = valid & (event_tick >= 0) & (event_tick <= tick)
        # Clip integer timestamps before subtraction: invalid sentinels and
        # malformed stored timestamps cannot overflow the int32 difference.
        elapsed = jnp.maximum(tick, 0) - jnp.clip(event_tick, 0, jnp.maximum(tick, 0))
        seconds = jnp.minimum(
            elapsed.astype(jnp.float32) / jnp.float32(control_fps),
            jnp.float32(horizon_seconds),
        )
        return jnp.where(available, seconds, jnp.float32(0)), available

    loss_age, loss_valid = age(loss_tick)
    regain_age, regain_valid = age(regain_tick)
    loose = valid & (count == 0)
    features = jnp.stack(
        (
            valid & own,
            valid & opponent,
            loose,
            own_flight,
            last_control == OWN_CONTROL,
            last_control == OPPONENT_CONTROL,
            loss,
            regain,
            loss_valid,
            loss_age / jnp.float32(horizon_seconds),
            regain_valid,
            regain_age / jnp.float32(horizon_seconds),
            valid,
            ~valid,
        ),
        axis=-1,
    ).astype(jnp.float32)
    next_memory = TransitionMemory(
        tick,
        period,
        identity,
        generation,
        team,
        last_control,
        loss_tick,
        regain_tick,
        loss,
        regain,
        current,
        own_flight,
        valid,
        discontinuity,
        roster.player_id,
        roster.slot_generation,
        roster.team_id,
    )
    return TransitionContext(
        next_memory,
        features,
        loss,
        regain,
        loss_age,
        regain_age,
        loss_valid,
        regain_valid,
        last_control,
        own_flight,
        loose,
        ~valid,
        discontinuity,
    )


__all__ = [
    "OPPONENT_CONTROL",
    "OWN_CONTROL",
    "TRANSITION_FEATURE_COUNT",
    "TRANSITION_FEATURE_NAMES",
    "TRANSITION_SCHEMA",
    "UNKNOWN_CONTROL",
    "TransitionContext",
    "TransitionMemory",
    "advance_transition_context",
    "initial_transition_memory",
]
