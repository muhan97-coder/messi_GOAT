"""Opt-in role-aligned support through causally witnessed own ground passes.

These are movement-v5 policy seams, not physics changes or future possession
knowledge. Ordinary loose balls, opponent possession and restart setup retain
native authority. Carrier/receiver/chaser/contact guards remain with callers.
"""

from __future__ import annotations

import jax.numpy as jnp

from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_PASS, OUTCOME_RELEASE

# Current pinned native ground-ball seam: ball radius .11 m + .08 m.
# Aerial MOVE pursuit starts above this, before the older support .5 m cap.
MAX_OWN_PASS_HEIGHT_M = 0.19


def own_support_phase(observations, roster, state, controlled_team):
    """One bool per observer: own ground control OR verified own ground PASS.

    Memory alone is insufficient. Require visible public contact provenance,
    a unique active releasing teammate and no present controller for flight.
    The native-updated possession lineage must agree. No SHOT/CLEAR/unknown
    loose-ball bridge, cross-observer pooling, or future receiver assumption.
    Aerial pursuit uses additional native actors not represented by the stored
    ground receiver/chaser IDs. Keep its complete movement authority intact.
    """
    rows = jnp.arange(observations.valid.shape[0])
    index = observations.self_state.player_index
    active = observations.players.on_pitch & ~observations.players.sent_off
    possessor = observations.players.possessor
    count = jnp.sum(possessor, axis=-1)
    own = roster.team_id == controlled_team
    controlled = (
        (count == 1)
        & jnp.any(possessor & active & own[None, :], axis=-1)
        & (observations.ball.relative_state[:, 2] <= 0.5)
    )
    last_actor = observations.players.last_actor
    own_releaser = (jnp.sum(last_actor, axis=-1) == 1) & jnp.any(
        last_actor & active & own[None, :], axis=-1
    )
    contact = observations.possession.last_contact
    flight = (
        (count == 0)
        & (observations.ball.relative_state[:, 2] <= MAX_OWN_PASS_HEIGHT_M)
        & own_releaser
        & (contact.intent == INTENT_PASS)
        & (contact.outcome == OUTCOME_RELEASE)
        & contact.kick_applied
        & (
            (observations.possession.previous_team == controlled_team)
            | (contact.restart_kind != RK_NONE)
        )
    )
    return (
        observations.valid
        & active[rows, index]
        & (roster.team_id[index] == controlled_team)
        & ~roster.is_goalkeeper[index]
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & ~(
            observations.restart_release.active & observations.restart_release.untouched
        )
        & jnp.all(jnp.isfinite(observations.ball.relative_state), axis=-1)
        & (observations.ball.relative_state[:, 2] >= 0.0)
        & (observations.ball.relative_state[:, 2] <= 0.5)
        & (state.possession_team == controlled_team)
        & (state.possession_age >= 0)
        & (controlled | flight)
    )
