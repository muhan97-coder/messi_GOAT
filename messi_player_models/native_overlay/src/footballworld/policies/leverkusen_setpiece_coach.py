"""Authored persistent-identity restart specialists, not manager learning.

Keep the reference coach's formations/substitutions/opponent behavior. Only
our attacking free-kick, corner and penalty taker request changes, through the
existing legal manager API. Priorities are explicit role-inspired preferences;
they do not invent measured kick skill, dominant foot, or a new ability budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from footballworld.core.constants import RK_CORNER, RK_FREEKICK, RK_PENALTY
from footballworld.policies.manager import NO_POLICY_PARAMETERS


@dataclass(frozen=True, slots=True)
class SetPieceSpecialists:
    corner_ids: tuple[int, ...]
    free_kick_ids: tuple[int, ...]
    penalty_ids: tuple[int, ...]

    def __post_init__(self):
        for values in (self.corner_ids, self.free_kick_ids, self.penalty_ids):
            if not isinstance(values, tuple) or not 1 <= len(values) <= 32:
                raise ValueError(
                    "specialist priorities must be nonempty tuples of at most 32 IDs"
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= 2_147_483_647
                for value in values
            ):
                raise ValueError(
                    "specialist player IDs must be nonnegative int32 integers"
                )
            if len(set(values)) != len(values):
                raise ValueError("specialist priority IDs must be unique")


def default_setpiece_specialists(controlled_team):
    base = 1000 + 1000 * controlled_team
    return SetPieceSpecialists(
        tuple(base + x for x in (8, 9, 6, 5)),
        tuple(base + x for x in (8, 9, 6, 10)),
        tuple(base + x for x in (10, 8, 9, 6)),
    )


@dataclass(frozen=True, slots=True)
class SpecialistSetPieceCoach:
    reference: object
    controlled_team: int = 0
    specialists: SetPieceSpecialists | None = None

    def __post_init__(self):
        if isinstance(self.controlled_team, bool) or self.controlled_team not in (0, 1):
            raise ValueError("controlled_team must be 0 or 1")
        if self.specialists is None:
            object.__setattr__(
                self, "specialists", default_setpiece_specialists(self.controlled_team)
            )
        elif not isinstance(self.specialists, SetPieceSpecialists):
            raise TypeError("specialists must be SetPieceSpecialists")

    def initialize(self, observations, parameters=NO_POLICY_PARAMETERS):
        return self.reference.initialize(observations, parameters)

    def step(self, observations, match_key, state, parameters=NO_POLICY_PARAMETERS):
        proposal = self.reference.step(observations, match_key, state, parameters)
        team = self.controlled_team
        field = observations.on_field
        substitutions = proposal.command.substitutions
        ids = field.player_id[team]
        # Never confuse a vacated slot with its old identity. A later boundary
        # can rank the accepted replacement by its own observed player ID.
        outgoing = jnp.any(
            substitutions.requested[team, :, None]
            & (substitutions.outgoing_index[team, :, None] == jnp.arange(ids.shape[0])),
            axis=0,
        )
        eligible = (
            field.active[team]
            & field.team_mask[team]
            & ~field.sent_off[team]
            & ~field.is_goalkeeper[team]
            & ~outgoing
            & (ids >= 0)
        )
        kind = observations.restart_kind[team]
        own = observations.valid[team] & (observations.restart_team[team] == team)
        # Manager transactions apply substitution projections atomically. Do
        # not guess accepted incoming identities; retain the reference taker
        # proposal for any own-team substitution boundary instead.
        own &= ~jnp.any(substitutions.requested[team])
        attacking = (
            observations.restart_position[team, 0] * observations.attack_direction[team]
            > 0.0
        )
        takers = proposal.command.set_piece_takers
        for restart, priorities in (
            (RK_CORNER, self.specialists.corner_ids),
            (RK_FREEKICK, self.specialists.free_kick_ids),
            (RK_PENALTY, self.specialists.penalty_ids),
        ):
            priority = jnp.array(priorities, dtype=jnp.int32)
            matches = ids[:, None] == priority[None, :]
            rank = jnp.min(
                jnp.where(matches, jnp.arange(priority.shape[0]), priority.shape[0]),
                axis=-1,
            )
            # Active unranked replacements remain a legal deterministic
            # fallback; smallest ID breaks ties, not a fabricated skill score.
            best_rank = jnp.min(jnp.where(eligible, rank, priority.shape[0] + 1))
            ranked = eligible & (rank == best_rank)
            best_id = jnp.min(jnp.where(ranked, ids, jnp.iinfo(jnp.int32).max))
            # INT32_MAX is a valid persistent ID, not an exclusive sentinel.
            # Keep eligibility in the final tie mask as well as the reduction.
            selected = jnp.argmax(ranked & (ids == best_id)).astype(jnp.int32)
            request = own & (kind == restart) & jnp.any(eligible)
            if restart == RK_FREEKICK:
                request &= attacking
            takers = takers._replace(
                requested=takers.requested.at[team, restart].set(
                    takers.requested[team, restart] | request
                ),
                player_slot=takers.player_slot.at[team, restart].set(
                    jnp.where(request, selected, takers.player_slot[team, restart])
                ),
            )
        return proposal._replace(
            command=proposal.command._replace(set_piece_takers=takers)
        )
