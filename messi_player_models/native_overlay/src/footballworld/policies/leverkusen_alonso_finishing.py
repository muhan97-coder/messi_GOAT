"""Alonso-only open-chance shot priors with unchanged learned action choices.

No shot quotas, role relabelling, new weights, or legal-mask relaxation. The
native planner still chooses physical aim/force and the learned macro decides
SHOT/PASS/DRIBBLE/CLEAR. A bounded authored log-odds prior makes an unmarked
wingback in the box, or an open midfielder outside it, worth exploring.
Coefficients are DESIGN PRIORS, not measured xG or desired shot percentages.
The exact adjusted prior is returned in the learner trace: collection and
gradient calculation must describe the same sampled distribution.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.constants import RK_NONE
from footballworld.policies.rule_based.context import build_rule_policy_context


class FinishingOpportunity(NamedTuple):
    wingback_box: jax.Array
    midfield_range: jax.Array
    distance: jax.Array
    nearest_defender: jax.Array
    lane_clearance: jax.Array


def finishing_opportunity(observations, roster, *, controlled_team, half_length=52.5):
    """One carrier's own visible geometry; never fill gaps from other rows."""
    ctx = build_rule_policy_context(observations, roster)
    rows = jnp.arange(observations.valid.shape[0])
    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    carriers = (
        observations.valid
        & (ctx.self_index == rows)
        & ctx.self_active
        & ~ctx.self_goalkeeper
        & (ctx.self_team == controlled_team)
        & observations.players.possessor[rows, ctx.self_index]
        & (jnp.sum(observations.players.possessor, axis=-1) == 1)
    )
    row = jnp.argmax(carriers)
    role = ordinal[ctx.self_index[row]]
    source = ctx.self_position[row]
    position = ctx.player_position[row, :, :2]
    opponent = ctx.opponent[row] & ~roster.is_goalkeeper
    finite = jnp.all(jnp.isfinite(source)) & jnp.all(
        ~ctx.opponent[row] | jnp.all(jnp.isfinite(position), axis=-1)
    )
    source = jnp.nan_to_num(source)
    position = jnp.nan_to_num(position)
    goal = jnp.asarray((half_length, 0.0), jnp.float32)
    delta = goal - source
    distance = jnp.linalg.norm(delta)
    relative = position - source
    nearest = jnp.sqrt(
        jnp.min(jnp.where(opponent, jnp.sum(relative**2, axis=-1), jnp.inf))
    )
    fraction = jnp.sum(relative * delta, axis=-1) / jnp.maximum(distance**2, 1e-6)
    separation = relative - jnp.clip(fraction, 0.0, 1.0)[:, None] * delta
    blocker = opponent & (fraction > 0.0) & (fraction < 1.0)
    clearance = jnp.sqrt(
        jnp.min(jnp.where(blocker, jnp.sum(separation**2, axis=-1), jnp.inf))
    )
    valid = (
        (jnp.sum(carriers) == 1)
        & (jnp.sum(own) == 11)
        & finite
        & ctx.ball_visible[row]
        & jnp.all(jnp.isfinite(observations.ball.relative_state[row]))
        & (observations.ball.relative_state[row, 2] >= 0.0)
        & (observations.ball.relative_state[row, 2] <= 0.5)
        & observations.ball.live[row]
        & (observations.restart.kind[row] == RK_NONE)
        & ~(
            observations.restart_release.active[row]
            & observations.restart_release.untouched[row]
        )
        & (source[0] < half_length - 0.75)
        & (clearance >= 1.5)
    )
    wingback = (
        valid
        & ((role == 4) | (role == 7))
        & (
            (source[0] >= half_length - 16.5)
            & (jnp.abs(source[1]) < 20.16)
            & (distance <= 22.0)
            & (nearest >= 3.0)
            & (jnp.abs(source[1]) <= (half_length - source[0]) * 1.25)
        )
    )
    midfielder = (
        valid
        & ((role == 5) | (role == 6) | (role == 8) | (role == 9))
        & (
            (distance >= 18.0)
            & (distance <= 28.0)
            & (source[0] >= half_length - 28.0)
            & (jnp.abs(source[1]) <= 14.0)
            & (nearest >= 4.0)
        )
    )
    return FinishingOpportunity(wingback, midfielder, distance, nearest, clearance)


def finishing_prior(features, mask, prior, opportunity):
    """Soft encouragement only for an already legal, positive-value shot."""
    # MACRO_FEATURE_NAMES: four one-hot blocks; value_shot is [0,12].
    value = features[0, 12]
    strength = jnp.where(opportunity.wingback_box, 0.7, 0.0) + jnp.where(
        opportunity.midfield_range, 0.35, 0.0
    )
    quality = jnp.clip((value - 0.025) / 0.10, 0.0, 1.0)
    bonus = jnp.where(mask[0] & jnp.isfinite(value), strength * quality, 0.0)
    return prior.at[0].add(bonus)


def select_alonso_possession(
    baseline,
    observations,
    roster,
    state,
    match_key,
    *,
    selector,
    parameters,
    training,
    controlled_team,
    half_length,
    movement_provenance=False,
):
    if type(movement_provenance) is not bool:
        raise TypeError("movement_provenance must be a static bool")
    opportunity = finishing_opportunity(
        observations, roster, controlled_team=controlled_team, half_length=half_length
    )

    def choose(stage, features, mask, prior, weights, key, learning):
        if stage == "macro":
            prior = finishing_prior(features, mask, prior, opportunity)
        return selector(stage, features, mask, prior, weights, key, learning)

    selected = baseline.step_with_possession_selector(
        observations,
        roster,
        state,
        match_key,
        selector=choose,
        parameters=parameters,
        training=training,
        controlled_team=controlled_team,
        **({"movement_provenance": True} if movement_provenance else {}),
    )
    trace = selected.possession_trace
    adjusted = finishing_prior(
        trace.macro_features, trace.macro_mask, trace.macro_prior_logits, opportunity
    )
    return selected._replace(
        possession_trace=trace._replace(macro_prior_logits=adjusted)
    )
