"""Transition-aware bounded defense movement with a recorded latent loss.

The pinned policy decides once. Its24weights and non-movement
actions remain unchanged. Existing turnover context is retained and augmented
by explicit coverage of confirmed-loss loose-ball phases and bounded corrections
to authored risk-cover moves. Nearest pressure, commitments and keeper remain protected. Four new actor/critic arrays learn a small correction
to its final decoded movement. A zero mean is exactly the original frozen move.
The fixed Normal latent is the stochastic policy: score-function gradients use
that recorded latent, including when the subsequent deterministic projection is
many-to-one. No likelihood of a clipped action is invented.

The movement cap and exploration scale are explicit experimental design priors,
not measured football constants. Importing this contract does not import JAX.
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from numbers import Real
from pathlib import Path
from typing import NamedTuple

BASE_ARRAY_NAMES = (
    "actor_w",
    "actor_b",
    "critic_w",
    "critic_b",
    "service_w",
    "macro_w",
    "onball_critic_w",
    "onball_critic_b",
    "defense_actor_w",
    "defense_actor_b",
    "defense_critic_w",
    "defense_critic_b",
    "keeper_actor_w",
    "keeper_actor_b",
    "keeper_critic_w",
    "keeper_critic_b",
    "setpiece_actor_w",
    "setpiece_actor_b",
    "setpiece_critic_w",
    "setpiece_critic_b",
    "offball_context_actor_w",
    "offball_context_critic_w",
    "defense_context_actor_w",
    "defense_context_critic_w",
)
RESIDUAL_FIELDS = (
    "residual_actor_w",
    "residual_actor_b",
    "residual_critic_w",
    "residual_critic_b",
)
ARRAY_NAMES = BASE_ARRAY_NAMES + RESIDUAL_FIELDS
RESIDUAL_ARRAY_NAMES = ARRAY_NAMES
TransitionDefenseParameters = NamedTuple(
    "TransitionDefenseParameters", [(name, object) for name in ARRAY_NAMES]
)
ResidualParameters = TransitionDefenseParameters
FEATURE_COUNT = 75
MAX_VELOCITY_DELTA = 0.10
LATENT_SIGMA = 0.35
RECENT_LOSS_SECONDS = 3.0
CONTEXT_HORIZON_SECONDS = 10.0
EXTRA_FEATURE_NAMES = (
    "ball_goalward_velocity",
    "ball_goalward_depth",
    "central_ball_fraction",
    "deepest_opponent_depth",
    "opponents_goalward_of_self_fraction",
    "teammates_goalward_of_ball_fraction",
    "self_goalward_of_ball",
    "recent_loss_strength",
)
POLICY_SCHEMA = "messi.transition-defense-policy/1"
CHECKPOINT_SCHEMA = "messi.transition-defense-a2c/1"
AUDIT_FIELDS = (
    "residual_features",
    "residual_latent",
    "residual_mean",
    "residual_value",
    "residual_log_prob",
    "residual_eligible",
    "residual_actual_move_before",
    "residual_actual_move_after",
    "residual_velocity_delta",
    "residual_finite",
    "residual_other_action_fields_exact",
    "residual_outside_eligible_unchanged",
    "residual_within_bound",
    "residual_training",
    "residual_zero_identity",
    "transition_phase",
    "transition_previous_eligible",
    "transition_risk_cover",
    "transition_protected",
    "transition_context_valid",
    "transition_nearest_pressure",
    "transition_guard",
    "transition_feature_finite",
)
POLICY_CONTRACT = {
    "schema": POLICY_SCHEMA,
    "base_parameter_count": 24,
    "learned_parameter_count": 4,
    "feature_count": FEATURE_COUNT,
    "feature_order": "original_motion51_then_original_transition14_then_actual_base_move2_then_public_defense8",
    "extra_feature_names": list(EXTRA_FEATURE_NAMES),
    "critic_native_move_columns": "zero11_12_and65_66",
    "original_policy_decisions": 1,
    "eligible": "public_opponent_control_or_confirmed_loss_loose_cover_with_protected_owners_excluded",
    "action": "decode_base_velocity_add_bounded_tanh_latent_project_unit_disk_encode",
    "maximum_normalized_velocity_delta_l2": MAX_VELOCITY_DELTA,
    "latent_normal_sigma": LATENT_SIGMA,
    "training": "fixed_normal_latent_score_function",
    "evaluation": "same_transform_of_actor_mean",
    "zero_mean_frozen_action": "byte_exact_original_command",
    "initial_actor": "zero_mean_weights_and_bias",
    "initial_critic": "warmstart_original_defense51_plus_context14_plus10zeros_and_bias",
    "entropy": "fixed_latent_normal_entropy_constant_no_trainable_scale",
    "base24_updates": 0,
    "recent_loss_seconds": 3.0,
    "observed_context_horizon_seconds": 10.0,
    "risk_cover": "bounded_final_move_correction_allowed; authored_targets_retained",
    "nearest_pressure": "nearest_active_own_outfield_player_to_ball_is_protected",
    "ball_height": "no_ground_height_filter_for_coverage_movement",
    "reward_profiles": ["defense_ratio2", "defense_ratio3"],
    "gamma": 0.99,
    "source_turnover_context": "already_present; this_version_extends_features_and_execution_coverage",
    "guard_failure": "retain_original_command_and_refuse_result_in_host",
}


def audit_defaults(n):
    """Fixed-shape state/trace defaults, shared by the baseline instrumentation."""
    import jax.numpy as jnp

    vector = lambda: jnp.zeros((n, 2), jnp.float32)
    scalar = lambda: jnp.zeros(n, jnp.float32)
    boolean = lambda: jnp.zeros(n, jnp.bool_)
    common = (
        jnp.zeros((n, FEATURE_COUNT), jnp.float32),
        vector(),
        vector(),
        scalar(),
        scalar(),
        boolean(),
        vector(),
        vector(),
        vector(),
        boolean(),
        boolean(),
        boolean(),
        boolean(),
        boolean(),
        boolean(),
    )
    return (*common, jnp.zeros(n, jnp.int32), *(boolean() for _ in range(7)))


class PublicDefenseGeometry(NamedTuple):
    extra: object
    valid: object
    context_valid: object
    opponent_control: object
    loose_ball: object
    recent_loss: object
    nearest_pressure: object
    ready: object


def public_defense_geometry(
    observations, roster, context, *, controlled_team, half_length=52.5, half_width=34.0
):
    """Current observation only; share one ball-distance matrix and masks.

    The native policy and original F51 feature builder are not called here.
    Unlike native self-relative distances, the additional distances are to the
    observed ball and serve the protected pressure owner. All design horizons
    and normalizations are explicit rather than calibrated football constants.
    """
    import jax.numpy as jnp

    n = observations.valid.shape[0]
    if (
        context.shape != (n, 14)
        or type(controlled_team) is not int
        or controlled_team not in (0, 1)
    ):
        raise ValueError("current14-feature context and explicit team required")
    rows = jnp.arange(n)
    raw_index = observations.self_state.player_index
    index = jnp.clip(raw_index, 0, n - 1)
    players = observations.players
    participating = players.on_pitch & ~players.sent_off
    same = roster.team_id[None, :] == roster.team_id[index, None]
    field = ~roster.is_goalkeeper[None, :]
    own_field = same & participating & field
    opposition = ~same & participating & field
    pos = observations.self_state.position
    velocity = observations.self_state.velocity
    ball = observations.ball.relative_state
    relative = players.relative_position
    finite = (
        jnp.all(jnp.isfinite(pos), axis=-1)
        & jnp.all(jnp.isfinite(velocity), axis=-1)
        & jnp.all(jnp.isfinite(ball), axis=-1)
        & jnp.all(jnp.all(jnp.isfinite(relative), axis=-1) | ~participating, axis=-1)
        & jnp.all(
            jnp.all(jnp.isfinite(players.relative_velocity), axis=-1) | ~participating,
            axis=-1,
        )
        & jnp.isfinite(players.stamina_long[rows, index])
        & jnp.isfinite(players.stamina_short[rows, index])
        & jnp.all(jnp.isfinite(context), axis=-1)
    )
    safe_relative = jnp.nan_to_num(relative)
    safe_ball = jnp.nan_to_num(ball)
    absolute = safe_relative + jnp.nan_to_num(pos)[:, None, :]
    absolute_ball = safe_ball[:, :2] + jnp.nan_to_num(pos)
    ball_distance2 = jnp.sum((safe_relative - safe_ball[:, None, :2]) ** 2, axis=-1)
    nearest_index = jnp.argmin(jnp.where(own_field, ball_distance2, jnp.inf), axis=-1)
    nearest = jnp.any(own_field, axis=-1) & (nearest_index == index)
    possession = players.possessor & participating
    count = jnp.sum(possession, axis=-1)
    own_control = (count == 1) & jnp.any(possession & same, axis=-1)
    opponent_control = (count == 1) & ~own_control
    loose = count == 0
    context_valid = (context[:, 12] > 0.5) & (context[:, 13] < 0.5)
    consistent = (
        ((context[:, 0] > 0.5) == own_control)
        & ((context[:, 1] > 0.5) == opponent_control)
        & ((context[:, 2] > 0.5) == loose)
    )
    context_valid &= consistent & finite
    recent = (
        context_valid
        & (context[:, 8] > 0.5)
        & (context[:, 5] > 0.5)
        & (context[:, 0] < 0.5)
        & (context[:, 3] < 0.5)
        & (context[:, 9] >= 0)
        & (context[:, 9] <= RECENT_LOSS_SECONDS / CONTEXT_HORIZON_SECONDS)
    )
    opponent_number = jnp.maximum(jnp.sum(opposition, axis=-1), 1)
    own_number = jnp.maximum(jnp.sum(own_field, axis=-1), 1)
    deepest = jnp.max(
        jnp.where(opposition, -absolute[..., 0] / half_length, -2.0), axis=-1
    )
    deepest = jnp.where(jnp.any(opposition, axis=-1), deepest, 0.0)
    extra = jnp.stack(
        (
            -(safe_ball[:, 3] + jnp.nan_to_num(velocity)[:, 0]) / 30.0,
            -absolute_ball[:, 0] / half_length,
            jnp.clip(1.0 - jnp.abs(absolute_ball[:, 1]) / half_width, 0, 1),
            deepest,
            jnp.sum(opposition & (absolute[..., 0] < pos[:, None, 0]), axis=-1)
            / opponent_number,
            jnp.sum(own_field & (absolute[..., 0] < absolute_ball[:, None, 0]), axis=-1)
            / own_number,
            (absolute_ball[:, 0] - pos[:, 0]) / half_length,
            jnp.where(
                recent,
                jnp.clip(
                    1.0 - context[:, 9] * CONTEXT_HORIZON_SECONDS / RECENT_LOSS_SECONDS,
                    0,
                    1,
                ),
                0,
            ),
        ),
        axis=-1,
    )
    valid = observations.valid & (raw_index >= 0) & (raw_index < n) & finite
    extra = jnp.where(valid[:, None], jnp.clip(jnp.nan_to_num(extra), -2, 2), 0).astype(
        jnp.float32
    )
    ready = jnp.ones(n, jnp.bool_)
    for name in (
        "challenge_recovery_substeps",
        "contact_lock_substeps",
        "aerial_recovery_substeps",
        "possession_loss_lock_substeps",
    ):
        ready &= getattr(players, name)[rows, index] == 0
    return PublicDefenseGeometry(
        extra, valid, context_valid, opponent_control, loose, recent, nearest, ready
    )


def transition_eligibility(
    observations, roster, after, action, geometry, *, controlled_team
):
    """Conservative commitments/pressure protection with transition coverage.

    Authored risk-cover targets stay intact; only their bounded final movement
    correction is newly eligible. An own pass in flight never creates a loss.
    """
    import jax.numpy as jnp

    from footballworld.core.constants import RK_NONE
    from footballworld.core.contact import INTENT_MOVE

    n = observations.valid.shape[0]
    rows = jnp.arange(n)
    index = jnp.clip(observations.self_state.player_index, 0, n - 1)
    native = after.base_state
    committed = (native.planned_receiver == index) | (native.loose_chaser == index)
    native_protected = getattr(after, "risk_native_protected", jnp.zeros(n, jnp.bool_))
    attack_owned = getattr(after, "risk_attack_owned", jnp.zeros(n, jnp.bool_))
    risk_cover = getattr(after, "risk_defense_owned", jnp.zeros(n, jnp.bool_))
    keeper = roster.is_goalkeeper[index]
    protected = (
        committed
        | native_protected
        | attack_owned
        | keeper
        | geometry.nearest_pressure
        | ~geometry.ready
    )
    active = (
        observations.players.on_pitch[rows, index]
        & ~observations.players.sent_off[rows, index]
    )
    common = (
        geometry.valid
        & geometry.context_valid
        & active
        & (roster.team_id[index] == controlled_team)
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & (action.intent == INTENT_MOVE)
        & jnp.all(jnp.isfinite(action.move), axis=-1)
        & (jnp.max(jnp.abs(action.move), axis=-1) <= 1)
        & (jnp.linalg.norm(observations.ball.relative_state[:, :2], axis=-1) > 3.5)
        & ~protected
    )
    loose_cover = geometry.loose_ball & geometry.recent_loss
    eligible = common & (geometry.opponent_control | loose_cover)
    phase = jnp.where(
        eligible, jnp.where(loose_cover, 3, jnp.where(geometry.recent_loss, 2, 1)), 0
    ).astype(jnp.int32)
    return eligible, phase, protected, risk_cover


def validate_residual_settings(
    max_velocity_delta=MAX_VELOCITY_DELTA, latent_sigma=LATENT_SIGMA
):
    for value in (max_velocity_delta, latent_sigma):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError("residual settings must be finite experimental scalars")
    if (
        float(max_velocity_delta) != MAX_VELOCITY_DELTA
        or float(latent_sigma) != LATENT_SIGMA
    ):
        raise ValueError(
            "only the prespecified residual cap and latent scale are supported"
        )
    return float(max_velocity_delta), float(latent_sigma)


def base_parameters(params):
    from tools.messi_transition_policy import TransitionParameters

    if getattr(params, "_fields", ()) not in (BASE_ARRAY_NAMES, ARRAY_NAMES):
        raise TypeError("expected the original24 or residual28 parameter contract")
    return TransitionParameters(*params[:24])


def initialize_transition_defense_parameters(params):
    import jax.numpy as jnp

    base = base_parameters(params)
    if getattr(params, "_fields", ()) == ARRAY_NAMES:
        raise TypeError("residual migration requires an original24 checkpoint")
    return TransitionDefenseParameters(
        *base,
        jnp.zeros((FEATURE_COUNT, 2), jnp.float32),
        jnp.zeros(2, jnp.float32),
        jnp.concatenate(
            (
                base.defense_critic_w,
                base.defense_context_critic_w,
                jnp.zeros(10, jnp.float32),
            )
        ),
        base.defense_critic_b,
    )


def residual_features(motion, context, base_move, extra, *, critic=False):
    import jax.numpy as jnp

    if (
        motion.shape[-1] != 51
        or context.shape[-1] != 14
        or base_move.shape[-1] != 2
        or extra.shape[-1] != 8
    ):
        raise ValueError("transition defense requires51+14+2+8features")
    result = jnp.concatenate((motion, context, base_move, extra), axis=-1)
    if critic:
        result = result.at[..., jnp.asarray((11, 12, 65, 66))].set(0.0)
    return result


def latent_log_probability(latent, mean, sigma=LATENT_SIGMA):
    import jax.numpy as jnp

    return -0.5 * jnp.sum(
        ((latent - mean) / sigma) ** 2 + math.log(2 * math.pi * sigma**2), axis=-1
    )


normal_log_probability = latent_log_probability


def residual_actor_mean(params, features):
    return features @ params.residual_actor_w + params.residual_actor_b


def corrected_move(move, latent, cap=MAX_VELOCITY_DELTA):
    """Return encoded command and actual decoded velocity delta, both fixed-shape."""
    import jax.numpy as jnp

    from footballworld.core.action_mapping import linf_radial_decode, linf_radial_encode

    control = linf_radial_decode(move)
    velocity = control.direction * control.power[..., None]
    delta = cap * jnp.tanh(latent)
    delta /= jnp.maximum(1.0, jnp.linalg.norm(delta, axis=-1, keepdims=True) / cap)
    proposed = velocity + delta
    proposed /= jnp.maximum(1.0, jnp.linalg.norm(proposed, axis=-1, keepdims=True))
    encoded = linf_radial_encode(proposed, jnp.linalg.norm(proposed, axis=-1))
    zero = jnp.all(latent == 0, axis=-1)
    encoded = jnp.where(zero[..., None], move, encoded)
    applied = linf_radial_decode(encoded)
    actual_delta = applied.direction * applied.power[..., None] - velocity
    actual_delta = jnp.where(
        zero[..., None], jnp.zeros_like(actual_delta), actual_delta
    )
    return encoded, actual_delta


@lru_cache(maxsize=1)
def _policy_type():
    import jax
    import jax.numpy as jnp

    from footballworld.core.contact import INTENT_MOVE
    from footballworld.policies.player import PlayerPolicyStep
    from tools.messi_exploration_policy import ExplorationTransitionPolicy
    from tools.messi_transition_policy import (
        RiskTransitionState,
        RiskTransitionTrace,
        TransitionLeverkusenPolicy,
        TransitionState,
        TransitionTrace,
    )

    annotation = [(name, jax.Array) for name in AUDIT_FIELDS]
    states = {
        TransitionState: NamedTuple(
            "ResidualTransitionState",
            list(TransitionState.__annotations__.items()) + annotation,
        ),
        RiskTransitionState: NamedTuple(
            "ResidualRiskTransitionState",
            list(RiskTransitionState.__annotations__.items()) + annotation,
        ),
    }
    traces = {
        TransitionTrace: NamedTuple(
            "ResidualTransitionTrace",
            list(TransitionTrace.__annotations__.items()) + annotation,
        ),
        RiskTransitionTrace: NamedTuple(
            "ResidualRiskTransitionTrace",
            list(RiskTransitionTrace.__annotations__.items()) + annotation,
        ),
    }

    def equal_rows(a, b):
        value = jnp.asarray(a) == jnp.asarray(b)
        return (
            value
            if value.ndim == 1
            else jnp.all(value, axis=tuple(range(1, value.ndim)))
        )

    @dataclass(frozen=True, slots=True)
    class TransitionDefensePolicy(ExplorationTransitionPolicy):
        max_velocity_delta: float = MAX_VELOCITY_DELTA
        latent_sigma: float = LATENT_SIGMA

        def __post_init__(self):
            ExplorationTransitionPolicy.__post_init__(self)
            validate_residual_settings(self.max_velocity_delta, self.latent_sigma)

        def _wrap(self, state, memory, context):
            original = TransitionLeverkusenPolicy._wrap(self, state, memory, context)
            params = original.params
            if getattr(params, "_fields", ()) == BASE_ARRAY_NAMES:
                params = initialize_transition_defense_parameters(params)
            if type(params) is not TransitionDefenseParameters:
                raise TypeError(
                    "residual policy requires original24 migration or residual28"
                )
            original = original._replace(params=params)
            return states[type(original)](
                *original, *audit_defaults(original.features.shape[0])
            )

        def step(self, observations, roster, state, match_key):
            if type(state.params) is not TransitionDefenseParameters:
                raise TypeError("residual policy step requires residual28 parameters")
            original = ExplorationTransitionPolicy.step(
                self, observations, roster, state, match_key
            )
            after, params = original.state, state.params
            geometry = public_defense_geometry(
                observations,
                roster,
                after.transition_features,
                controlled_team=self.base.controlled_team,
                half_length=self.base.half_length,
                half_width=self.base.half_width,
            )
            features = residual_features(
                after.motion_features,
                after.transition_features,
                original.action.move,
                geometry.extra,
            )
            critic = residual_features(
                after.motion_features,
                after.transition_features,
                original.action.move,
                geometry.extra,
                critic=True,
            )
            mean = features @ params.residual_actor_w + params.residual_actor_b
            value = critic @ params.residual_critic_w + params.residual_critic_b
            key = jax.random.fold_in(match_key, jnp.uint32(0xC0DEF026))
            keys = jax.vmap(lambda tick: jax.random.fold_in(key, tick))(
                observations.match.control_tick
            )
            keys = jax.vmap(jax.random.fold_in)(
                keys, roster.player_id[observations.self_state.player_index]
            )
            noise = jax.vmap(lambda k: jax.random.normal(k, (2,), dtype=jnp.float32))(
                keys
            )
            latent = jnp.where(state.training, mean + self.latent_sigma * noise, mean)
            log_prob = latent_log_probability(latent, mean, self.latent_sigma)
            selected, velocity_delta = corrected_move(
                original.action.move, latent, self.max_velocity_delta
            )
            eligible, phase, protected, risk_cover = transition_eligibility(
                observations,
                roster,
                after,
                original.action,
                geometry,
                controlled_team=self.base.controlled_team,
            )
            finite = (
                jnp.all(jnp.isfinite(features), axis=-1)
                & jnp.all(jnp.isfinite(latent), axis=-1)
                & jnp.isfinite(value)
                & jnp.isfinite(log_prob)
                & jnp.all(jnp.isfinite(selected), axis=-1)
                & jnp.all(jnp.isfinite(velocity_delta), axis=-1)
                & (original.action.intent == INTENT_MOVE)
                & jnp.all(jnp.abs(original.action.move) <= 1, axis=-1)
            )
            bounded = (
                jnp.linalg.norm(velocity_delta, axis=-1)
                <= self.max_velocity_delta + 2e-6
            )
            safe = eligible & finite & bounded
            action = original.action._replace(
                move=jnp.where(safe[:, None], selected, original.action.move)
            )
            all_equal = jnp.ones(eligible.shape, jnp.bool_)
            other_equal = jnp.ones(eligible.shape, jnp.bool_)
            for name in action._fields:
                equal = equal_rows(
                    getattr(original.action, name), getattr(action, name)
                )
                all_equal &= equal
                if name != "move":
                    other_equal &= equal
            audit = (
                features,
                latent,
                mean,
                value,
                log_prob,
                eligible,
                original.action.move,
                action.move,
                jnp.where(
                    safe[:, None], velocity_delta, jnp.zeros_like(velocity_delta)
                ),
                ~eligible | finite,
                other_equal,
                eligible | all_equal,
                ~eligible | bounded,
                jnp.broadcast_to(state.training, eligible.shape),
                ~jnp.all(latent == 0, axis=-1) | all_equal,
                phase,
                after.defense_eligible,
                risk_cover & eligible,
                protected,
                geometry.context_valid,
                geometry.nearest_pressure,
                ~eligible | (~protected & geometry.valid & (phase > 0)),
                ~eligible | jnp.all(jnp.isfinite(features), axis=-1),
            )
            after = after._replace(**dict(zip(AUDIT_FIELDS, audit, strict=True)))
            return PlayerPolicyStep(action, after)

        def extend_trace(self, trace, state, *, padding=False):
            original = TransitionLeverkusenPolicy.extend_trace(
                self, trace, state, padding=padding
            )
            audit = tuple(getattr(state, name) for name in AUDIT_FIELDS)
            if padding:
                audit = tuple(jnp.zeros_like(x) for x in audit)
            return traces[type(original)](*original, *audit)

        def bootstrap_value(self, observations, roster, state):
            # One current-context advancement and one native geometry bootstrap.
            # Additional public ball-relative protection/features are shared in
            # one small fixed-shape builder, not another native policy decision.
            from tools.messi_transition_policy import effective_parameters

            _, context = self._context(observations, roster, state.transition_memory)
            ephemeral = state.params._replace(
                defense_critic_w=state.params.residual_critic_w[:51],
                defense_context_critic_w=state.params.residual_critic_w[51:65],
                defense_critic_b=state.params.residual_critic_b,
            )
            inner = self._inner(state)._replace(
                params=effective_parameters(ephemeral, context)
            )
            original = self.delegate.bootstrap_value(observations, roster, inner)
            geometry = public_defense_geometry(
                observations,
                roster,
                context,
                controlled_team=self.base.controlled_team,
                half_length=self.base.half_length,
                half_width=self.base.half_width,
            )
            value = geometry.extra @ state.params.residual_critic_w[67:]
            n = observations.valid.shape[0]
            return original.at[n + 1 : 2 * n + 1].add(value)

    return TransitionDefensePolicy


def adapt_policy(
    original, *, max_velocity_delta=MAX_VELOCITY_DELTA, latent_sigma=LATENT_SIGMA
):
    from tools.messi_exploration_policy import ExplorationTransitionPolicy

    if type(original) is not ExplorationTransitionPolicy:
        raise TypeError("expected one unwrapped original exploration policy")
    validate_residual_settings(max_velocity_delta, latent_sigma)
    if original.context_enabled is not True or original.horizon_seconds != 10.0:
        raise ValueError(
            "transition defense requires original causal ten-second context"
        )
    return _policy_type()(
        **{field.name: getattr(original, field.name) for field in fields(original)},
        max_velocity_delta=max_velocity_delta,
        latent_sigma=latent_sigma,
    )
