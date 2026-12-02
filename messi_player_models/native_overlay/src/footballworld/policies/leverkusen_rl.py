"""Small shared actor-critic for bounded Leverkusen support-movement residuals.

This is genuine on-policy A2C, not a replacement football simulator. Existing
contact/GK/carrier/restart/receiver/loose-ball decisions remain authoritative.
Network inputs are player observations and public-roster role encodings;
privileged rollout state is used only for reward accounting and replay.
All numerical learning controls are explicit design priors, not football data.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from numbers import Real
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action_mapping import linf_radial_encode
from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_MOVE
from footballworld.core.numeric import require_float32_representable
from footballworld.policies.leverkusen import make_leverkusen_policy
from footballworld.policies.player import PlayerPolicyStep, validate_player_policy_step
from footballworld.rollout import (
    _step_assuming_live,
    _terminal_status,
    _transition_key,
    _validate_factory_inputs,
    _validate_scalar_inputs,
)

FEATURE_COUNT = 26
ACTION_NAMES = ("hold_role", "advance", "retreat", "inward", "outward")
ACTION_COUNT = len(ACTION_NAMES)
CHECKPOINT_SCHEMA = "footballworld.leverkusen-a2c/1"


@dataclass(frozen=True, slots=True)
class ResidualA2CConfig:
    """Tiny CPU experiment defaults, not calibrated performance settings."""

    residual_metres: float = 3.0
    gamma: float = 0.99
    learning_rate: float = 0.01
    value_weight: float = 0.5
    entropy_weight: float = 0.01
    max_grad_norm: float = 0.5
    progress_potential_weight: float = 0.10
    possession_potential_weight: float = 0.05

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field.name} must be a finite real number")
            if not math.isfinite(value) or value < 0 or value > 100:
                raise ValueError(f"{field.name} must be finite and in [0, 100]")
            require_float32_representable(field.name, value)
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        if not 0 < self.residual_metres <= 5:
            raise ValueError("residual_metres must be in (0, 5]")
        if not 0 < self.learning_rate <= 1 or self.max_grad_norm <= 0:
            raise ValueError("learning_rate and max_grad_norm must be positive")


class A2CParameters(NamedTuple):
    actor_w: jax.Array
    actor_b: jax.Array
    critic_w: jax.Array
    critic_b: jax.Array


class LeverkusenRLState(NamedTuple):
    base_state: object
    params: A2CParameters
    training: jax.Array
    features: jax.Array
    sampled_action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    eligible: jax.Array


class A2CTrace(NamedTuple):
    features: jax.Array
    sampled_action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    eligible: jax.Array
    reward: jax.Array
    goal_reward: jax.Array
    shaping_reward: jax.Array
    done: jax.Array
    live_step: jax.Array
    control_tick: jax.Array
    score: jax.Array
    ball_position: jax.Array
    player_position: jax.Array
    intent: jax.Array


class A2CChunk(NamedTuple):
    final_rollout: object
    final_policy_state: LeverkusenRLState
    trace: A2CTrace
    bootstrap: jax.Array


def initialize_a2c_parameters(key: jax.Array) -> A2CParameters:
    """Seeded small actor initialization and zero critic; all weights dynamic."""
    return A2CParameters(
        0.01 * jax.random.normal(key, (FEATURE_COUNT, ACTION_COUNT), jnp.float32),
        jnp.zeros((ACTION_COUNT,), jnp.float32),
        jnp.zeros((FEATURE_COUNT,), jnp.float32),
        jnp.float32(0),
    )


def actor_critic(params: A2CParameters, features: jax.Array):
    return (
        features @ params.actor_w + params.actor_b,
        features @ params.critic_w + params.critic_b,
    )


def _features(observations, roster, plan, half_length, half_width):
    n = observations.valid.shape[0]
    rows = jnp.arange(n, dtype=jnp.int32)
    indices = observations.self_state.player_index
    scale = jnp.asarray((half_length, half_width), jnp.float32)
    ball = observations.ball.relative_state
    possession = observations.players.possessor
    same_team = roster.team_id[None, :] == roster.team_id[indices, None]
    unique = jnp.sum(possession, axis=-1) == 1
    own = unique & jnp.any(possession & same_team, axis=-1)
    opponent = unique & ~own
    geometry = jnp.concatenate(
        (
            observations.self_state.position / scale,
            observations.self_state.velocity / 10.0,
            ball[:, :2] / (2.0 * scale),
            ball[:, 3:5] / 30.0,
            ball[:, 2:3] / 5.0,
            # Absolute observed ball position is independent of recurrent
            # baseline updates, so bootstrap features use exactly this schema.
            (ball[:, :2] + observations.self_state.position) / scale,
            own[:, None].astype(jnp.float32),
            opponent[:, None].astype(jnp.float32),
            observations.players.stamina_long[rows, indices, None],
            observations.players.stamina_short[rows, indices, None],
        ),
        axis=-1,
    )
    features = jnp.concatenate(
        (jnp.clip(geometry, -2.0, 2.0), jax.nn.one_hot(plan.role_index, 11)),
        axis=-1,
    ).astype(jnp.float32)
    return jnp.where(observations.valid[:, None], features, 0.0)


@dataclass(frozen=True)
class LeverkusenRLPolicy:
    """Parameter sharing across ten outfield roles, with explicit per-row state."""

    base: object
    config: ResidualA2CConfig

    def initialize(self, observations, roster):
        n = observations.valid.shape[0]
        return LeverkusenRLState(
            self.base.initialize(observations, roster),
            initialize_a2c_parameters(jax.random.PRNGKey(0)),
            jnp.bool_(False),
            jnp.zeros((n, FEATURE_COUNT), jnp.float32),
            jnp.zeros((n,), jnp.int32),
            jnp.zeros((n,), jnp.float32),
            jnp.zeros((n,), jnp.float32),
            jnp.zeros((n,), jnp.bool_),
        )

    def features(self, observations, roster, base_state):
        plan = self.base.targets(observations, roster, base_state)
        return _features(
            observations, roster, plan, self.base.half_length, self.base.half_width
        )

    def step(self, observations, roster, state, match_key):
        base = self.base.step(observations, roster, state.base_state, match_key)
        plan = self.base.targets(observations, roster, base.state)
        features = _features(
            observations, roster, plan, self.base.half_length, self.base.half_width
        )
        logits, value = actor_critic(state.params, features)
        # Separate stream from FootballWorld physics and the stock policy.
        key = jax.random.fold_in(match_key, jnp.uint32(0xA2C2026))
        row_keys = jax.vmap(lambda tick: jax.random.fold_in(key, tick))(
            observations.match.control_tick
        )
        row_keys = jax.vmap(jax.random.fold_in)(
            row_keys, roster.player_id[observations.self_state.player_index]
        )
        sampled = jax.vmap(jax.random.categorical)(row_keys, logits).astype(jnp.int32)
        chosen = jnp.where(state.training, sampled, jnp.argmax(logits, axis=-1))
        chosen = chosen.astype(jnp.int32)
        rows = jnp.arange(observations.valid.shape[0], dtype=jnp.int32)
        index = observations.self_state.player_index
        preserve_receiver = (base.state.planned_receiver == index) | (
            base.state.loose_chaser == index
        )
        eligible = (
            plan.enabled
            & ~plan.pressing
            & (base.action.intent == INTENT_MOVE)
            & ~observations.players.possessor[rows, index]
            & ~preserve_receiver
            & self.base.support_phase(observations, roster, base.state)
            & observations.ball.live
            & (observations.restart.kind == RK_NONE)
            & (
                jnp.linalg.norm(observations.ball.relative_state[:, :2], axis=-1)
                > self.base.config.contact_preserve_radius_m
            )
        )
        side = jnp.where(plan.target[:, 1] < 0.0, -1.0, 1.0)
        dx = jnp.where(chosen == 1, 1.0, jnp.where(chosen == 2, -1.0, 0.0))
        dy = side * jnp.where(chosen == 3, -1.0, jnp.where(chosen == 4, 1.0, 0.0))
        residual = jnp.stack((dx, dy), axis=-1) * self.config.residual_metres
        scale = jnp.asarray((self.base.half_length, self.base.half_width), jnp.float32)
        target = jnp.clip(plan.target + residual, -0.96 * scale, 0.96 * scale)
        # Residuals may not undo the authored rest-defence and offside bounds.
        absolute_ball = (
            observations.ball.relative_state[:, :2] + observations.self_state.position
        )
        player_x = (
            observations.players.relative_position[:, :, 0]
            + observations.self_state.position[:, 0, None]
        )
        participating = observations.players.on_pitch & ~observations.players.sent_off
        opposite = roster.team_id[None, :] != roster.team_id[index, None]
        opponent_x = jnp.where(
            opposite & participating, player_x, -self.base.half_length
        )
        second_last = jnp.sort(opponent_x, axis=-1)[:, -2]
        limit = jnp.maximum(0.0, jnp.maximum(absolute_ball[:, 0], second_last))
        limit = jnp.maximum(0.0, limit - self.base.config.offside_margin_m)
        if hasattr(self.base, "cover_constraints"):
            centre_back, pivot, cover_x = self.base.cover_constraints(
                observations, roster, base.state, plan.role_index
            )
        elif hasattr(self.base, "safety_masks"):
            centre_back, pivot = self.base.safety_masks(plan.role_index)
        else:
            centre_back = (plan.role_index >= 1) & (plan.role_index <= 3)
            pivot = (plan.role_index == 5) | (plan.role_index == 6)
        gap = jnp.where(
            centre_back,
            self.base.config.rest_defence_gap_m,
            self.base.config.pivot_safety_gap_m,
        )
        if not hasattr(self.base, "cover_constraints"):
            cover_x = absolute_ball[:, 0] - gap
        limit = jnp.where(centre_back | pivot, jnp.minimum(limit, cover_x), limit)
        target = target.at[:, 0].set(
            jnp.where(plan.attacking, jnp.minimum(target[:, 0], limit), target[:, 0])
        )
        target = jnp.clip(target, -0.96 * scale, 0.96 * scale)
        delta = target - observations.self_state.position
        power = self.base.config.support_power * jnp.minimum(
            jnp.linalg.norm(delta, axis=-1) / self.base.config.arrival_radius_m, 1.0
        )
        move = linf_radial_encode(delta, power)
        # Hold is byte-for-byte base movement, not a stop action. Facing/contact
        # fields are never modified by RL, even for selected support players.
        action = base.action._replace(
            move=jnp.where((eligible & (chosen != 0))[:, None], move, base.action.move)
        )
        log_prob = jax.nn.log_softmax(logits, axis=-1)[rows, chosen]
        next_state = LeverkusenRLState(
            base.state,
            state.params,
            state.training,
            features,
            chosen,
            log_prob,
            value,
            eligible,
        )
        return PlayerPolicyStep(action, next_state)


def make_leverkusen_rl_policy(env, *, config=ResidualA2CConfig(), **base_kwargs):
    if not isinstance(config, ResidualA2CConfig):
        raise TypeError("config must be ResidualA2CConfig")
    return LeverkusenRLPolicy(make_leverkusen_policy(env, **base_kwargs), config)


def _potential(rollout, controlled_team, half_length, config):
    state = rollout.state
    progress = jnp.clip(
        state.ball.position[0] * state.attack_direction[controlled_team] / half_length,
        -1.0,
        1.0,
    )
    # Only current, unambiguous control is rewarded; an unowned loose ball is 0.
    controlled = state.possession.player >= 0
    possession = jnp.where(
        controlled, jnp.where(state.possession.team == controlled_team, 1.0, -1.0), 0.0
    )
    return (
        config.progress_potential_weight * progress
        + config.possession_potential_weight * possession
    ).astype(jnp.float32)


def make_a2c_chunk(env, policy: LeverkusenRLPolicy, num_steps: int):
    """Fixed-shape real-environment scan; no gradients through football physics.

    Padded terminal rows have no learning credit; terminal potential and
    bootstrap are zero. A chunk boundary is NOT treated as a match terminal.
    """
    _validate_factory_inputs(env, policy, num_steps)
    if num_steps < 1:
        raise ValueError("A2C requires at least one transition")
    if not isinstance(policy, LeverkusenRLPolicy):
        raise TypeError("policy must be LeverkusenRLPolicy")
    team = policy.base.controlled_team
    config = policy.config

    def chunk(rollout, setup, roster, policy_state, match_key):
        _validate_scalar_inputs(rollout, setup, roster, policy_state, match_key)
        terminated, truncated = _terminal_status(env, rollout)

        def scan_step(carry, _):
            current, recurrent, done = carry

            def pause(_):
                n = roster.team_id.shape[0]
                trace = A2CTrace(
                    jnp.zeros_like(recurrent.features),
                    jnp.zeros_like(recurrent.sampled_action),
                    jnp.zeros_like(recurrent.log_prob),
                    jnp.zeros_like(recurrent.value),
                    jnp.zeros_like(recurrent.eligible),
                    jnp.float32(0),
                    jnp.float32(0),
                    jnp.float32(0),
                    jnp.bool_(True),
                    jnp.bool_(False),
                    current.state.control_tick,
                    current.state.score,
                    current.state.ball.position,
                    current.state.players.position,
                    jnp.full((n,), INTENT_MOVE, jnp.int32),
                )
                return carry, trace

            def advance(_):
                observations = env.observe_all_si(current)
                result = policy.step(observations, roster, recurrent, match_key)
                validate_player_policy_step(result, recurrent)
                step = _step_assuming_live(
                    env,
                    current,
                    setup,
                    result.action,
                    _transition_key(match_key, current),
                )
                before = _potential(current, team, policy.base.half_length, config)
                after = _potential(step.rollout, team, policy.base.half_length, config)
                shaping = config.gamma * jnp.where(step.done, 0.0, after) - before
                goal = step.reward[team]
                state = result.state
                trace = A2CTrace(
                    state.features,
                    state.sampled_action,
                    state.log_prob,
                    state.value,
                    state.eligible,
                    goal + shaping,
                    goal,
                    shaping,
                    step.done,
                    jnp.bool_(True),
                    step.rollout.state.control_tick,
                    step.rollout.state.score,
                    step.rollout.state.ball.position,
                    step.rollout.state.players.position,
                    result.action.intent,
                )
                return (step.rollout, state, step.done), trace

            return jax.lax.cond(done, pause, advance, None)

        (final, final_state, done), trace = jax.lax.scan(
            scan_step,
            (rollout, policy_state, terminated | truncated),
            None,
            length=num_steps,
        )
        next_obs = env.observe_all_si(final)
        features = policy.features(next_obs, roster, final_state.base_state)
        _, bootstrap = actor_critic(final_state.params, features)
        bootstrap = jnp.where(done, jnp.zeros_like(bootstrap), bootstrap)
        return A2CChunk(final, final_state, trace, bootstrap)

    return chunk


def discounted_returns(trace: A2CTrace, bootstrap, gamma):
    def backward(carry, row):
        reward, done = row
        result = reward + gamma * jnp.where(done, 0.0, carry)
        return result, result

    _, returns = jax.lax.scan(
        backward, bootstrap, (trace.reward, trace.done), reverse=True
    )
    return jax.lax.stop_gradient(returns)


def a2c_update(params, trace: A2CTrace, bootstrap, config=ResidualA2CConfig()):
    """One fresh on-policy SGD update with full-tree global-norm clipping."""
    returns = discounted_returns(trace, bootstrap, config.gamma)
    advantages = jax.lax.stop_gradient(returns - trace.value)
    mask = (trace.eligible & trace.live_step[:, None]).astype(jnp.float32)
    count = jnp.sum(mask)
    denominator = jnp.maximum(count, 1.0)

    def loss(parameters):
        logits, values = actor_critic(parameters, trace.features)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        chosen = jnp.take_along_axis(
            log_probs, trace.sampled_action[..., None], axis=-1
        )[..., 0]
        entropy = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)
        actor_loss = -jnp.sum(mask * chosen * advantages) / denominator
        value_loss = 0.5 * jnp.sum(mask * (values - returns) ** 2) / denominator
        mean_entropy = jnp.sum(mask * entropy) / denominator
        total = (
            actor_loss
            + config.value_weight * value_loss
            - config.entropy_weight * mean_entropy
        )
        return total, (actor_loss, value_loss, mean_entropy)

    (total, auxiliary), gradients = jax.value_and_grad(loss, has_aux=True)(params)
    norm = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(gradients)))
    factor = jnp.minimum(1.0, config.max_grad_norm / jnp.maximum(norm, 1e-12))
    updated = jax.tree_util.tree_map(
        lambda value, gradient: value - config.learning_rate * factor * gradient,
        params,
        gradients,
    )
    delta = jnp.sqrt(sum(jnp.sum((a - b) ** 2) for a, b in zip(updated, params)))
    actor_delta = jnp.sqrt(sum(jnp.sum((updated[i] - params[i]) ** 2) for i in (0, 1)))
    critic_delta = jnp.sqrt(sum(jnp.sum((updated[i] - params[i]) ** 2) for i in (2, 3)))
    metrics = {
        "loss": total,
        "actor_loss": auxiliary[0],
        "value_loss": auxiliary[1],
        "entropy": auxiliary[2],
        "gradient_norm": norm,
        "clipped_gradient_norm": norm * factor,
        "eligible_samples": count,
        "parameter_delta_l2": delta,
        "actor_delta_l2": actor_delta,
        "critic_delta_l2": critic_delta,
        "goal_reward": jnp.sum(trace.goal_reward),
        "shaping_reward": jnp.sum(trace.shaping_reward),
    }
    return updated, metrics


def _validated_arrays(params):
    shapes = ((FEATURE_COUNT, ACTION_COUNT), (ACTION_COUNT,), (FEATURE_COUNT,), ())
    arrays = {}
    for name, value, shape in zip(A2CParameters._fields, params, shapes, strict=True):
        array = np.asarray(value)
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError(f"{name} must be float32 with shape {shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains nonfinite parameters")
        arrays[name] = array
    return arrays


def save_a2c_checkpoint(path, params, *, config, metadata):
    """No pickle, executable payload, or object arrays; refuses overwrites."""
    arrays = _validated_arrays(params)
    receipt = dict(metadata)
    receipt.update(
        schema=CHECKPOINT_SCHEMA,
        feature_count=FEATURE_COUNT,
        action_names=list(ACTION_NAMES),
        hyperparameters=asdict(config),
    )
    encoded = json.dumps(receipt, sort_keys=True, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        np.savez_compressed(output, **arrays, metadata_json=np.asarray(encoded))


def load_a2c_checkpoint(path):
    """Validate dimensional schema, exact float32 leaves, finiteness and config."""
    with np.load(Path(path), allow_pickle=False) as archive:
        if set(archive.files) != {*A2CParameters._fields, "metadata_json"}:
            raise ValueError("unexpected checkpoint fields")
        encoded = archive["metadata_json"]
        if encoded.shape != () or encoded.dtype.kind != "U":
            raise ValueError("metadata_json must be a scalar Unicode JSON value")
        metadata = json.loads(
            str(encoded), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x))
        )
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema") != CHECKPOINT_SCHEMA
        ):
            raise ValueError("unsupported checkpoint schema")
        if metadata.get("feature_count") != FEATURE_COUNT or metadata.get(
            "action_names"
        ) != list(ACTION_NAMES):
            raise ValueError("checkpoint feature/action schema mismatch")
        try:
            config = ResidualA2CConfig(**metadata["hyperparameters"])
        except (KeyError, TypeError) as exc:
            raise ValueError("missing or invalid checkpoint hyperparameters") from exc
        params = A2CParameters(
            *(archive[name].copy() for name in A2CParameters._fields)
        )
        _validated_arrays(params)
    return A2CParameters(*(jnp.asarray(x) for x in params)), config, metadata
