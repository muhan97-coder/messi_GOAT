"""Isolated off-ball temperature experiment, not a production policy change.

Only TRAINING off-ball categorical logits are tempered. Frozen deployment,
the other four actor/critic heads, masks, context, and 24-array numeric contract
retain transition-v9 behavior. Experiment checkpoints use a distinct schema.
Temperature is an unvalidated design
choice, not a measured football coefficient or evidence of improvement.

The caller must bind the SAME static temperature to collection and updating,
and record it separately from the unchanged native checkpoint configuration.
Learning-rate/entropy overrides belong in the supplied SetPieceA2CConfig.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import jax
import jax.numpy as jnp

from footballworld.policies.leverkusen_rl import discounted_returns
from footballworld.policies.leverkusen_setpiece import SetPieceA2CConfig
from footballworld.policies.player import PlayerPolicyStep
from tools.messi_transition_policy import (
    TransitionLeverkusenPolicy,
    effective_parameters,
    make_transition_policy,
    update_transition_a2c,
)

OFFBALL_FIELDS = (
    "actor_w",
    "actor_b",
    "critic_w",
    "critic_b",
    "offball_context_actor_w",
    "offball_context_critic_w",
)
_ACTOR_INDICES = (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 22)


def validate_temperature(value):
    """Require a host-static, positive normal float32-representable scalar."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 2.0**-126 <= value <= (2 - 2.0**-23) * 2.0**127
    ):
        raise ValueError("offball_temperature must be a positive normal float32 scalar")
    return float(value)


def offball_logits(params, features, context, *, offball_temperature=1.0):
    """Reproduce collector algebra, including context before temperature.

    Scaling actor weights and the effective bias is mathematically logits/T.
    This order also matches the delegate's floating-point operations, rather
    than dividing a differently associated completed dot product in the loss.
    """
    temperature = validate_temperature(offball_temperature)
    bias = params.actor_b + context @ params.offball_context_actor_w
    if temperature == 1.0:
        return features @ params.actor_w + bias
    return features @ (params.actor_w / temperature) + bias / temperature


@dataclass(frozen=True, slots=True)
class ExplorationTransitionPolicy(TransitionLeverkusenPolicy):
    offball_temperature: float = 1.0

    def __post_init__(self):
        TransitionLeverkusenPolicy.__post_init__(self)
        validate_temperature(self.offball_temperature)

    def step(self, observations, roster, state, match_key):
        if self.offball_temperature == 1.0:
            return TransitionLeverkusenPolicy.step(
                self, observations, roster, state, match_key
            )
        memory, context = self._context(observations, roster, state.transition_memory)
        params = effective_parameters(state.params, context)
        # Only ephemeral off-ball actor leaves change. jnp.where retains the
        # exact original values for frozen mode even when training is traced.
        params = params._replace(
            actor_w=jnp.where(
                state.training,
                params.actor_w / self.offball_temperature,
                params.actor_w,
            ),
            actor_b=jnp.where(
                state.training,
                params.actor_b / self.offball_temperature,
                params.actor_b,
            ),
        )
        inner = self._inner(state)._replace(params=params)
        result = self.delegate.step(observations, roster, inner, match_key)
        # Never persist scaled weights or a per-observer effective bias.
        inner = result.state._replace(params=state.params)
        return PlayerPolicyStep(result.action, self._wrap(inner, memory, context))


def make_exploration_policy(
    env,
    *,
    offball_temperature=1.0,
    config=SetPieceA2CConfig(),
    horizon_seconds=10.0,
    context_enabled=True,
    **kwargs,
):
    temperature = validate_temperature(offball_temperature)
    old = make_transition_policy(
        env,
        config=config,
        horizon_seconds=horizon_seconds,
        context_enabled=context_enabled,
        **kwargs,
    )
    return ExplorationTransitionPolicy(
        old.base,
        old.config,
        old.choice_builder,
        old.delegate,
        old.horizon_seconds,
        old.context_enabled,
        temperature,
    )


def _update_offball(params, trace, bootstrap, config, temperature):
    weights = tuple(getattr(params, name) for name in OFFBALL_FIELDS)
    mask = (trace.eligible & trace.live_step[:, None]).astype(jnp.float32)
    denominator = jnp.maximum(mask.sum(), 1)
    returns = discounted_returns(trace, bootstrap, config.gamma)
    advantages = jax.lax.stop_gradient(returns - trace.value)

    def loss(values):
        candidate = params._replace(**dict(zip(OFFBALL_FIELDS, values, strict=True)))
        logits = offball_logits(
            candidate,
            trace.features,
            trace.transition_features,
            offball_temperature=temperature,
        )
        logs = jax.nn.log_softmax(logits, axis=-1)
        chosen = jnp.take_along_axis(logs, trace.sampled_action[..., None], axis=-1)[
            ..., 0
        ]
        entropy = -jnp.sum(jnp.exp(logs) * logs, axis=-1)
        predicted = trace.features @ values[2] + (
            values[3] + trace.transition_features @ values[5]
        )
        actor_loss = -jnp.sum(mask * chosen * advantages) / denominator
        value_loss = 0.5 * jnp.sum(mask * (predicted - returns) ** 2) / denominator
        mean_entropy = jnp.sum(mask * entropy) / denominator
        total = (
            actor_loss
            + config.value_weight * value_loss
            - config.entropy_weight * mean_entropy
        )
        return total, (actor_loss, value_loss, mean_entropy)

    (total, auxiliary), gradients = jax.value_and_grad(loss, has_aux=True)(weights)
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in gradients))
    scale = jnp.minimum(1.0, config.max_grad_norm / jnp.maximum(norm, 1e-12))
    updated = tuple(
        value - config.learning_rate * scale * gradient
        for value, gradient in zip(weights, gradients, strict=True)
    )
    delta = [jnp.sum((a - b) ** 2) for a, b in zip(updated, weights, strict=True)]
    metrics = {
        "offball_eligible_samples": mask.sum(),
        "offball_loss": total,
        "offball_gradient_norm": norm,
        "offball_actor_delta_l2": jnp.sqrt(delta[0] + delta[1] + delta[4]),
        "offball_critic_delta_l2": jnp.sqrt(delta[2] + delta[3] + delta[5]),
        "offball_context_actor_delta_l2": jnp.sqrt(delta[4]),
        "offball_context_critic_delta_l2": jnp.sqrt(delta[5]),
        "loss": total,
        "actor_loss": auxiliary[0],
        "value_loss": auxiliary[1],
        "entropy": auxiliary[2],
        "gradient_norm": norm,
        "clipped_gradient_norm": norm * scale,
        "eligible_samples": mask.sum(),
    }
    return dict(zip(OFFBALL_FIELDS, updated, strict=True)), metrics


def update_exploration_a2c(
    params,
    trace,
    bootstrap,
    config=SetPieceA2CConfig(),
    *,
    offball_temperature=1.0,
):
    """Keep four heads exact; replace only the ORIGINAL-parameter off-ball update.

    Like the native updater this function expects a fresh on-policy training
    trace. A frozen runner must not call an optimizer. Temperature is static
    under JIT: bind it in a closure or use static_argnames.
    """
    temperature = validate_temperature(offball_temperature)
    retained, metrics = update_transition_a2c(params, trace, bootstrap, config)
    if temperature == 1.0:
        return retained, metrics
    support, overrides = _update_offball(
        params, trace, bootstrap[: trace.features.shape[1]], config, temperature
    )
    result = retained._replace(**support)
    metrics = {**metrics, **overrides}
    deltas = [jnp.sum((a - b) ** 2) for a, b in zip(result, params, strict=True)]
    metrics.update(
        actor_delta_l2=jnp.sqrt(sum(deltas[i] for i in _ACTOR_INDICES)),
        critic_delta_l2=jnp.sqrt(
            sum(value for i, value in enumerate(deltas) if i not in _ACTOR_INDICES)
        ),
        parameter_delta_l2=jnp.sqrt(sum(deltas)),
    )
    return result, metrics
