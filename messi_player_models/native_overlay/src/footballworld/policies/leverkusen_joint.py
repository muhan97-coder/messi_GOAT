"""Versioned joint support-movement and on-ball candidate actor-critic.

Only candidate choice is learned; native kick execution, receiver receipts,
physical rules, goalkeeper and restart handling remain authoritative. All
learning constants are design priors, not calibrated football measurements.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.policies.leverkusen_coach import (
    CoachedLeverkusenRLPolicy,
    make_coached_leverkusen_rl_policy,
)
from footballworld.policies.leverkusen_rl import (
    ACTION_NAMES,
    FEATURE_COUNT,
    A2CParameters,
    A2CTrace,
    LeverkusenRLState,
    ResidualA2CConfig,
    a2c_update,
    actor_critic,
    discounted_returns,
    initialize_a2c_parameters,
)
from footballworld.policies.leverkusen_tactics import (
    tactic_checkpoint_metadata,
    validate_tactic_checkpoint_metadata,
)
from footballworld.policies.player import PlayerPolicyStep
from footballworld.policies.rule_based.possession_selector import (
    MACRO_FEATURE_NAMES,
    SELECTOR_FEATURE_COUNT,
    SERVICE_FEATURE_NAMES,
    PossessionSelectorTrace,
    empty_selector_trace,
)

CHECKPOINT_SCHEMA = "footballworld.leverkusen-joint-a2c/2"


@dataclass(frozen=True, slots=True)
class JointA2CConfig(ResidualA2CConfig):
    onball_learning_rate: float = 0.003
    onball_entropy_weight: float = 0.005
    onball_value_weight: float = 0.5

    def __post_init__(self):
        ResidualA2CConfig.__post_init__(self)
        if not 0 < self.onball_learning_rate <= 1:
            raise ValueError("onball learning rate must be in (0, 1]")


class JointParameters(NamedTuple):
    actor_w: jax.Array
    actor_b: jax.Array
    critic_w: jax.Array
    critic_b: jax.Array
    service_w: jax.Array
    macro_w: jax.Array
    onball_critic_w: jax.Array
    onball_critic_b: jax.Array


class JointState(NamedTuple):
    base_state: object
    params: JointParameters
    training: jax.Array
    features: jax.Array
    sampled_action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    eligible: jax.Array
    onball: PossessionSelectorTrace
    onball_features: jax.Array
    onball_value: jax.Array


# Flat time-major leaves retain bounded host-side boundary joining. In
# particular the candidate trace is not stored as a heterogeneous ndarray.
JointTrace = NamedTuple(
    "JointTrace",
    list(A2CTrace.__annotations__.items())
    + [("onball_" + name, jax.Array) for name in PossessionSelectorTrace._fields]
    + [("onball_features", jax.Array), ("onball_value", jax.Array)],
)


def offball_parameters(params):
    return A2CParameters(
        params.actor_w, params.actor_b, params.critic_w, params.critic_b
    )


def initialize_joint_parameters(key, offball=None):
    old = initialize_a2c_parameters(key) if offball is None else offball
    # A zero residual starts from the native receiver/macro categorical prior.
    return JointParameters(
        *old,
        jnp.zeros(SELECTOR_FEATURE_COUNT, jnp.float32),
        jnp.zeros(SELECTOR_FEATURE_COUNT, jnp.float32),
        jnp.zeros(FEATURE_COUNT, jnp.float32),
        jnp.float32(0),
    )


def masked_selector_logits(features, mask, prior_logits, weights):
    """Finite normalized categorical distribution, including inert all-masked rows."""
    mask = jnp.asarray(mask, jnp.bool_)
    # The all-masked distribution is inert, not an invented legal candidate.
    fallback = jnp.arange(mask.shape[-1]) == 0
    safe_mask = jnp.where(jnp.any(mask, axis=-1, keepdims=True), mask, fallback)
    residual = 2.0 * jnp.tanh((features @ weights) / 2.0)
    prior = jnp.where(jnp.isfinite(prior_logits), prior_logits, -1e9)
    return jnp.where(safe_mask, prior + residual, -1e9)


def joint_selector(stage, features, mask, prior_logits, parameters, key, training):
    if stage not in ("service", "macro"):
        raise ValueError("unknown on-ball decision stage")
    weights = parameters.service_w if stage == "service" else parameters.macro_w
    logits = masked_selector_logits(features, mask, prior_logits, weights)
    if key is None:
        key = jax.random.PRNGKey(0)
    sampled = jax.random.categorical(key, logits).astype(jnp.int32)
    return jnp.where(training, sampled, jnp.argmax(logits)).astype(jnp.int32)


@dataclass(frozen=True)
class _PrecomputedBaseline:
    result: PlayerPolicyStep

    def step(self, *_):
        return self.result


@dataclass(frozen=True, slots=True)
class JointLeverkusenPolicy(CoachedLeverkusenRLPolicy):
    def initialize(self, observations, roster):
        state = CoachedLeverkusenRLPolicy.initialize(self, observations, roster)
        return JointState(
            *state._replace(params=initialize_joint_parameters(jax.random.PRNGKey(0))),
            empty_selector_trace(roster.team_id.shape[0]),
            jnp.zeros(FEATURE_COUNT, jnp.float32),
            jnp.float32(0),
        )

    def _critic_features(self, observations, roster, features):
        own = (
            roster.team_id[observations.self_state.player_index]
            == self.base.controlled_team
        ) & observations.valid
        return jnp.sum(jnp.where(own[:, None], features, 0.0), axis=0) / jnp.maximum(
            jnp.sum(own), 1
        )

    def step(self, observations, roster, state, match_key):
        selected = self.base.baseline.step_with_possession_selector(
            observations,
            roster,
            state.base_state,
            match_key,
            selector=joint_selector,
            parameters=state.params,
            training=state.training,
            controlled_team=self.base.controlled_team,
        )
        # Reuse the exact old tactical/support overlays without executing the
        # expensive native rule policy twice or overwriting its receiver state.
        cached = _PrecomputedBaseline(PlayerPolicyStep(selected.action, selected.state))
        support_policy = CoachedLeverkusenRLPolicy(
            replace(self.base, baseline=cached), self.config
        )
        old_state = LeverkusenRLState(*state[:8])
        support = support_policy.step(observations, roster, old_state, match_key)
        context = self._critic_features(observations, roster, support.state.features)
        value = context @ state.params.onball_critic_w + state.params.onball_critic_b
        return PlayerPolicyStep(
            support.action,
            JointState(*support.state, selected.possession_trace, context, value),
        )

    def extend_trace(self, trace, state, *, padding=False):
        extra = (*state.onball, state.onball_features, state.onball_value)
        if padding:
            extra = tuple(jnp.zeros_like(x) for x in extra)
        return JointTrace(*trace, *extra)

    def bootstrap_value(self, observations, roster, state):
        features = self.features(observations, roster, state.base_state)
        _, offball = actor_critic(state.params, features)
        context = self._critic_features(observations, roster, features)
        onball = context @ state.params.onball_critic_w + state.params.onball_critic_b
        return jnp.concatenate((offball, onball[None]))


def make_joint_policy(env, *, config=JointA2CConfig(), **kwargs):
    if not isinstance(config, JointA2CConfig):
        raise TypeError("joint policy requires JointA2CConfig")
    old = make_coached_leverkusen_rl_policy(env, config=config, **kwargs)
    return JointLeverkusenPolicy(old.base, config)


def _categorical_loss(features, mask, prior, chosen, weights, eligible, advantage):
    logits = masked_selector_logits(features, mask, prior, weights)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    selected = jnp.take_along_axis(log_probs, chosen[..., None], axis=-1)[..., 0]
    entropy = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)
    divisor = jnp.maximum(jnp.sum(eligible), 1.0)
    return (
        -jnp.sum(eligible * selected * advantage) / divisor,
        jnp.sum(eligible * entropy) / divisor,
    )


def update_joint_a2c(params, trace, bootstrap, config=JointA2CConfig()):
    """Separate per-head normalizers prevent support samples drowning out passes."""
    base_trace = A2CTrace(*(getattr(trace, name) for name in A2CTrace._fields))
    old, metrics = a2c_update(
        offball_parameters(params), base_trace, bootstrap[:-1], config
    )
    returns = discounted_returns(base_trace, bootstrap[-1], config.gamma)
    advantage = jax.lax.stop_gradient(returns - trace.onball_value)
    macro_mask = (trace.onball_macro_eligible & trace.live_step).astype(jnp.float32)
    service_mask = (trace.onball_service_eligible & trace.live_step).astype(jnp.float32)
    # A service draw changes the later macro prior even when no pass is emitted.
    # Train accepted pre-override draws, not a success-conditioned subset.
    credit_mask = jnp.maximum(macro_mask, service_mask)
    onball = (
        params.service_w,
        params.macro_w,
        params.onball_critic_w,
        params.onball_critic_b,
    )

    def loss(weights):
        service_loss, service_entropy = _categorical_loss(
            trace.onball_service_features,
            trace.onball_service_mask,
            trace.onball_service_prior_logits,
            trace.onball_service_action,
            weights[0],
            service_mask,
            advantage,
        )
        macro_loss, macro_entropy = _categorical_loss(
            trace.onball_macro_features,
            trace.onball_macro_mask,
            trace.onball_macro_prior_logits,
            trace.onball_macro_action,
            weights[1],
            macro_mask,
            advantage,
        )
        values = trace.onball_features @ weights[2] + weights[3]
        critic_loss = (
            0.5
            * jnp.sum(credit_mask * (values - returns) ** 2)
            / jnp.maximum(jnp.sum(credit_mask), 1.0)
        )
        total = (
            service_loss
            + macro_loss
            + config.onball_value_weight * critic_loss
            - config.onball_entropy_weight * (service_entropy + macro_entropy)
        )
        return total, (service_loss, macro_loss, critic_loss)

    (total, details), gradients = jax.value_and_grad(loss, has_aux=True)(onball)
    norm = jnp.sqrt(sum(jnp.sum(x * x) for x in gradients))
    factor = jnp.minimum(1.0, config.max_grad_norm / jnp.maximum(norm, 1e-12))
    new_onball = tuple(
        x - config.onball_learning_rate * factor * g
        for x, g in zip(onball, gradients, strict=True)
    )
    updated = JointParameters(*old, *new_onball)
    actor_delta = jnp.sqrt(
        sum(jnp.sum((a - b) ** 2) for a, b in zip(new_onball[:2], onball[:2]))
    )
    critic_delta = jnp.sqrt(
        sum(jnp.sum((a - b) ** 2) for a, b in zip(new_onball[2:], onball[2:]))
    )
    metrics = dict(metrics)
    metrics.update(
        offball_actor_delta_l2=metrics["actor_delta_l2"],
        offball_critic_delta_l2=metrics["critic_delta_l2"],
        onball_eligible_samples=jnp.sum(credit_mask),
        macro_eligible_samples=jnp.sum(macro_mask),
        service_eligible_samples=jnp.sum(service_mask),
        onball_loss=total,
        service_actor_loss=details[0],
        macro_actor_loss=details[1],
        onball_value_loss=details[2],
        onball_gradient_norm=norm,
        onball_actor_delta_l2=actor_delta,
        onball_critic_delta_l2=critic_delta,
        learned_pass_decisions=jnp.sum(
            trace.live_step
            & trace.onball_macro_executed
            & (trace.onball_macro_action == 1)
        ),
        learned_shot_decisions=jnp.sum(
            trace.live_step
            & trace.onball_macro_executed
            & (trace.onball_macro_action == 0)
        ),
        service_executed_samples=jnp.sum(
            trace.live_step & trace.onball_service_executed
        ),
        actor_delta_l2=jnp.sqrt(metrics["actor_delta_l2"] ** 2 + actor_delta**2),
        critic_delta_l2=jnp.sqrt(metrics["critic_delta_l2"] ** 2 + critic_delta**2),
        parameter_delta_l2=jnp.sqrt(
            sum(jnp.sum((a - b) ** 2) for a, b in zip(updated, params))
        ),
    )
    return updated, metrics


def _arrays(params):
    shapes = (
        (FEATURE_COUNT, 5),
        (5,),
        (FEATURE_COUNT,),
        (),
        (16,),
        (16,),
        (FEATURE_COUNT,),
        (),
    )
    if type(params) is not JointParameters:
        raise TypeError("joint checkpoint requires JointParameters")
    result = {}
    for name, x, shape in zip(JointParameters._fields, params, shapes, strict=True):
        x = np.asarray(x)
        if x.shape != shape or x.dtype != np.float32 or not np.all(np.isfinite(x)):
            raise ValueError(f"invalid joint parameter {name}")
        result[name] = x
    return result


def _schema_fields():
    return {
        "schema": CHECKPOINT_SCHEMA,
        "offball_feature_count": FEATURE_COUNT,
        "offball_action_names": list(ACTION_NAMES),
        "service_feature_names": list(SERVICE_FEATURE_NAMES),
        "macro_feature_names": list(MACRO_FEATURE_NAMES),
        "selector_schema": "masked-native-prior-residual-tanh2/1",
        "critic_schema": "controlled-team-observed-mean26/1",
    }


def save_joint_checkpoint(path, params, *, tactic, config, metadata=None):
    if not isinstance(config, JointA2CConfig):
        raise TypeError("joint checkpoint requires joint configuration")
    arrays = _arrays(params)
    receipt = dict(metadata or {})
    for key, value in {
        **_schema_fields(),
        **tactic_checkpoint_metadata(tactic),
    }.items():
        if key in receipt and receipt[key] != value:
            raise ValueError("conflicting joint checkpoint schema")
        receipt[key] = value
    receipt["hyperparameters"] = asdict(config)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            **arrays,
            metadata_json=np.asarray(
                json.dumps(receipt, sort_keys=True, allow_nan=False)
            ),
        )


def load_joint_checkpoint(path, *, tactic):
    with np.load(Path(path), allow_pickle=False) as archive:
        if set(archive.files) != {*JointParameters._fields, "metadata_json"}:
            raise ValueError("invalid joint checkpoint fields")
        encoded = archive["metadata_json"]
        if encoded.shape != () or encoded.dtype.kind != "U":
            raise ValueError("joint metadata must be scalar Unicode JSON")
        metadata = json.loads(str(encoded))
        if not isinstance(metadata, dict) or any(
            metadata.get(k) != v for k, v in _schema_fields().items()
        ):
            raise ValueError("joint checkpoint schema mismatch")
        validate_tactic_checkpoint_metadata(metadata, tactic)
        config = JointA2CConfig(**metadata["hyperparameters"])
        params = JointParameters(*(archive[n].copy() for n in JointParameters._fields))
        _arrays(params)
    return JointParameters(*(jnp.asarray(x) for x in params)), config, metadata
