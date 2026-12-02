"""Opt-in transition-context experiment; the pinned risk-v8 source is untouched.

Retain the twenty native parameter arrays and all legal actions/ownership masks.
Four zero-initialized sidecar matrices add causal context to the *existing*
off-ball and field-defense actor/critic. This is not learned role assignment.
No coefficients below are measured football constants or strength claims.
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.policies.leverkusen_alonso_risk import (
    RiskSetPiecePolicy,
    RiskState,
    RiskTrace,
)
from footballworld.policies.leverkusen_defense import (
    DEFENSE_PRIOR,
    motion_critic_features,
    motion_logits,
)
from footballworld.policies.leverkusen_rl import discounted_returns
from footballworld.policies.leverkusen_setpiece import (
    SetPieceA2CConfig,
    SetPieceLeverkusenPolicy,
    SetPieceParameters,
    SetPieceState,
    SetPieceTrace,
    make_setpiece_policy,
    update_setpiece_a2c,
)
from footballworld.policies.leverkusen_setpiece import (
    _arrays as native_arrays,
)
from footballworld.policies.leverkusen_setpiece import (
    _schema_fields as native_schema,
)
from footballworld.policies.leverkusen_tactics import (
    tactic_checkpoint_metadata,
    validate_tactic_checkpoint_metadata,
)
from footballworld.policies.player import PlayerPolicyStep
from tools.messi_transition_context import (
    TRANSITION_FEATURE_NAMES,
    advance_transition_context,
    initial_transition_memory,
)

CHECKPOINT_SCHEMA = "messi.transition-context-a2c/1"
CONTEXT_COUNT = len(TRANSITION_FEATURE_NAMES)
_EXTRA = [
    ("offball_context_actor_w", jax.Array),
    ("offball_context_critic_w", jax.Array),
    ("defense_context_actor_w", jax.Array),
    ("defense_context_critic_w", jax.Array),
]
TransitionParameters = NamedTuple(
    "TransitionParameters", list(SetPieceParameters.__annotations__.items()) + _EXTRA
)
_STATE_EXTRA = [("transition_memory", object), ("transition_features", jax.Array)]
TransitionState = NamedTuple(
    "TransitionState", list(SetPieceState.__annotations__.items()) + _STATE_EXTRA
)
RiskTransitionState = NamedTuple(
    "RiskTransitionState", list(RiskState.__annotations__.items()) + _STATE_EXTRA
)
TransitionTrace = NamedTuple(
    "TransitionTrace",
    list(SetPieceTrace.__annotations__.items()) + [("transition_features", jax.Array)],
)
RiskTransitionTrace = NamedTuple(
    "RiskTransitionTrace",
    list(RiskTrace.__annotations__.items()) + [("transition_features", jax.Array)],
)


def initialize_transition_parameters(native):
    """Host migration is explicit; native arrays keep their shapes and values."""
    if type(native) is not SetPieceParameters:
        raise TypeError("transition migration requires twenty SetPieceParameters")
    return TransitionParameters(
        *native,
        jnp.zeros((CONTEXT_COUNT, 5), jnp.float32),
        jnp.zeros(CONTEXT_COUNT, jnp.float32),
        jnp.zeros((CONTEXT_COUNT, 5), jnp.float32),
        jnp.zeros(CONTEXT_COUNT, jnp.float32),
    )


def effective_parameters(params, context):
    """Ephemeral per-observer offsets; NEVER save these as native parameters.

    Separate dot products avoid changing the legacy F26/F51 matmul widths. Defense
    offsets enter before its existing tanh/prior. No action or random key is added.
    """
    return SetPieceParameters(*params[:20])._replace(
        actor_b=params.actor_b + context @ params.offball_context_actor_w,
        critic_b=params.critic_b + context @ params.offball_context_critic_w,
        defense_actor_b=(
            params.defense_actor_b + context @ params.defense_context_actor_w
        ),
        defense_critic_b=(
            params.defense_critic_b + context @ params.defense_context_critic_w
        ),
    )


def _horizon(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 2.0**-126 <= value <= 60
    ):
        raise ValueError("transition horizon must be normal float32 seconds up to 60")
    return float(value)


@dataclass(frozen=True, slots=True)
class TransitionLeverkusenPolicy(SetPieceLeverkusenPolicy):
    """Delegate the native policy once, injecting only predecision context."""

    delegate: object
    horizon_seconds: float = 10.0
    context_enabled: bool = True

    def __post_init__(self):
        if type(self.delegate) not in (SetPieceLeverkusenPolicy, RiskSetPiecePolicy):
            raise TypeError("transition delegate must be unwrapped setpiece/risk-v8")
        if (
            isinstance(self.delegate, RiskSetPiecePolicy)
            and self.delegate.risk_arm != "B"
        ):
            raise ValueError("transition experiment preserves risk arm B only")
        if type(self.context_enabled) is not bool:
            raise TypeError("context_enabled must be bool")
        _horizon(self.horizon_seconds)

    @property
    def inner_state_type(self):
        return (
            RiskState
            if isinstance(self.delegate, RiskSetPiecePolicy)
            else SetPieceState
        )

    def _inner(self, state):
        return self.inner_state_type(
            *(getattr(state, name) for name in self.inner_state_type._fields)
        )

    def _wrap(self, state, memory, context):
        cls = RiskTransitionState if type(state) is RiskState else TransitionState
        return cls(*state, memory, context)

    def _context(self, observations, roster, memory):
        result = advance_transition_context(
            observations,
            roster,
            memory,
            control_fps=self.base.control_fps,
            horizon_seconds=self.horizon_seconds,
        )
        features = (
            result.features if self.context_enabled else jnp.zeros_like(result.features)
        )
        return result.memory, features

    def initialize(self, observations, roster):
        state = self.delegate.initialize(observations, roster)
        count = observations.valid.shape[0]
        return self._wrap(
            state._replace(params=initialize_transition_parameters(state.params)),
            initial_transition_memory(count),
            jnp.zeros((count, CONTEXT_COUNT), jnp.float32),
        )

    def step(self, observations, roster, state, match_key):
        memory, context = self._context(observations, roster, state.transition_memory)
        inner = self._inner(state)._replace(
            params=effective_parameters(state.params, context)
        )
        result = self.delegate.step(observations, roster, inner, match_key)
        # No row-shaped bias, opponent state, or native override may escape.
        inner = result.state._replace(params=state.params)
        return PlayerPolicyStep(result.action, self._wrap(inner, memory, context))

    def extend_trace(self, trace, state, *, padding=False):
        native = self.delegate.extend_trace(trace, self._inner(state), padding=padding)
        cls = RiskTransitionTrace if type(native) is RiskTrace else TransitionTrace
        features = state.transition_features
        return cls(*native, jnp.zeros_like(features) if padding else features)

    def bootstrap_value(self, observations, roster, state):
        # Pure look-ahead to CURRENT observations, not a mutation of recurrent
        # memory and not a second native decision / same-draw ownership label.
        _, context = self._context(observations, roster, state.transition_memory)
        inner = self._inner(state)._replace(
            params=effective_parameters(state.params, context)
        )
        return self.delegate.bootstrap_value(observations, roster, inner)

    def refresh_roster_state(self, env, rollout, previous_roster, roster, state):
        inner = self.delegate.refresh_roster_state(
            env, rollout, previous_roster, roster, self._inner(state)
        )
        return self._wrap(
            inner,
            initial_transition_memory(state.features.shape[0]),
            jnp.zeros_like(state.transition_features),
        )

    def apply_management_tactics(self, env, rollout, management, roster, state):
        inner = self.delegate.apply_management_tactics(
            env, rollout, management, roster, self._inner(state)
        )
        return self._wrap(
            inner,
            initial_transition_memory(state.features.shape[0]),
            jnp.zeros_like(state.transition_features),
        )


def make_transition_policy(
    env,
    *,
    config=SetPieceA2CConfig(),
    horizon_seconds=10.0,
    context_enabled=True,
    **kwargs,
):
    delegate = make_setpiece_policy(env, config=config, **kwargs)
    return TransitionLeverkusenPolicy(
        delegate.base,
        config,
        delegate.choice_builder,
        delegate,
        _horizon(horizon_seconds),
        context_enabled,
    )


def _update_context_head(params, trace, bootstrap, config, *, defense):
    head = "defense" if defense else "offball"
    prefix = "defense_" if defense else ""
    names = tuple(
        prefix + key for key in ("actor_w", "actor_b", "critic_w", "critic_b")
    ) + (
        head + "_context_actor_w",
        head + "_context_critic_w",
    )
    weights = tuple(getattr(params, name) for name in names)
    features = trace.motion_features if defense else trace.features
    critic_features = motion_critic_features(features) if defense else features
    action = trace.defense_action if defense else trace.sampled_action
    values = trace.defense_value if defense else trace.value
    eligible = trace.defense_eligible if defense else trace.eligible
    mask = (eligible & trace.live_step[:, None]).astype(jnp.float32)
    denominator = jnp.maximum(mask.sum(), 1)
    returns = discounted_returns(trace, bootstrap, config.gamma)
    advantages = jax.lax.stop_gradient(returns - values)
    context = trace.transition_features
    rate = config.defense_learning_rate if defense else config.learning_rate
    value_weight = config.motion_value_weight if defense else config.value_weight
    entropy_weight = config.motion_entropy_weight if defense else config.entropy_weight

    def loss(w):
        bias = w[1] + context @ w[4]
        logits = (
            motion_logits(features, w[0], bias, DEFENSE_PRIOR)
            if defense
            else features @ w[0] + bias
        )
        logs = jax.nn.log_softmax(logits, axis=-1)
        chosen = jnp.take_along_axis(logs, action[..., None], axis=-1)[..., 0]
        entropy = -jnp.sum(jnp.exp(logs) * logs, axis=-1)
        predicted = critic_features @ w[2] + (w[3] + context @ w[5])
        actor_loss = -jnp.sum(mask * chosen * advantages) / denominator
        value_loss = 0.5 * jnp.sum(mask * (predicted - returns) ** 2) / denominator
        mean_entropy = jnp.sum(mask * entropy) / denominator
        total = actor_loss + value_weight * value_loss - entropy_weight * mean_entropy
        return total, (actor_loss, value_loss, mean_entropy)

    (total, auxiliary), gradients = jax.value_and_grad(loss, has_aux=True)(weights)
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in gradients))
    scale = jnp.minimum(1.0, config.max_grad_norm / jnp.maximum(norm, 1e-12))
    updated = tuple(
        w - rate * scale * g for w, g in zip(weights, gradients, strict=True)
    )
    delta = [jnp.sum((a - b) ** 2) for a, b in zip(updated, weights, strict=True)]
    metrics = {
        head + "_eligible_samples": mask.sum(),
        head + "_loss": total,
        head + "_gradient_norm": norm,
        head + "_actor_delta_l2": jnp.sqrt(delta[0] + delta[1] + delta[4]),
        head + "_critic_delta_l2": jnp.sqrt(delta[2] + delta[3] + delta[5]),
        head + "_context_actor_delta_l2": jnp.sqrt(delta[4]),
        head + "_context_critic_delta_l2": jnp.sqrt(delta[5]),
    }
    if not defense:
        metrics.update(
            loss=total,
            actor_loss=auxiliary[0],
            value_loss=auxiliary[1],
            entropy=auxiliary[2],
            gradient_norm=norm,
            clipped_gradient_norm=norm * scale,
            eligible_samples=mask.sum(),
        )
    return dict(zip(names, updated, strict=True)), metrics


def update_transition_a2c(params, trace, bootstrap, config=SetPieceA2CConfig()):
    if type(params) is not TransitionParameters:
        raise TypeError("transition update requires TransitionParameters")
    count = trace.features.shape[1]
    if bootstrap.shape != (4 * count + 1,):
        raise ValueError("transition bootstrap must retain the five-head layout")
    if trace.transition_features.shape != (*trace.features.shape[:2], CONTEXT_COUNT):
        raise ValueError("transition trace feature shape changed")
    native = SetPieceTrace(*(getattr(trace, name) for name in SetPieceTrace._fields))
    # The unchanged three heads train once. Suppress the two replaced losses,
    # then splice their correctly context-conditioned updates from ORIGINAL params.
    native = native._replace(
        eligible=jnp.zeros_like(native.eligible),
        defense_eligible=jnp.zeros_like(native.defense_eligible),
    )
    retained, metrics = update_setpiece_a2c(
        SetPieceParameters(*params[:20]), native, bootstrap, config
    )
    support, sm = _update_context_head(
        params, trace, bootstrap[:count], config, defense=False
    )
    defense, dm = _update_context_head(
        params,
        trace,
        bootstrap[count + 1 : 2 * count + 1],
        config,
        defense=True,
    )
    result = TransitionParameters(*retained, *params[20:])._replace(
        **support, **defense
    )
    metrics = {**metrics, **sm, **dm}
    actor_indices = (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 22)
    critic_indices = tuple(i for i in range(24) if i not in actor_indices)
    deltas = [jnp.sum((a - b) ** 2) for a, b in zip(result, params, strict=True)]
    metrics.update(
        actor_delta_l2=jnp.sqrt(sum(deltas[i] for i in actor_indices)),
        critic_delta_l2=jnp.sqrt(sum(deltas[i] for i in critic_indices)),
        parameter_delta_l2=jnp.sqrt(sum(deltas)),
    )
    return result, metrics


def _schema_fields():
    return {
        "schema": CHECKPOINT_SCHEMA,
        "native_contract": native_schema(),
        "transition_feature_names": list(TRANSITION_FEATURE_NAMES),
        "context_heads": ["offball", "defense"],
        "context_injection": "separate-dot-preactivation-bias/1",
        "transition_event": "observed-confirmed-team-control-change/1",
        "joint_role_assignment": False,
        "native_parameter_count": 20,
    }


def _arrays(params):
    if type(params) is not TransitionParameters:
        raise TypeError("transition checkpoint requires TransitionParameters")
    arrays = native_arrays(SetPieceParameters(*params[:20]))
    shapes = ((CONTEXT_COUNT, 5), (CONTEXT_COUNT,)) * 2
    for name, value, shape in zip(
        TransitionParameters._fields[20:], params[20:], shapes, strict=True
    ):
        array = np.asarray(value)
        if (
            array.shape != shape
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError("invalid transition parameter: " + name)
        arrays[name] = array
    return arrays


def save_transition_checkpoint(
    path,
    params,
    *,
    tactic,
    config,
    horizon_seconds=10.0,
    metadata=None,
):
    if type(config) is not SetPieceA2CConfig:
        raise TypeError("transition checkpoint preserves SetPieceA2CConfig")
    arrays = _arrays(params)
    receipt = dict(metadata or {})
    protected = {
        **_schema_fields(),
        **tactic_checkpoint_metadata(tactic),
        "hyperparameters": asdict(config),
        "horizon_seconds": _horizon(horizon_seconds),
    }
    for name, value in protected.items():
        if name in receipt and receipt[name] != value:
            raise ValueError("conflicting transition checkpoint schema: " + name)
        receipt[name] = value
    path = Path(path)
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("linked transition checkpoint path")
    encoded = np.asarray(json.dumps(receipt, sort_keys=True, allow_nan=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays, metadata_json=encoded)


def load_transition_checkpoint(path, *, tactic):
    path = Path(path)
    if (
        any(p.is_symlink() for p in (path, *path.parents))
        or not path.is_file()
        or path.stat().st_size > 8 * 1024**2
    ):
        raise ValueError("unsafe transition checkpoint input")
    with zipfile.ZipFile(path) as zipped:
        entries = zipped.infolist()
        if len(entries) != 25:
            raise ValueError("invalid transition checkpoint fields")
        if sum(entry.file_size for entry in entries) > 4 * 1024**2 or any(
            entry.is_dir() for entry in entries
        ):
            raise ValueError("invalid or oversized expanded transition checkpoint")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {*TransitionParameters._fields, "metadata_json"}:
            raise ValueError("invalid transition checkpoint fields")
        encoded = archive["metadata_json"]
        if encoded.shape != () or encoded.dtype.kind != "U":
            raise ValueError("transition metadata must be scalar Unicode JSON")
        metadata = json.loads(str(encoded))
        if not isinstance(metadata, dict) or any(
            metadata.get(k) != v for k, v in _schema_fields().items()
        ):
            raise ValueError("transition checkpoint schema mismatch")
        validate_tactic_checkpoint_metadata(metadata, tactic)
        _horizon(metadata["horizon_seconds"])
        config = SetPieceA2CConfig(**metadata["hyperparameters"])
        params = TransitionParameters(
            *(archive[name].copy() for name in TransitionParameters._fields)
        )
        _arrays(params)
    return TransitionParameters(*(jnp.asarray(x) for x in params)), config, metadata
