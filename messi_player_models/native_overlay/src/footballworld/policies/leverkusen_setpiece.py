"""Setpiece-v6: preserve sixteen player leaves, learn legal restart/header choices.

The engine, opponent and ordinary movement/contact decisions remain unchanged.
The fifth head learns from pre-selection legal opportunities, never from a
success-filtered subset. Coefficients are authored priors, not measured rates.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.policies.leverkusen_defense import (
    DefenseA2CConfig,
    DefenseLeverkusenPolicy,
    DefenseParameters,
    DefenseState,
    DefenseTrace,
    initialize_defense_parameters,
    make_defense_policy,
    update_defense_a2c,
)
from footballworld.policies.leverkusen_defense import (
    _arrays as _defense_arrays,
)
from footballworld.policies.leverkusen_defense import (
    _schema_fields as _defense_schema_fields,
)
from footballworld.policies.leverkusen_rl import discounted_returns
from footballworld.policies.leverkusen_setpiece_choices import (
    SETPIECE_ACTION_NAMES,
    SETPIECE_FEATURE_NAMES,
    apply_setpiece_choice,
    make_setpiece_choice_builder,
)
from footballworld.policies.leverkusen_tactics import (
    tactic_checkpoint_metadata,
    validate_tactic_checkpoint_metadata,
)
from footballworld.policies.player import PlayerPolicyStep

CHECKPOINT_SCHEMA = "footballworld.leverkusen-setpiece-a2c/6"
FEATURE_COUNT = len(SETPIECE_FEATURE_NAMES)
ACTION_COUNT = len(SETPIECE_ACTION_NAMES)
SETPIECE_CONTRACT = {
    "schema": "footballworld.leverkusen-setpiece/1",
    "learned_candidate_selection": True,
    "specialist_takers": True,
    "experimental_footedness": False,
}


@dataclass(frozen=True, slots=True)
class SetPieceA2CConfig(DefenseA2CConfig):
    setpiece_learning_rate: float = 0.003
    setpiece_entropy_weight: float = 0.005
    setpiece_value_weight: float = 0.5

    def __post_init__(self):
        DefenseA2CConfig.__post_init__(self)
        for name in (
            "setpiece_learning_rate",
            "setpiece_entropy_weight",
            "setpiece_value_weight",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError("invalid setpiece hyperparameter")
        if self.setpiece_learning_rate == 0:
            raise ValueError("setpiece learning rate must be positive")


SetPieceParameters = NamedTuple(
    "SetPieceParameters",
    list(DefenseParameters.__annotations__.items())
    + [
        ("setpiece_" + leaf, jax.Array)
        for leaf in ("actor_w", "actor_b", "critic_w", "critic_b")
    ],
)
_EXTRA_FIELDS = [
    ("setpiece_features", jax.Array),
    ("setpiece_legal", jax.Array),
    ("setpiece_prior", jax.Array),
    ("setpiece_action", jax.Array),
    ("setpiece_value", jax.Array),
    ("setpiece_eligible", jax.Array),
    ("setpiece_kind", jax.Array),
]
SetPieceState = NamedTuple(
    "SetPieceState", list(DefenseState.__annotations__.items()) + _EXTRA_FIELDS
)
SetPieceTrace = NamedTuple(
    "SetPieceTrace", list(DefenseTrace.__annotations__.items()) + _EXTRA_FIELDS
)


def initialize_setpiece_parameters(key, defense=None):
    old = initialize_defense_parameters(key) if defense is None else defense
    if type(old) is not DefenseParameters:
        raise TypeError("setpiece warm start requires sixteen DefenseParameters leaves")
    return SetPieceParameters(
        *old,
        jnp.zeros((FEATURE_COUNT, ACTION_COUNT), jnp.float32),
        jnp.zeros(ACTION_COUNT, jnp.float32),
        jnp.zeros(FEATURE_COUNT, jnp.float32),
        jnp.float32(0),
    )


def setpiece_logits(features, legal, prior, actor_w, actor_b):
    residual = 2 * jnp.tanh((features @ actor_w + actor_b) / 2)
    fallback = jnp.arange(ACTION_COUNT) == 0
    safe = jnp.where(jnp.any(legal, axis=-1, keepdims=True), legal, fallback)
    return jnp.where(safe, prior + residual, -1e9)


@dataclass(frozen=True, slots=True)
class SetPieceLeverkusenPolicy(DefenseLeverkusenPolicy):
    choice_builder: object

    def initialize(self, observations, roster):
        old = DefenseLeverkusenPolicy.initialize(self, observations, roster)
        n = observations.valid.shape[0]
        return SetPieceState(
            *old._replace(params=initialize_setpiece_parameters(jax.random.PRNGKey(0))),
            jnp.zeros((n, FEATURE_COUNT), jnp.float32),
            jnp.zeros((n, ACTION_COUNT), bool),
            jnp.zeros((n, ACTION_COUNT), jnp.float32),
            jnp.zeros(n, jnp.int32),
            jnp.zeros(n, jnp.float32),
            jnp.zeros(n, bool),
            jnp.zeros(n, jnp.int32),
        )

    def make_coach(self, reference, coach_config):
        from footballworld.policies.leverkusen_coach import LeverkusenCoach
        from footballworld.policies.leverkusen_setpiece_coach import (
            SpecialistSetPieceCoach,
        )

        return SpecialistSetPieceCoach(
            LeverkusenCoach(reference, coach_config),
            controlled_team=self.base.controlled_team,
        )

    def step(self, observations, roster, state, match_key, *, risk_context=None):
        native = DefenseLeverkusenPolicy.step(
            self,
            observations,
            roster,
            DefenseState(*state[: len(DefenseState._fields)]),
            match_key,
            risk_context=risk_context,
        )
        risk = None
        if risk_context is not None:
            native, risk = native
        choices = self.choice_builder(
            observations, roster, native.action, native.state.base_state
        )
        # Native is the conservative restart prior. A legal attacking header
        # instead prefers a directed SHOT over the old HEAD+CONTROL request.
        prior = jnp.broadcast_to(
            jnp.asarray((0.0, -1.0, -1.0, -1.0, -1.0, -1.0)), choices.legal.shape
        )
        header = choices.event_kind == -1
        prior = jnp.where(
            header[:, None], jnp.asarray((-2.0, 0.0, 0.0, -1.0, -1.0, -1.0)), prior
        )
        params = state.params
        logits = setpiece_logits(
            choices.features,
            choices.legal,
            prior,
            params.setpiece_actor_w,
            params.setpiece_actor_b,
        )
        key = jax.random.fold_in(match_key, jnp.uint32(0x5E7F1ECE))
        keys = jax.vmap(lambda tick: jax.random.fold_in(key, tick))(
            observations.match.control_tick
        )
        keys = jax.vmap(jax.random.fold_in)(
            keys, roster.player_id[observations.self_state.player_index]
        )
        sampled = jax.vmap(jax.random.categorical)(keys, logits).astype(jnp.int32)
        chosen = jnp.where(state.training, sampled, jnp.argmax(logits, axis=-1)).astype(
            jnp.int32
        )
        chosen = jnp.where(choices.eligible, chosen, 0)
        action, base_state = apply_setpiece_choice(
            choices,
            chosen,
            observations,
            roster,
            native.action,
            native.state.base_state,
        )
        value = choices.features @ params.setpiece_critic_w + params.setpiece_critic_b
        result = PlayerPolicyStep(
            action,
            SetPieceState(
                *native.state._replace(base_state=base_state),
                choices.features,
                choices.legal,
                prior,
                chosen,
                value,
                choices.eligible,
                choices.event_kind,
            ),
        )
        return result if risk_context is None else (result, risk)

    def extend_trace(self, trace, state, *, padding=False):
        old = DefenseLeverkusenPolicy.extend_trace(self, trace, state, padding=padding)
        extras = tuple(getattr(state, name) for name, _ in _EXTRA_FIELDS)
        if padding:
            extras = tuple(jnp.zeros_like(x) for x in extras)
        return SetPieceTrace(*old, *extras)

    def bootstrap_value(self, observations, roster, state):
        old = DefenseLeverkusenPolicy.bootstrap_value(self, observations, roster, state)
        # Features are public-observation-only; no native second decision and
        # no sampled candidate/action is allowed in the value baseline.
        features = self.choice_builder.features(observations, roster)
        value = (
            features @ state.params.setpiece_critic_w + state.params.setpiece_critic_b
        )
        return jnp.concatenate((old, value))


def make_setpiece_policy(
    env, *, config=SetPieceA2CConfig(), alonso_risk_arm=None, **kwargs
):
    if not isinstance(config, SetPieceA2CConfig):
        raise TypeError("setpiece policy requires SetPieceA2CConfig")
    old = make_defense_policy(env, config=config, **kwargs)
    builder = make_setpiece_choice_builder(
        env,
        controlled_team=old.base.controlled_team,
        baseline_config=old.base.baseline.config,
    )
    policy = SetPieceLeverkusenPolicy(old.base, config, builder)
    if alonso_risk_arm is not None:
        from footballworld.policies.leverkusen_alonso_risk import (
            RISK_ARMS,
            RiskSetPiecePolicy,
        )

        if alonso_risk_arm not in RISK_ARMS:
            raise ValueError("unknown Alonso risk arm")
        if old.base.tactic == "alonso_3421" and alonso_risk_arm != "A0":
            if not getattr(old.base.tactical_policy, "channels_enabled", False):
                raise ValueError("Alonso risk requires channels-v7 support")
            return RiskSetPiecePolicy(old.base, config, builder, alonso_risk_arm)
    return policy


def update_setpiece_a2c(params, trace, bootstrap, config=SetPieceA2CConfig()):
    n = trace.features.shape[1]
    if bootstrap.shape != (4 * n + 1,):
        raise ValueError(
            "setpiece bootstrap requires defense bootstrap plus setpiece[P]"
        )
    previous = DefenseTrace(*(getattr(trace, name) for name in DefenseTrace._fields))
    old, metrics = update_defense_a2c(
        DefenseParameters(*params[:16]), previous, bootstrap[: 3 * n + 1], config
    )
    weights = tuple(params[16:])
    returns = discounted_returns(trace, bootstrap[3 * n + 1 :], config.gamma)
    advantage = jax.lax.stop_gradient(returns - trace.setpiece_value)
    mask = (trace.setpiece_eligible & trace.live_step[:, None]).astype(jnp.float32)
    denom = jnp.maximum(mask.sum(), 1)

    def loss(w):
        logits = setpiece_logits(
            trace.setpiece_features,
            trace.setpiece_legal,
            trace.setpiece_prior,
            w[0],
            w[1],
        )
        logs = jax.nn.log_softmax(logits, axis=-1)
        selected = jnp.take_along_axis(logs, trace.setpiece_action[..., None], axis=-1)[
            ..., 0
        ]
        entropy = -jnp.sum(jnp.exp(logs) * logs, axis=-1)
        value = trace.setpiece_features @ w[2] + w[3]
        return (
            jnp.sum(
                mask
                * (
                    -selected * advantage
                    + config.setpiece_value_weight * 0.5 * (value - returns) ** 2
                    - config.setpiece_entropy_weight * entropy
                )
            )
            / denom
        )

    total, gradient = jax.value_and_grad(loss)(weights)
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in gradient))
    scale = jnp.minimum(1.0, config.max_grad_norm / jnp.maximum(norm, 1e-12))
    updated = tuple(
        w - config.setpiece_learning_rate * scale * g
        for w, g in zip(weights, gradient, strict=True)
    )
    actor_delta = jnp.sqrt(
        sum(jnp.sum((a - b) ** 2) for a, b in zip(updated[:2], weights[:2]))
    )
    critic_delta = jnp.sqrt(
        sum(jnp.sum((a - b) ** 2) for a, b in zip(updated[2:], weights[2:]))
    )
    result = SetPieceParameters(*old, *updated)
    return result, {
        **metrics,
        "setpiece_eligible_samples": mask.sum(),
        "setpiece_restart_samples": (mask * (trace.setpiece_kind > 0)).sum(),
        "setpiece_header_samples": (mask * (trace.setpiece_kind == -1)).sum(),
        "setpiece_actor_delta_l2": actor_delta,
        "setpiece_critic_delta_l2": critic_delta,
        "setpiece_gradient_norm": norm,
        "setpiece_loss": total,
        "actor_delta_l2": jnp.sqrt(metrics["actor_delta_l2"] ** 2 + actor_delta**2),
        "critic_delta_l2": jnp.sqrt(metrics["critic_delta_l2"] ** 2 + critic_delta**2),
        "parameter_delta_l2": jnp.sqrt(
            sum(jnp.sum((a - b) ** 2) for a, b in zip(result, params, strict=True))
        ),
    }


def _schema_fields():
    return {
        **_defense_schema_fields(),
        "schema": CHECKPOINT_SCHEMA,
        "setpiece_feature_names": list(SETPIECE_FEATURE_NAMES),
        "setpiece_action_names": list(SETPIECE_ACTION_NAMES),
        "setpiece_contract": SETPIECE_CONTRACT,
        "setpiece_credit": "preselection-legal-opportunity-not-contact-success/1",
    }


def _arrays(params):
    if type(params) is not SetPieceParameters:
        raise TypeError("setpiece checkpoint requires SetPieceParameters")
    result = _defense_arrays(DefenseParameters(*params[:16]))
    shapes = ((FEATURE_COUNT, ACTION_COUNT), (ACTION_COUNT,), (FEATURE_COUNT,), ())
    for name, value, shape in zip(
        SetPieceParameters._fields[16:], params[16:], shapes, strict=True
    ):
        array = np.asarray(value)
        if (
            array.shape != shape
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError("invalid setpiece checkpoint parameter")
        result[name] = array
    return result


def save_setpiece_checkpoint(path, params, *, tactic, config, metadata=None):
    if not isinstance(config, SetPieceA2CConfig):
        raise TypeError("setpiece checkpoint requires setpiece configuration")
    arrays = _arrays(params)
    receipt = dict(metadata or {})
    for key, value in {
        **_schema_fields(),
        **tactic_checkpoint_metadata(tactic),
    }.items():
        if key in receipt and receipt[key] != value:
            raise ValueError("conflicting setpiece schema")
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


def load_setpiece_checkpoint(path, *, tactic):
    with np.load(Path(path), allow_pickle=False) as archive:
        if set(archive.files) != {*SetPieceParameters._fields, "metadata_json"}:
            raise ValueError("invalid setpiece checkpoint fields")
        encoded = archive["metadata_json"]
        if encoded.shape != () or encoded.dtype.kind != "U":
            raise ValueError("invalid setpiece metadata encoding")
        metadata = json.loads(str(encoded))
        if not isinstance(metadata, dict) or any(
            metadata.get(k) != v for k, v in _schema_fields().items()
        ):
            raise ValueError("setpiece checkpoint schema mismatch")
        validate_tactic_checkpoint_metadata(metadata, tactic)
        config = SetPieceA2CConfig(**metadata["hyperparameters"])
        params = SetPieceParameters(
            *(archive[name].copy() for name in SetPieceParameters._fields)
        )
        _arrays(params)
    return SetPieceParameters(*(jnp.asarray(x) for x in params)), config, metadata
