"""Defense-v3: retain native marking, learn bounded defense/GK movement.

The first eight parameter leaves continue joint-v2 support/pass/shot learning.
Two additional observation-only actor-critics adjust native movement, not the
engine's tackle, catch, parry, legality or manager decisions. All coefficients
are explicit design priors, not measured football or demonstrated improvements.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action import IntentAction
from footballworld.policies.leverkusen_coach import (
    CoachedLeverkusenPolicy,
    CoachedLeverkusenRLPolicy,
    make_coached_leverkusen_rl_policy,
)
from footballworld.policies.leverkusen_defense_motion import (
    DEFENSE_ACTION_NAMES,
    KEEPER_ACTION_NAMES,
    MOTION_FEATURE_COUNT,
    MOTION_FEATURE_NAMES,
    attack_only_targets,
    movement_choices,
)
from footballworld.policies.leverkusen_joint import (
    JointA2CConfig,
    JointLeverkusenPolicy,
    JointParameters,
    JointState,
    JointTrace,
    _PrecomputedBaseline,
    initialize_joint_parameters,
    joint_selector,
    update_joint_a2c,
)
from footballworld.policies.leverkusen_joint import (
    _arrays as _joint_arrays,
)
from footballworld.policies.leverkusen_joint import (
    _schema_fields as _joint_schema_fields,
)
from footballworld.policies.leverkusen_rl import LeverkusenRLState, discounted_returns
from footballworld.policies.leverkusen_tactics import (
    tactic_checkpoint_metadata,
    validate_tactic_checkpoint_metadata,
)
from footballworld.policies.player import PlayerPolicyStep

CHECKPOINT_SCHEMA = "footballworld.leverkusen-defense-a2c/3"
DEFENSE_PRIOR = (0.0, -2.0, -2.0, -2.0, -2.0)
KEEPER_PRIOR = (0.0, -3.0, -3.0, -3.0, -3.0)
_NATIVE_COLUMNS = tuple(
    MOTION_FEATURE_NAMES.index(name) for name in ("native_move_x", "native_move_y")
)


@dataclass(frozen=True, slots=True)
class DefenseA2CConfig(JointA2CConfig):
    defense_learning_rate: float = 0.003
    keeper_learning_rate: float = 0.001
    motion_entropy_weight: float = 0.005
    motion_value_weight: float = 0.5

    def __post_init__(self):
        JointA2CConfig.__post_init__(self)
        if not 0 < self.defense_learning_rate <= 1:
            raise ValueError("defense learning rate must be in (0, 1]")
        if not 0 < self.keeper_learning_rate <= 1:
            raise ValueError("keeper learning rate must be in (0, 1]")


DefenseParameters = NamedTuple(
    "DefenseParameters",
    list(JointParameters.__annotations__.items())
    + [
        (f"{head}_{leaf}", jax.Array)
        for head in ("defense", "keeper")
        for leaf in ("actor_w", "actor_b", "critic_w", "critic_b")
    ],
)
_MOTION_FIELDS = [
    ("motion_features", jax.Array),
    ("defense_action", jax.Array),
    ("defense_value", jax.Array),
    ("defense_eligible", jax.Array),
    ("keeper_action", jax.Array),
    ("keeper_value", jax.Array),
    ("keeper_eligible", jax.Array),
]
DefenseState = NamedTuple(
    "DefenseState", list(JointState.__annotations__.items()) + _MOTION_FIELDS
)
DefenseTrace = NamedTuple(
    "DefenseTrace", list(JointTrace.__annotations__.items()) + _MOTION_FIELDS
)


def initialize_defense_parameters(key, joint=None):
    old = initialize_joint_parameters(key) if joint is None else joint
    if type(old) is not JointParameters:
        raise TypeError("defense warm start requires JointParameters")
    zeros = (
        jnp.zeros((MOTION_FEATURE_COUNT, 5), jnp.float32),
        jnp.zeros(5, jnp.float32),
        jnp.zeros(MOTION_FEATURE_COUNT, jnp.float32),
        jnp.float32(0),
    )
    return DefenseParameters(*old, *zeros, *zeros)


def motion_critic_features(features):
    # The value baseline must not depend on sampled native-action randomness.
    # This also avoids executing the native policy again for a bootstrap value.
    return features.at[..., jnp.asarray(_NATIVE_COLUMNS)].set(0.0)


def motion_logits(features, actor_w, actor_b, prior):
    residual = 2.0 * jnp.tanh((features @ actor_w + actor_b) / 2.0)
    return residual + jnp.asarray(prior, jnp.float32)


def _motion_values(params, features, head):
    return motion_critic_features(features) @ getattr(
        params, head + "_critic_w"
    ) + getattr(params, head + "_critic_b")


def _sample_motion(params, features, observations, roster, key, training, head):
    prior = DEFENSE_PRIOR if head == "defense" else KEEPER_PRIOR
    logits = motion_logits(
        features,
        getattr(params, head + "_actor_w"),
        getattr(params, head + "_actor_b"),
        prior,
    )
    stream = 0xDEF2026 if head == "defense" else 0x6B2026
    key = jax.random.fold_in(key, jnp.uint32(stream))
    keys = jax.vmap(lambda tick: jax.random.fold_in(key, tick))(
        observations.match.control_tick
    )
    keys = jax.vmap(jax.random.fold_in)(
        keys, roster.player_id[observations.self_state.player_index]
    )
    sampled = jax.vmap(jax.random.categorical)(keys, logits)
    chosen = jnp.where(training, sampled, jnp.argmax(logits, axis=-1))
    return chosen.astype(jnp.int32), _motion_values(params, features, head)


@dataclass(frozen=True, slots=True)
class _AttackOnlyCoachedPolicy(CoachedLeverkusenPolicy):
    def targets(self, observations, roster, state):
        return attack_only_targets(
            CoachedLeverkusenPolicy.targets(self, observations, roster, state)
        )


@dataclass(frozen=True, slots=True)
class _RiskSupportPolicy(_AttackOnlyCoachedPolicy):
    risk_plan: object

    def targets(self, observations, roster, state):
        plan = _AttackOnlyCoachedPolicy.targets(self, observations, roster, state)
        risk = self.risk_plan
        return plan._replace(
            target=jnp.where(
                risk.attack_owned[:, None], risk.attack_target, plan.target
            ),
            enabled=plan.enabled & ~risk.suppress_support,
        )


@dataclass(frozen=True, slots=True)
class DefenseLeverkusenPolicy(JointLeverkusenPolicy):
    def initialize(self, observations, roster):
        state = JointLeverkusenPolicy.initialize(self, observations, roster)
        n = observations.valid.shape[0]
        extras = (
            jnp.zeros((n, MOTION_FEATURE_COUNT), jnp.float32),
            jnp.zeros(n, jnp.int32),
            jnp.zeros(n, jnp.float32),
            jnp.zeros(n, bool),
            jnp.zeros(n, jnp.int32),
            jnp.zeros(n, jnp.float32),
            jnp.zeros(n, bool),
        )
        return DefenseState(
            *state._replace(
                params=initialize_defense_parameters(jax.random.PRNGKey(0))
            ),
            *extras,
        )

    def _choices(self, observations, roster, native_action):
        return movement_choices(
            observations,
            roster,
            native_action,
            self.base.controlled_team,
            half_length=self.base.half_length,
            half_width=self.base.half_width,
            keeper_max_native_power=self.base.baseline.config.goalkeeper_power,
        )

    def step(self, observations, roster, state, match_key, *, risk_context=None):
        select = self.base.baseline.step_with_possession_selector
        if getattr(self.base.tactical_policy, "channels_enabled", False):
            from functools import partial

            from footballworld.policies.leverkusen_alonso_finishing import (
                select_alonso_possession,
            )

            select = partial(
                select_alonso_possession,
                self.base.baseline,
                half_length=self.base.half_length,
            )
        options = {} if risk_context is None else {"movement_provenance": True}
        selected = select(
            observations,
            roster,
            state.base_state,
            match_key,
            selector=joint_selector,
            parameters=state.params,
            training=state.training,
            controlled_team=self.base.controlled_team,
            **options,
        )
        cached = _PrecomputedBaseline(PlayerPolicyStep(selected.action, selected.state))
        support_base = replace(self.base, baseline=cached)
        risk = None
        if risk_context is not None:
            from footballworld.policies.leverkusen_alonso_risk import alonso_risk_plan

            lease, arm = risk_context[:2]
            continuing = risk_context[2] if len(risk_context) == 3 else None
            risk = alonso_risk_plan(
                observations,
                roster,
                selected.state,
                selected.action,
                selected.move_ownership,
                lease,
                self.base.targets(observations, roster, selected.state),
                controlled_team=self.base.controlled_team,
                half_length=self.base.half_length,
                half_width=self.base.half_width,
                arm=arm,
                continuing_run=continuing,
            )
            support_base = _RiskSupportPolicy(
                **{
                    field.name: getattr(support_base, field.name)
                    for field in fields(support_base)
                },
                risk_plan=risk,
            )
        support_policy = CoachedLeverkusenRLPolicy(support_base, self.config)
        # self.base's target override protects BOTH the authored movement and
        # the old residual layer, not merely the residual's learning mask.
        support = support_policy.step(
            observations, roster, LeverkusenRLState(*state[:8]), match_key
        )
        if getattr(self.base.tactical_policy, "channels_enabled", False):
            from footballworld.policies.leverkusen_alonso_channels import (
                accelerate_alonso_support,
            )

            support = support._replace(
                action=accelerate_alonso_support(
                    observations,
                    roster,
                    support.state,
                    support.action,
                    controlled_team=self.base.controlled_team,
                    base_power=self.base.config.support_power,
                )
            )
        context = self._critic_features(observations, roster, support.state.features)
        onball_value = (
            context @ state.params.onball_critic_w + state.params.onball_critic_b
        )
        choices = self._choices(observations, roster, selected.action)
        index = observations.self_state.player_index
        committed = (selected.state.planned_receiver == index) | (
            selected.state.loose_chaser == index
        )
        # Fix ownership BEFORE sampling. Authored moves cannot train an old
        # native-residual action which will never be executed.
        defense_eligible = choices.defense_eligible & ~committed
        keeper_eligible = choices.keeper_eligible & ~committed
        if risk is not None:
            # Ownership blocks NEW authored takeover, not the retained v7
            # bounded residual. A1 and every B/C fallback keep that old path.
            defense_eligible &= ~risk.defense_owned
        defense_action, defense_value = _sample_motion(
            state.params,
            choices.features,
            observations,
            roster,
            match_key,
            state.training,
            "defense",
        )
        keeper_action, keeper_value = _sample_motion(
            state.params,
            choices.features,
            observations,
            roster,
            match_key,
            state.training,
            "keeper",
        )
        eligible = defense_eligible | keeper_eligible
        chosen = jnp.where(keeper_eligible, keeper_action, defense_action)
        rows = jnp.arange(index.shape[0])
        move = choices.moves[rows, chosen]
        action = support.action._replace(
            move=jnp.where(eligible[:, None], move, support.action.move)
        )
        if risk is not None:
            from footballworld.policies.leverkusen_alonso_risk import risk_defense_move

            authored = risk_defense_move(risk, observations)
            action = action._replace(
                move=jnp.where(risk.defense_owned[:, None], authored, action.move)
            )
        result = PlayerPolicyStep(
            action,
            DefenseState(
                *support.state,
                selected.possession_trace,
                context,
                onball_value,
                choices.features,
                defense_action,
                defense_value,
                defense_eligible,
                keeper_action,
                keeper_value,
                keeper_eligible,
            ),
        )
        return result if risk_context is None else (result, risk)

    def extend_trace(self, trace, state, *, padding=False):
        joint = JointLeverkusenPolicy.extend_trace(self, trace, state, padding=padding)
        extra = tuple(getattr(state, name) for name, _ in _MOTION_FIELDS)
        if padding:
            extra = tuple(jnp.zeros_like(x) for x in extra)
        return DefenseTrace(*joint, *extra)

    def bootstrap_value(self, observations, roster, state):
        joint = JointLeverkusenPolicy.bootstrap_value(self, observations, roster, state)
        features = self._choices(
            observations, roster, IntentAction.neutral(observations.valid.shape[0])
        ).features
        return jnp.concatenate(
            (
                joint,
                _motion_values(state.params, features, "defense"),
                _motion_values(state.params, features, "keeper"),
            )
        )


def make_defense_policy(env, *, config=DefenseA2CConfig(), **kwargs):
    if not isinstance(config, DefenseA2CConfig):
        raise TypeError("defense policy requires DefenseA2CConfig")
    old = make_coached_leverkusen_rl_policy(env, config=config, **kwargs)
    # Native urgent GK rush/sweep emits pressure_power. The movement guard
    # distinguishes it from ordinary cover by power, so refuse ambiguous
    # custom settings rather than learning over an immediate save response.
    native_config = old.base.baseline.config
    if native_config.pressure_power <= native_config.goalkeeper_power:
        raise ValueError("defense-v3 requires pressure_power > goalkeeper_power")
    protected = _AttackOnlyCoachedPolicy(
        **{field.name: getattr(old.base, field.name) for field in fields(old.base)}
    )
    return DefenseLeverkusenPolicy(protected, config)


def _update_motion(params, trace, bootstrap, config, head):
    weights = tuple(
        getattr(params, f"{head}_{leaf}")
        for leaf in ("actor_w", "actor_b", "critic_w", "critic_b")
    )
    returns = discounted_returns(trace, bootstrap, config.gamma)
    advantage = jax.lax.stop_gradient(returns - getattr(trace, head + "_value"))
    mask = (getattr(trace, head + "_eligible") & trace.live_step[:, None]).astype(
        jnp.float32
    )
    denominator = jnp.maximum(jnp.sum(mask), 1.0)
    prior = DEFENSE_PRIOR if head == "defense" else KEEPER_PRIOR

    def loss(w):
        logits = motion_logits(trace.motion_features, w[0], w[1], prior)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        chosen = jnp.take_along_axis(
            log_probs, getattr(trace, head + "_action")[..., None], axis=-1
        )[..., 0]
        entropy = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)
        actor_loss = -jnp.sum(mask * chosen * advantage) / denominator
        values = motion_critic_features(trace.motion_features) @ w[2] + w[3]
        value_loss = 0.5 * jnp.sum(mask * (values - returns) ** 2) / denominator
        return (
            actor_loss
            + config.motion_value_weight * value_loss
            - (config.motion_entropy_weight * jnp.sum(mask * entropy) / denominator)
        )

    total, gradients = jax.value_and_grad(loss)(weights)
    norm = jnp.sqrt(sum(jnp.sum(x * x) for x in gradients))
    factor = jnp.minimum(1.0, config.max_grad_norm / jnp.maximum(norm, 1e-12))
    rate = getattr(config, head + "_learning_rate")
    updated = tuple(
        w - rate * factor * g for w, g in zip(weights, gradients, strict=True)
    )
    actor_delta = jnp.sqrt(
        sum(jnp.sum((a - b) ** 2) for a, b in zip(updated[:2], weights[:2]))
    )
    critic_delta = jnp.sqrt(
        sum(jnp.sum((a - b) ** 2) for a, b in zip(updated[2:], weights[2:]))
    )
    return updated, {
        head + "_eligible_samples": jnp.sum(mask),
        head + "_loss": total,
        head + "_gradient_norm": norm,
        head + "_actor_delta_l2": actor_delta,
        head + "_critic_delta_l2": critic_delta,
    }


def update_defense_a2c(params, trace, bootstrap, config=DefenseA2CConfig()):
    n = trace.features.shape[1]
    if bootstrap.shape != (3 * n + 1,):
        raise ValueError(
            "defense bootstrap must contain support[P], onball[1], defense[P], keeper[P]"
        )
    joint_trace = JointTrace(*(getattr(trace, name) for name in JointTrace._fields))
    joint, metrics = update_joint_a2c(
        JointParameters(*params[:8]), joint_trace, bootstrap[: n + 1], config
    )
    defense, dm = _update_motion(
        params, trace, bootstrap[n + 1 : 2 * n + 1], config, "defense"
    )
    keeper, km = _update_motion(params, trace, bootstrap[2 * n + 1 :], config, "keeper")
    updated = DefenseParameters(*joint, *defense, *keeper)
    metrics = {**metrics, **dm, **km}
    metrics.update(
        actor_delta_l2=jnp.sqrt(
            metrics["actor_delta_l2"] ** 2
            + dm["defense_actor_delta_l2"] ** 2
            + km["keeper_actor_delta_l2"] ** 2
        ),
        critic_delta_l2=jnp.sqrt(
            metrics["critic_delta_l2"] ** 2
            + dm["defense_critic_delta_l2"] ** 2
            + km["keeper_critic_delta_l2"] ** 2
        ),
        parameter_delta_l2=jnp.sqrt(
            sum(jnp.sum((a - b) ** 2) for a, b in zip(updated, params, strict=True))
        ),
    )
    return updated, metrics


def _schema_fields():
    return {
        **_joint_schema_fields(),
        "schema": CHECKPOINT_SCHEMA,
        "motion_feature_names": list(MOTION_FEATURE_NAMES),
        "defense_action_names": list(DEFENSE_ACTION_NAMES),
        "keeper_action_names": list(KEEPER_ACTION_NAMES),
        "defense_prior": list(DEFENSE_PRIOR),
        "keeper_prior": list(KEEPER_PRIOR),
        "motion_actor_schema": "native-prior-tanh2-movement/1",
        "motion_critic_schema": "observed51-native-move-zeroed/1",
        "defense_preservation": "native-out-of-possession-before-both-overlays/1",
    }


def _arrays(params):
    if type(params) is not DefenseParameters:
        raise TypeError("defense checkpoint requires DefenseParameters")
    result = _joint_arrays(JointParameters(*params[:8]))
    shapes = ((MOTION_FEATURE_COUNT, 5), (5,), (MOTION_FEATURE_COUNT,), ()) * 2
    for name, x, shape in zip(
        DefenseParameters._fields[8:], params[8:], shapes, strict=True
    ):
        x = np.asarray(x)
        if x.shape != shape or x.dtype != np.float32 or not np.all(np.isfinite(x)):
            raise ValueError(f"invalid defense parameter {name}")
        result[name] = x
    return result


def save_defense_checkpoint(path, params, *, tactic, config, metadata=None):
    if not isinstance(config, DefenseA2CConfig):
        raise TypeError("defense checkpoint requires defense configuration")
    arrays = _arrays(params)
    receipt = dict(metadata or {})
    for key, value in {
        **_schema_fields(),
        **tactic_checkpoint_metadata(tactic),
    }.items():
        if key in receipt and receipt[key] != value:
            raise ValueError("conflicting defense checkpoint schema")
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


def load_defense_checkpoint(path, *, tactic):
    with np.load(Path(path), allow_pickle=False) as archive:
        if set(archive.files) != {*DefenseParameters._fields, "metadata_json"}:
            raise ValueError("invalid defense checkpoint fields")
        encoded = archive["metadata_json"]
        if encoded.shape != () or encoded.dtype.kind != "U":
            raise ValueError("defense metadata must be scalar Unicode JSON")
        metadata = json.loads(str(encoded))
        if not isinstance(metadata, dict) or any(
            metadata.get(k) != v for k, v in _schema_fields().items()
        ):
            raise ValueError("defense checkpoint schema mismatch")
        validate_tactic_checkpoint_metadata(metadata, tactic)
        config = DefenseA2CConfig(**metadata["hyperparameters"])
        params = DefenseParameters(
            *(archive[n].copy() for n in DefenseParameters._fields)
        )
        _arrays(params)
    return DefenseParameters(*(jnp.asarray(x) for x in params)), config, metadata
