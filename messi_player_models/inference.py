"""Load a complete frozen player policy and act on native team observations."""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .runtime import PACKAGE, verify_runtime


def activate_runtime(directory):
    """Use the prepared engine in this process, before importing footballworld or tools."""
    root = verify_runtime(directory)
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in {"footballworld", "tools"}:
            continue
        location = getattr(module, "__file__", None)
        if location is None or not Path(location).resolve().is_relative_to(root):
            raise RuntimeError(
                f"{name} is already loaded from another runtime. Start a fresh Python process."
            )
    paths = [str(root / "src"), str(root)]
    sys.path[:] = paths + [path for path in sys.path if path not in paths]
    return root


def catalog():
    return json.loads(
        (PACKAGE / "models" / "manifest.json").read_text(encoding="utf-8")
    )


def resolve_model(selector, group="slots"):
    """Select an explicit model ID or look up a tactic/ratio slot in a roster."""
    if group not in ("slots", "trained_slots"):
        raise ValueError("group must be 'slots' or 'trained_slots'")
    listing = catalog()
    model = listing[group].get(selector, selector)
    if model not in listing["models"]:
        raise ValueError(f"Unknown player model or slot: {selector}")
    return model, listing["models"][model]


def load_arrays(selector, group="slots"):
    """Verify the archive and all float32 parameters. Requires NumPy only."""
    name, spec = resolve_model(selector, group)
    path = PACKAGE / "models" / spec["file"]
    if path.parent != PACKAGE / "models" or path.name != name + ".npz":
        raise ValueError("Invalid player archive path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["export_sha256"]:
        raise ValueError(f"Archive digest differs for {name}")
    digests = spec["sha256_by_array"]
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != spec["policy_binding"]["parameter_count"] or set(
            archive.files
        ) != set(digests):
            raise ValueError(f"Incomplete player archive for {name}")
        arrays = {key: archive[key] for key in archive.files}
    for key, value in arrays.items():
        if (
            value.dtype != np.dtype("<f4")
            or not np.isfinite(value).all()
            or hashlib.sha256(value.tobytes(order="C")).hexdigest() != digests[key]
        ):
            raise ValueError(f"Invalid player parameter {name}/{key}")
    return arrays


@dataclass(frozen=True)
class Player:
    model: str
    tactic: str
    team: int
    native_policy: object
    params: tuple

    def initialize(self, observations, roster):
        """Start a frozen evaluation with this tactic's authored XI roles."""
        import jax.numpy as jnp
        from footballworld.policies.leverkusen import _ENGINE_ROLES
        from footballworld.policies.leverkusen_tactics import FOUR_BACK_ENGINE_ROLES

        state = self.native_policy.initialize(observations, roster)
        own = roster.team_id == self.team
        ordinal = jnp.clip(jnp.cumsum(own.astype(jnp.int32)) - 1, 0, 10)
        codes = (
            _ENGINE_ROLES if self.tactic == "alonso_3421" else FOUR_BACK_ENGINE_ROLES
        )
        roles = jnp.where(
            own, jnp.asarray(codes, jnp.int32)[ordinal], state.base_state.role
        )
        return state._replace(
            base_state=state.base_state._replace(role=roles),
            params=self.params,
            training=jnp.bool_(False),
        )

    def step(self, observations, roster, state, key):
        """Return native PlayerPolicyStep. Reuse result.state on the next frame."""
        return self.native_policy.step(observations, roster, state, key)


def load_player(selector, env, *, team=0, group="slots", runtime=None):
    if type(team) is not int or team not in (0, 1):
        raise ValueError("team must be 0 or 1")
    if runtime is not None:
        activate_runtime(runtime)
    import jax.numpy as jnp
    from footballworld.policies import RulePolicyConfig, TacticalPlan
    from footballworld.policies.leverkusen_setpiece import SetPieceA2CConfig
    from tools.messi_exploration_policy import make_exploration_policy
    from tools.messi_transition_defense_policy import (
        TransitionDefenseParameters,
        adapt_policy,
    )
    from tools.messi_transition_policy import (
        TransitionParameters,
        make_transition_policy,
    )

    name, spec = resolve_model(selector, group)
    binding = spec["policy_binding"]
    values = load_arrays(name)
    options = dict(
        controlled_team=team,
        tactic=spec["tactic"],
        config=SetPieceA2CConfig(**spec["hyperparameters"]),
        baseline_config=RulePolicyConfig(
            team_tactical_plans=(TacticalPlan.JUEGO_DE_POSICION,) * 2
        ),
        alonso_risk_arm=binding["alonso_risk_arm"],
        horizon_seconds=binding["horizon_seconds"],
        context_enabled=binding["context_enabled"],
        **binding["extensions"],
    )
    format = spec["format"]
    if format == "transition":
        policy = make_transition_policy(env, **options)
    elif format in ("exploration", "transition_defense"):
        policy = make_exploration_policy(
            env, offball_temperature=binding["offball_temperature"], **options
        )
        if format == "transition_defense":
            # The original defense factory wraps this exact exploration policy.
            policy = adapt_policy(
                policy,
                max_velocity_delta=binding["residual_max_velocity_delta"],
                latent_sigma=binding["residual_latent_sigma"],
            )
    else:
        raise ValueError(f"Unsupported player policy format: {format}")
    param_type = (
        TransitionDefenseParameters
        if format == "transition_defense"
        else TransitionParameters
    )
    if set(values) != set(param_type._fields):
        raise ValueError(f"Parameter names differ from {format} player architecture")
    params = param_type(*(jnp.asarray(values[key]) for key in param_type._fields))
    return Player(name, spec["tactic"], team, policy, params)
