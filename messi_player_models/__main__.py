"""List portable player checkpoints or run a native opening-frame policy decision."""

import argparse
import json
import os
from pathlib import Path

from . import activate_runtime, catalog, load_player, resolve_model


def example(model, group, runtime, team, seed):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "0")
    activate_runtime(runtime)
    import jax
    import numpy as np
    from footballworld import FootballWorld, RosterSampling
    from footballworld.policies.leverkusen_roster import make_role_balanced_rosters

    name, spec = resolve_model(model, group)
    env = FootballWorld(roster_sampling=RosterSampling(enabled=False))
    roster_inputs = make_role_balanced_rosters(
        "balanced", controlled_team=team, tactic=spec["tactic"]
    )
    key = jax.random.PRNGKey(seed)
    reset = env.reset(*roster_inputs, kickoff_team=0, key=key)
    observations = env.observe_all_si(reset.rollout)
    roster = env.roster_metadata_si(reset.rollout)
    player = load_player(name, env, team=team)
    state = player.initialize(observations, roster)
    outcome = jax.jit(player.step)(observations, roster, state, key)
    action = jax.device_get(outcome.action)
    own = np.asarray(roster.team_id) == team
    return {
        "model": name,
        "tactic": player.tactic,
        "format": spec["format"],
        "team": team,
        "seed": seed,
        "team_actions": {
            k: np.asarray(getattr(action, k))[own].tolist() for k in action._fields
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="Model ID or ratio/tactic slot")
    parser.add_argument("--runtime", type=Path, help="Directory from prepare_runtime")
    parser.add_argument("--group", choices=("slots", "trained_slots"), default="slots")
    parser.add_argument("--team", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.model is None:
        data = catalog()
        for slot in sorted(data["slots"]):
            print(
                f"{slot}: incumbent={data['slots'][slot]}, trained={data['trained_slots'][slot]}"
            )
    else:
        if args.runtime is None:
            parser.error("--runtime is required for a native policy decision")
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must fit uint32")
        print(
            json.dumps(
                example(args.model, args.group, args.runtime, args.team, args.seed),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
