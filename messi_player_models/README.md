# Frozen native player teams

Each player checkpoint drives the eleven outfield and goalkeeper slots of one team through the native MESSI player policy. The archived policy selects movement, ball and defensive actions using role, legality masks and transition memory. The goalkeeper, set-piece logic and football rules are part of the matching runtime.

The registry covers four tactical setups with 1:2 and 1:3 training reward profiles. Those numbers describe reward weighting during training. A frozen player sees match observations and retains its own state across decisions.

| Slot suffix | Tactical setup |
| --- | --- |
| `alonso_3421` | Alonso-style 3-4-2-1 |
| `inverted_4231` | Inverted 4-2-3-1 |
| `positional_433` | Positional 4-3-3 |
| `pivot_central_4231` | Central-pivot 4-2-3-1 |

Two selections are available for each slot. `slots` returns the incumbent that survived the official selection process. Five distinct incumbent checkpoints occupy the eight slots, including shared ancestors. `trained_slots` returns an actual candidate trained for that tactic and reward ratio. All eight trained candidates have distinct weights. Their checkpoint hashes, training ownership, architecture and policy settings are recorded in the [model manifest](models/manifest.json). Candidate scores, the selection procedure and the match evidence are in [results](results/).

## Run a native player

From the root of this repository, inspect the two rosters with Python and NumPy.

```sh
python -m pip install numpy
python -m messi_player_models
python -m unittest messi_player_models.test_players
```

To produce player actions, clone the public upstream engine and prepare the runtime in a new directory. The preparer reads the pinned revision from git, applies the included player-policy additions, and verifies all 156 source files by SHA-256. The original checkout can be shared with other experiments. The CPU example was tested with Python 3.12, JAX 0.11.2 and NumPy 2.5.3.

```sh
git clone --branch hw https://github.com/UoS-CIDA-Lab/MESSI.git upstream-messi
python -m pip install 'jax[cpu]==0.11.2' 'numpy==2.5.3' 'filelock>=3.13'
python -m messi_player_models.prepare_runtime --upstream upstream-messi --output .player-runtime
python -m messi_player_models ratio3-inverted_4231 --group trained_slots --runtime .player-runtime --team 1 --seed 7
```

This command executes a native opening-frame policy decision. The JSON result contains every action field for eleven players, in native roster order. Use `--group slots` to run the incumbent in the same slot. A direct model ID such as `positional_433_confirmed` works as well. The first JAX compilation can take several minutes.

## Use the player in another native rollout

Activate the prepared runtime before importing `footballworld` or `tools`. Start with a fresh interpreter if those packages were imported from another installation.

```python
from messi_player_models import activate_runtime, load_player

activate_runtime(".player-runtime")
import jax
from footballworld import FootballWorld, RosterSampling
from footballworld.policies.leverkusen_roster import make_role_balanced_rosters

team = 0
env = FootballWorld(roster_sampling=RosterSampling(enabled=False))
player = load_player("ratio2-alonso_3421", env, team=team, group="trained_slots")
rosters = make_role_balanced_rosters("balanced", controlled_team=team, tactic=player.tactic)
key = jax.random.PRNGKey(7)
reset = env.reset(*rosters, kickoff_team=0, key=key)
roster = env.roster_metadata_si(reset.rollout)
observations = env.observe_all_si(reset.rollout)
state = player.initialize(observations, roster)
act = jax.jit(player.step)
decision = act(observations, roster, state, key)
team_moves = decision.action.move[roster.team_id == team]
state = decision.state
```

`step` returns a native `PlayerPolicyStep` over the joint roster. Use the rows matching `roster.team_id == team` for this team. Supply the other team's rows from its own policy, and retain each policy's recurrent state across frames. Native substitutions and formation changes also require the match runner's management updates. The command above exercises the player layer for one decision; it does not apply a manager or run a full match.

## Architecture and provenance

The exploration and transition formats retain 24 float32 actor and critic arrays. The defensive-residual format adds four arrays and uses the deterministic residual mean at evaluation. The loader restores each named parameter and its training hyperparameters, the ten-second causal context, risk arm B and the five recorded tactical extensions. The preparation manifest pins the corresponding native source. The public exports omit optimizer state and local filesystem paths.

The player additions and modified native policy modules in `native_overlay/` are supplied under [Apache License 2.0](native_overlay/LICENSE), with the [upstream notice](native_overlay/NOTICE). The upstream simulation is [UoS-CIDA-Lab/MESSI](https://github.com/UoS-CIDA-Lab/MESSI/tree/4cefc56ef5ec9a5aaa95da7b33f0a4057185f605). The model exports and loader use the repository's [MIT license](../LICENSE).
