# MESSI football manager models

G3 and G4 are small, frozen manager policies trained in the native MESSI football simulator. Every five simulated seconds, one actor reads 32 features and returns four continuous instructions to the team's player policy. Pick G3 to try the highest points total in this release, or G4 to try the manager whose team conceded fewer goals in its screening run.

## Measured performance

Each row is a full 40-match screening run against the same five frozen opponent policies, eight matches per opponent, with 20 matches in each team slot. A win earns three points and a draw earns one. All three arms within a row share seeds, opponents and team slots. “Neutral” keeps the underlying player policy and sets the four manager commands to zero. “Rule” uses a hand-written manager.

| Manager | Games | W–D–L | Goals for–against | Points | Points/game | Neutral | Rule |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| **G3** | 40 | 22–12–6 | 99–53 | **78/120** | 1.950 | 78 | 65 |
| **G4** | 40 | 22–9–9 | 74–35 | **75/120** | 1.875 | 58 | 72 |

G3 tied its same-seed neutral baseline on points. G4 gained 17 over its own neutral baseline. G3 used seeds 2924002000–2924002039 and G4 used 2940001000–2940001039. The differing fixtures limit direct comparisons between generations. Both finished below the project's 81/120 checkpoint promotion threshold. A separate 40-condition fresh-seed diagnostic scored G3 at 60/120 (17–9–14, 75–65) and its neutral baseline at 44/120. These results describe native MESSI performance with the training project's fixed positional 4-3-3 player layer.

The [screening results](messi_manager_models/results/screening.csv) contain all 240 fixtures for the table, including seeds, team slots, opponent IDs, scores and hashes of the archived results. The [model manifest](messi_manager_models/models/manifest.json) records the original training checkpoint and decision SHA-256, exported actor SHA-256 and exact feature order.

## Run a model

Install NumPy in a Python 3 environment. From the directory containing `messi_manager_models`, run an actor on a recorded observation and check both exports.

```sh
python -m pip install numpy
python -m messi_manager_models g3
python -m messi_manager_models g4
python -m unittest messi_manager_models.test_models
```

Pass a JSON array of 32 normalized floats through `--features` to use a different observation. In Python, a batch of observations works too.

```python
import json

from messi_manager_models.inference import GOALS, PACKAGE, load_actor, predict

examples = json.loads((PACKAGE / "results" / "native_examples.json").read_text())
actor = load_actor("g3")
goals = predict(actor, examples[0]["features"])
print(dict(zip(GOALS, goals)))
```

Each 5,778-byte NPZ contains the four NumPy arrays for a deterministic float64 actor, with a 32-input, 16-unit tanh hidden layer and a four-unit tanh output. The release was replayed against all 90,621 recorded manager decisions from the 80 learned-arm screening matches. The maximum absolute difference per output from the original goal tapes was below `7e-18` on the release machine. The test replays 16 included examples across both team slots with a tolerance of `5e-8` for different numeric backends.

## Connect to a match

Use [the feature adapter](messi_manager_models/features.py) if your environment supplies the native MESSI public observation and roster objects. Initialize `history = None` and `elapsed_seconds = 0.0` for each match. At the start of a decision interval:

```python
from messi_manager_models.features import observe
from messi_manager_models.inference import load_actor, predict

# Set up once per match.
actor = load_actor("g4")
history = None
elapsed_seconds = 0.0

# Repeat at each macro decision, supplying the current observations and roster.
features, history = observe(
    observations, roster, controlled_team, history, elapsed_seconds
)
manager_goals = predict(actor, features).astype("float32")
```

Keep the resulting vector constant over the next 50 control ticks (5 simulated seconds at 0.1 seconds per tick). Set `elapsed_seconds` for the **next** call to the number of ticks actually advanced multiplied by the native control timestep. The native screening used a goal-aware player controller that stored these goals before collecting the next chunk. A bare simulator needs a player-side controller. The reference below applies the corresponding corrections to decoded outfield MOVE commands.

The goals are signed, individually bounded to [−1, 1], in this order:

| Index | Output | Positive direction in the training controller |
| ---: | --- | --- |
| 0 | `line_height` | Raises outfield target depth |
| 1 | `width` | Moves wide targets further from the centre |
| 2 | `ball_side_pressure` | Shifts targets toward the ball |
| 3 | `forward_retreat` | Drops the three forward roles deeper and narrows them |

[The reference movement adapter](messi_manager_models/movement.py) accepts one row per player, measured in the controlled team's attack-local frame. Pass baseline movement already decoded into a vector inside the unit disk. The native positional 4-3-3 prior uses zero-based squad ordinals 7, 9 and 10 as the forwards. Supply the current neutral formation anchors from your player policy and repeat the adapter at each control tick while holding the manager goals fixed.

```python
from messi_manager_models.movement import adjust_moves

moves = adjust_moves(manager_goals, decoded_moves, positions_m, formation_anchors_m,
                     observed_ball_positions_m, eligible_outfield_moves, forward_mask)
```

Build `eligible_outfield_moves` from your engine's rules. In the native experiment it included only valid active outfield MOVE commands on the controlled team during live play, protecting keepers, ball carriers, restart/release takers, the nearest own outfielder to the ball, planned receivers, loose-ball chasers, locked/recovering players, other protected player actions, restarts and players within 3.5 m of the ball. Encode the returned vectors using the receiving engine's movement encoding, and preserve all other action fields and all opposing commands. The adapter caps the added movement perturbation at 0.20. Direct kicks, tackles, formation selection, individual player decisions and opponents come from your player layer. Reproducing the published scores also requires the original frozen player policies, opponent weights and match fixtures.

### Native feature contract

Features use the first valid observer on the controlled team in the simulator's attack-local coordinates. Reconstruct player and ball locations and velocities by adding the observer's position or velocity to the relative observation. Team summaries use on-pitch, unsent-off outfield players. Ball possession uses all active players including keepers. Clip every final feature to [−2, 2].

| Indices | Values in order |
| --- | --- |
| 0–4 | Bias 1, score difference / 5, own score / 10, opponent score / 10, elapsed regulation ticks / 54000 |
| 5–7 | Unique own possessor, unique opponent possessor, no unique possessor |
| 8–13 | Ball x / 52.5, y / 34, vx / 20, vy / 20, height / 5, live-ball flag |
| 14–18, 19–23 | For the controlled side, then opponent: mean x / 52.5, mean y / 34, population standard deviation of y / 34, mean vx / 10, mean vy / 10 |
| 24–27 | Mean long-term stamina for each side, active outfield count / 11 for each side, in own/opponent order |
| 28–31 | Ten-second exponential moving averages of own depth, opponent depth, opponent width and ball x, using the same normalized quantities as indices 14, 19, 21 and 8 |

Initialize the four history entries from the first frame. On each subsequent decision update the previous history toward the current sample with fraction `1 − exp(−elapsed_seconds / 10)`. Carry the unrounded history between intervals. An engine with different units, coordinate conventions, timing or player control will need its own conversion and evaluation.

## License and provenance

The [MIT license](LICENSE) covers the locally trained exported actor weights, the accompanying original inference and feature code, examples, documentation, and released result tables. It permits commercial use, modification and redistribution subject to its notice requirement. The simulator was developed by Hyunwoo Park at CIDA Lab, University of Seoul and has its own Apache-2.0 license and notices. [Upstream MESSI](https://github.com/UoS-CIDA-Lab/MESSI)
