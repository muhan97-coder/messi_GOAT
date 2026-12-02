# Player policy evaluation

## Policies registered as opponents

The native registration table has eight slots. The identical Alonso, inverted, and central-pivot historical actors occupy both ratio slots for each tactic. The two positional 4-3-3 slots contain different models. All five incumbents came from shared historical training. Their slot identifies where they served as the incumbent. The separate challenger table below records policies actually trained with the named ratio.

The following are the player-side results when each fixed actor was the opposing team in the published G3 and G4 manager screenings. Each cell covers eight full matches, four in each team slot, on that manager’s own seeds. A win is worth three points and a draw is worth one. Differences between columns include different seed sets and manager policies.

| Player policy | Slot(s) | vs G3: W-D-L | GF-GA | Pts/24 | vs G4: W-D-L | GF-GA | Pts/24 |
|---|---|---:|---:|---:|---:|---:|---:|
| Alonso 3-4-2-1 | 1:2, 1:3 | 1-1-6 | 11-22 | 4 | 1-2-5 | 2-17 | 5 |
| Inverted 4-2-3-1 | 1:2, 1:3 | 1-3-4 | 11-17 | 6 | 2-1-5 | 7-15 | 7 |
| Positional 4-3-3 anchor | 1:2 | 1-4-3 | 9-18 | 7 | 1-3-4 | 9-12 | 6 |
| Positional 4-3-3 confirmed | 1:3 | 1-2-5 | 7-17 | 5 | 3-2-3 | 6-10 | 11 |
| Central pivot 4-2-3-1 | 1:2, 1:3 | 2-2-4 | 15-25 | 8 | 2-1-5 | 11-20 | 7 |

Trial 6 promoted the 1:3 positional 4-3-3 incumbent from a shared historical shortlist. In its 16-match screen it earned 38/48 (12-2-2, 39 GF / 19 GA); the previous incumbent earned 23/48. In 32 fresh confirmation matches it earned 72/96 (23-3-6, 75 GF / 37 GA); the previous incumbent earned 44/96 (55 GF / 52 GA). The paired one-sided sign-flip probability was 0.01199.

## Reward-ratio-trained candidates

For each tactic and ratio, we considered all completed selection trials through trial 18 whose candidate origin records that same training ratio. We selected the highest 16-game screening points in each slot, breaking ties by earliest trial. Ranking uses the screen, so its scores have selection bias. All eight are trained challengers. Seven use the 28-array transition-defense variant; the 1:3 positional 4-3-3 uses the 24-array generation-3 attack checkpoint. These evaluations froze both sides and recorded zero optimizer updates.

| Tactic | Ratio | Trial | Screen W-D-L | GF-GA | Points /48 | Incumbent /48 | Fresh W-D-L | GF-GA | Points /96 | Incumbent /96 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Alonso 3-4-2-1 | 1:2 | 1 | 5-6-5 | 29-29 | 21 | 11 | 5-7-20 | 41-68 | 22 | 38 |
| Alonso 3-4-2-1 | 1:3 | 10 | 2-5-9 | 19-34 | 11 | 11 | — | — | — | — |
| Inverted 4-2-3-1 | 1:2 | 11 | 6-6-4 | 29-25 | 24 | 22 | 11-4-17 | 41-49 | 37 | 48 |
| Inverted 4-2-3-1 | 1:3 | 4 | 6-4-6 | 26-26 | 22 | 22 | — | — | — | — |
| Positional 4-3-3 | 1:2 | 5 | 5-5-6 | 23-23 | 20 | 23 | — | — | — | — |
| Positional 4-3-3 | 1:3 | 14 | 8-4-4 | 31-19 | 28 | 38 | — | — | — | — |
| Central pivot 4-2-3-1 | 1:2 | 15 | 5-7-4 | 30-28 | 22 | 13 | 10-8-14 | 52-60 | 38 | 32 |
| Central pivot 4-2-3-1 | 1:3 | 16 | 8-2-6 | 30-25 | 26 | 13 | 11-7-14 | 60-66 | 40 | 49 |

Each screening arm covers 16 conditions across four opponent tactics. Confirmation reuses the opponent design and switches to 32 fresh conditions. Within a pair both arms face the same opponent, seed, team side and kickoff. A dash indicates that screening ended the trial. No ratio-trained challenger listed above replaced its incumbent. The 1:2 central-pivot challenger beat its incumbent 38–32 on fresh points and met the goal constraints, but its one-sided paired sign-flip probability (0.31777) exceeded the 0.05 promotion criterion.

## Data files

- [All completed trial decisions](completed_trials.csv) give the complete pool of 18 trials used to pick the eight ratio-trained models, including shared historical candidates and the recorded source decision hashes.
- [Player selection fixtures](player_selection_games.csv) give 608 completed per-arm games from the eight selected trials and the successful historical 4-3-3 trial. Goals, team and points are from the model playing each arm. Compare stages within a trial by condition or seed. Original fixture and match-result SHA-256 hashes identify the archived evidence.
- [Player results against G3 and G4](opponents_vs_managers.csv) give all 80 corresponding player-side results. The same matches also appear from the manager perspective in the manager screening table.
- [Summary](summary.json) contains per-model wins, draws, losses, goals and points. For selection trials it also records the original attack-retention, goals-against and points checks and any fresh probability criterion.

Run `python messi_player_models/results/verify.py` from the repository root to recompute the published scores, candidate selection and paired-condition checks from the CSVs. The verifier uses only the Python standard library.
