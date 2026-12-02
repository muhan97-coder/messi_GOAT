"""Verify published player tables and slot selection using the Python standard library."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGEST = re.compile(r"[a-f0-9]{64}")


def read_rows(name):
    with (HERE / name).open() as file:
        return list(csv.DictReader(file))


def require(check, message):
    if not check:
        raise ValueError(message)


def summarize(rows):
    scores = [(int(row["goals_for"]), int(row["goals_against"])) for row in rows]
    points = [3 if own > other else int(own == other) for own, other in scores]
    require(all(min(score) >= 0 for score in scores), "Negative goal count")
    require(points == [int(row["points"]) for row in rows], "Per-match points differ")
    return {
        "games": len(rows),
        "wins": points.count(3),
        "draws": points.count(1),
        "losses": points.count(0),
        "goals_for": sum(s[0] for s in scores),
        "goals_against": sum(s[1] for s in scores),
        "points": sum(points),
    }


def verify():
    manifest = json.loads((HERE.parent / "models" / "manifest.json").read_text())
    summary = json.loads((HERE / "summary.json").read_text())
    trials = read_rows("completed_trials.csv")
    games = read_rows("player_selection_games.csv")
    managers = read_rows("opponents_vs_managers.csv")
    require(
        len(trials) == manifest["last_complete_selection_trial"],
        "Incomplete trial list",
    )
    require(len(games) == 608 and len(managers) == 80, "Unexpected fixture count")
    for row in games + managers:
        require(
            all(
                DIGEST.fullmatch(row[k])
                for k in ("source_result_sha256", "source_fixture_sha256")
            ),
            "Invalid archive hash",
        )
    for slot, model in manifest["trained_slots"].items():
        ratio = slot.split("-")[0].removeprefix("ratio")
        eligible = [
            r for r in trials if r["slot"] == slot and r["trained_ratio"] == ratio
        ]
        winner = min(
            eligible, key=lambda r: (-int(r["screen_points"]), int(r["trial"]))
        )
        require(winner["exported_as"] == model, f"Wrong challenger for {slot}")
        require(
            winner["checkpoint_sha256"]
            == manifest["models"][model]["source_checkpoint_sha256"],
            "Wrong model hash",
        )
    for model, spec in summary.items():
        for manager, expected in spec.get("opponent_vs_manager", {}).items():
            group = [
                r
                for r in managers
                if r["model"] == model and r["opposing_manager"] == manager
            ]
            require(
                len(group) == 8 and len({r["seed"] for r in group}) == 8,
                "Missing or duplicate fixture",
            )
            require(summarize(group) == expected, "Results versus manager differ")
        info = spec.get("selection")
        if info is None:
            continue
        rows = [r for r in games if int(r["trial"]) == info["trial"]]
        require(rows, "Trial has no games")
        for stage in ("screen", "confirm"):
            group = [r for r in rows if r["stage"] == stage]
            if stage not in info:
                require(not group, "Unexpected stage")
                continue
            target = 16 if stage == "screen" else 32
            pairs = defaultdict(list)
            for r in group:
                pairs[int(r["condition"])].append(
                    (
                        r["arm"],
                        r["seed"],
                        r["player_team"],
                        r["kickoff_team"],
                        r["opponent_tactic"],
                    )
                )
            require(set(pairs) == set(range(1, target + 1)), "Missing condition")
            for pair in pairs.values():
                require(
                    len(pair) == 2
                    and {p[0] for p in pair} == {"incumbent", "challenger"}
                    and pair[0][1:] == pair[1][1:],
                    "Unmatched fixture",
                )
            for arm in ("incumbent", "challenger"):
                arm_rows = [r for r in group if r["arm"] == arm]
                require(summarize(arm_rows) == info[stage][arm], "Arm summary differs")


if __name__ == "__main__":
    verify()
    print(
        "Verified five incumbents, eight ratio-owned challengers and 688 match results."
    )
