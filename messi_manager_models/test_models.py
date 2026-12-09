"""Release checks runnable from the parent directory with python -m unittest."""

import csv
import json
import unittest
from collections import Counter

import numpy as np

from .features import FEATURE_NAMES
from .inference import PACKAGE, load_actor, predict
from .movement import adjust_moves


class ModelTests(unittest.TestCase):
    def test_recorded_output(self):
        examples = json.loads(
            (PACKAGE / "results" / "native_examples.json").read_text()
        )
        manifest = json.loads((PACKAGE / "models" / "manifest.json").read_text())
        self.assertEqual(list(FEATURE_NAMES), manifest["feature_names"])
        learned = {
            name for name, info in manifest["models"].items() if "screen" in info
        }
        self.assertEqual({r["model"] for r in examples}, learned)
        for model in learned:
            actor = load_actor(model)
            rows = [r for r in examples if r["model"] == model]
            self.assertEqual({r["controlled_team"] for r in rows}, {0, 1})
            self.assertTrue(any(r["start_tick"] > 0 for r in rows))
            np.testing.assert_allclose(
                predict(actor, [r["features"] for r in rows]),
                [r["goals"] for r in rows],
                rtol=0,
                atol=5e-8,
            )
            with self.assertRaises(ValueError):
                predict(actor, np.full(32, np.nan))
            with self.assertRaises(ValueError):
                predict(actor, np.zeros(31))

    def test_fixed_models_on_single_and_batched_observations(self):
        manifest = json.loads((PACKAGE / "models" / "manifest.json").read_text())
        features = np.random.default_rng(24).uniform(-2, 2, (11, 32))
        for model, strength in (("pmpp_half", 0.5), ("pmpp_max", 1.0)):
            with self.subTest(model=model):
                info = manifest["models"][model]
                expected = strength * np.array([1, -1, 1, 1], dtype=np.float64)
                self.assertEqual(info["fixed_goals"], expected.tolist())
                self.assertIn(info["example_model"], manifest["models"])
                actor = load_actor(model)
                np.testing.assert_array_equal(actor["actor_w"], np.zeros((16, 4)))
                for x in (features[0], features, features[:0]):
                    actual = predict(actor, x)
                    target = np.broadcast_to(expected, x.shape[:-1] + (4,))
                    # Float32 is the native movement controller's instruction dtype.
                    np.testing.assert_array_equal(actual.astype(np.float32), target)
                    if strength == 1.0:
                        np.testing.assert_array_equal(actual, target)
                    else:
                        np.testing.assert_allclose(actual, target, atol=1e-15, rtol=0)

    def _tally_games(self, games):
        self.assertEqual(len(games), 40)
        self.assertEqual(len({r["seed"] for r in games}), 40)
        results = Counter()
        for row in games:
            gf, ga = int(row["score_for"]), int(row["score_against"])
            points = 3 if gf > ga else int(gf == ga)
            self.assertEqual(int(row["points"]), points)
            results[points] += 1
        return {
            "matches": len(games),
            "wins": results[3],
            "draws": results[1],
            "losses": results[0],
            "points": 3 * results[3] + results[1],
            "goals_for": sum(int(row["score_for"]) for row in games),
            "goals_against": sum(int(row["score_against"]) for row in games),
        }

    def test_published_scores(self):
        manifest = json.loads((PACKAGE / "models" / "manifest.json").read_text())
        fields = {
            "screening": {
                "evaluate": "screen",
                "zero": "zero_points",
                "rule": "rule_points",
            },
            "confirmation": {
                "evaluate": "confirmation",
                "reference": "reference_points",
            },
        }
        for stage, arms in fields.items():
            with (PACKAGE / "results" / f"{stage}.csv").open() as f:
                rows = list(csv.DictReader(f))
            models = {
                name: info
                for name, info in manifest["models"].items()
                if (stage == "screening" and "screen" in info) or info.get("promoted")
            }
            self.assertEqual({r["model"] for r in rows}, set(models))
            self.assertEqual({r["mode"] for r in rows}, set(arms))
            for model, info in models.items():
                model_rows = [r for r in rows if r["model"] == model]
                for mode, field in arms.items():
                    with self.subTest(stage=stage, model=model, mode=mode):
                        games = [r for r in model_rows if r["mode"] == mode]
                        score = self._tally_games(games)
                        self.assertEqual(
                            info[field],
                            score if mode == "evaluate" else score["points"],
                        )
                by_condition = {
                    (
                        r["condition"],
                        r["seed"],
                        r["controlled_team"],
                        r["kickoff_team"],
                        r["opponent_id"],
                        r["opponent_tactic"],
                    )
                    for r in model_rows
                }
                self.assertEqual(len(by_condition), 40)

    def test_movement_keeps_protected_players_and_caps_eligible_delta(self):
        anchors = np.array([[24, 10], [15, 5], [35, -5]], dtype=np.float32)
        baseline = np.zeros((3, 2), dtype=np.float32)
        eligible = np.array([True, False, True])
        forwards = np.array([True, False, False])
        balls = np.zeros_like(anchors)
        actual = adjust_moves(
            [0, 0, 0, 1], baseline, anchors, anchors, balls, eligible, forwards
        )
        self.assertLess(actual[0, 0], 0)
        self.assertLess(actual[0, 1], 0)
        self.assertLessEqual(np.linalg.norm(actual[0]), 0.200001)
        np.testing.assert_array_equal(actual[1:], baseline[1:])
        neutral = adjust_moves(
            [0, 0, 0, 0], baseline, anchors, anchors, balls, eligible, forwards
        )
        np.testing.assert_array_equal(neutral, baseline)
