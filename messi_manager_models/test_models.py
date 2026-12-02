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
        for model in ("g3", "g4"):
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

    def test_published_scores(self):
        manifest = json.loads((PACKAGE / "models" / "manifest.json").read_text())
        with (PACKAGE / "results" / "screening.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 240)
        for model, scores in manifest["models"].items():
            subset = [r for r in rows if r["model"] == model]
            for mode in ("evaluate", "zero", "rule"):
                games = [r for r in subset if r["mode"] == mode]
                self.assertEqual(len(games), 40)
                self.assertEqual(len({r["seed"] for r in games}), 40)
                points = Counter()
                for row in games:
                    gf, ga = int(row["score_for"]), int(row["score_against"])
                    points[3 if gf > ga else 1 if gf == ga else 0] += 1
                    self.assertEqual(
                        int(row["points"]), 3 if gf > ga else int(gf == ga)
                    )
                earned = points[3] * 3 + points[1]
                if mode == "evaluate":
                    s = scores["screen"]
                    self.assertEqual(
                        (points[3], points[1], points[0]),
                        (s["wins"], s["draws"], s["losses"]),
                    )
                    self.assertEqual(earned, s["points"])
                    for col, key in (
                        ("score_for", "goals_for"),
                        ("score_against", "goals_against"),
                    ):
                        self.assertEqual(sum(int(row[col]) for row in games), s[key])
                else:
                    self.assertEqual(earned, scores[f"{mode}_points"])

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
