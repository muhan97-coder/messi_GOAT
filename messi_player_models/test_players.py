"""Exercise the public player releases from their numeric exports."""

import os
import unittest

import numpy as np

from . import catalog, load_arrays, resolve_model


class PublishedPlayers(unittest.TestCase):
    def test_each_ratio_has_all_four_player_tactics(self):
        data = catalog()
        tactics = {
            "alonso_3421",
            "inverted_4231",
            "positional_433",
            "pivot_central_4231",
        }
        for ratio in (2, 3):
            for tactic in tactics:
                slot = f"ratio{ratio}-{tactic}"
                _, incumbent = resolve_model(slot)
                alias, trained = resolve_model(slot, "trained_slots")
                self.assertEqual(incumbent["tactic"], tactic)
                self.assertEqual(trained["tactic"], tactic)
                self.assertEqual(trained["trained_ratio"], ratio)
                self.assertEqual(alias, data["trained_slots"][slot])
        self.assertEqual(len(set(data["slots"].values())), 5)
        self.assertEqual(len(set(data["trained_slots"].values())), 8)

    def test_complete_numeric_parameters_and_native_bindings(self):
        data = catalog()
        for alias, spec in data["models"].items():
            with self.subTest(alias=alias):
                arrays = load_arrays(alias)
                residual = spec["format"] == "transition_defense"
                self.assertEqual(len(arrays), 28 if residual else 24)
                self.assertTrue(
                    all(value.dtype == np.float32 for value in arrays.values())
                )
                self.assertEqual(set(arrays), set(spec["sha256_by_array"]))
                binding = spec["policy_binding"]
                self.assertFalse(binding["training"])
                self.assertEqual(binding["alonso_risk_arm"], "B")
                self.assertTrue(binding["context_enabled"])
                self.assertEqual(binding["horizon_seconds"], 10)
                self.assertTrue(all(binding["extensions"].values()))
                if residual:
                    self.assertEqual(binding["residual_max_velocity_delta"], 0.1)

    def test_unknown_slot_and_group(self):
        with self.assertRaises(ValueError):
            resolve_model("unlisted_model")
        with self.assertRaises(ValueError):
            resolve_model("alonso_3421", "unknown_group")

    @unittest.skipUnless(
        os.environ.get("MESSI_PLAYER_RUNTIME"),
        "Set MESSI_PLAYER_RUNTIME to a prepared native engine",
    )
    def test_native_opening_actions(self):
        from .__main__ import example

        result = example(
            "ratio2-alonso_3421",
            "trained_slots",
            os.environ["MESSI_PLAYER_RUNTIME"],
            1,
            7,
        )
        self.assertEqual(result["model"], "trained_ratio2_alonso_3421")
        self.assertEqual(result["format"], "transition_defense")
        self.assertEqual(np.asarray(result["team_actions"]["move"]).shape, (11, 2))
        self.assertTrue(
            all(
                np.isfinite(np.asarray(values)).all()
                for values in result["team_actions"].values()
            )
        )


if __name__ == "__main__":
    unittest.main()
