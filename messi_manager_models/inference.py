"""Deterministic inference for the G3 and G4 spatial managers (NumPy only)."""

import hashlib
import json
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent
GOALS = ("line_height", "width", "ball_side_pressure", "forward_retreat")


def load_actor(name):
    """Load a bundled actor by name and check its published artifact digest."""
    manifest = json.loads((PACKAGE / "models" / "manifest.json").read_text())
    if name not in manifest["models"]:
        raise ValueError(
            f"Unknown model {name!r}. Available: {', '.join(manifest['models'])}"
        )
    info = manifest["models"][name]
    path = PACKAGE / "models" / info["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["export_sha256"]:
        raise ValueError(f"Wrong SHA-256 for {name}")
    shapes = {
        "hidden_w": (32, 16),
        "hidden_b": (16,),
        "actor_w": (16, 4),
        "actor_b": (4,),
    }
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(shapes):
            raise ValueError("Unexpected parameters")
        weights = {key: data[key] for key in shapes}
    for key, shape in shapes.items():
        array = weights[key]
        if (
            array.shape != shape
            or array.dtype != np.float64
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid {key}")
    return weights


def predict(actor, features):
    """Return bounded manager goals for one native observation or a batch."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != 32 or not np.isfinite(x).all():
        raise ValueError("Expected 32 finite features per observation")
    if (np.abs(x) > 2).any():
        raise ValueError("Expected native features clipped to [-2, 2]")
    hidden = np.tanh(x @ actor["hidden_w"] + actor["hidden_b"])
    return np.tanh(hidden @ actor["actor_w"] + actor["actor_b"])
