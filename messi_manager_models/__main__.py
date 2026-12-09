"""Run one of the bundled actors on a recorded or user-supplied feature vector."""

import argparse
import json

from .inference import GOALS, PACKAGE, load_actor, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    manifest = json.loads((PACKAGE / "models" / "manifest.json").read_text())
    parser.add_argument("model", choices=list(manifest["models"]))
    parser.add_argument(
        "--features", help="JSON array of 32 normalized public features"
    )
    args = parser.parse_args()
    if args.features is None:
        rows = json.loads((PACKAGE / "results" / "native_examples.json").read_text())
        example_model = manifest["models"][args.model].get("example_model", args.model)
        x = next(r["features"] for r in rows if r["model"] == example_model)
    else:
        x = json.loads(args.features)
        if (
            not isinstance(x, list)
            or len(x) != 32
            or any(isinstance(e, list) for e in x)
        ):
            parser.error("--features requires a single 32-value vector")
    print(
        json.dumps(
            dict(zip(GOALS, predict(load_actor(args.model), x).tolist())), indent=2
        )
    )


if __name__ == "__main__":
    main()
