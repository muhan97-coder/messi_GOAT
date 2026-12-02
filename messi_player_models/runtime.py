"""Prepare an isolated, reproducible native runtime from the public MESSI git tree."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def manifest():
    return json.loads((PACKAGE / "native_runtime.json").read_text(encoding="utf-8"))


def verify_runtime(directory):
    root = Path(directory).resolve()
    for name, expected in manifest()["files"].items():
        path = root / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                f"Missing or changed runtime file: {name}. Prepare a fresh runtime."
            )
    return root


def prepare(upstream, output):
    source = Path(upstream).resolve()
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new runtime directory: {output}")
    config = manifest()
    revision = config["revision"]
    subprocess.run(
        ["git", "-C", str(source), "cat-file", "-e", f"{revision}^{{commit}}"],
        check=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        build = Path(work) / "runtime"
        for name, expected in config["files"].items():
            overlay = PACKAGE / "native_overlay" / name
            data = (
                overlay.read_bytes()
                if overlay.is_file()
                else subprocess.check_output(
                    ["git", "-C", str(source), "show", f"{revision}:{name}"]
                )
            )
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Native source digest differs for {name}")
            dest = build / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        for name in ("LICENSE", "NOTICE"):
            (build / name).write_bytes((PACKAGE / "native_overlay" / name).read_bytes())
        os.rename(build, output)
    return output.resolve()
