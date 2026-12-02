"""Prepare a verified native runtime from a local clone of public MESSI."""

import argparse
from pathlib import Path

from .runtime import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(prepare(args.upstream, args.output))


if __name__ == "__main__":
    main()
