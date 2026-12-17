#!/usr/bin/env python3
"""Evaluate a held-out fold after fresh refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adarelate.evaluation import evaluate_outer


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-run", required=True, type=Path)
    parser.add_argument("--outer-split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=384)
    args = parser.parse_args()
    print(json.dumps(evaluate_outer(
        args.refit_run, args.outer_split, args.output,
        args.device, args.batch_size,
    ), indent=2))


def main() -> None:
    try:
        run()
    except (FileNotFoundError, KeyError, PermissionError, ValueError) as error:
        raise SystemExit(f"ERROR: {error}") from None


if __name__ == "__main__":
    main()
