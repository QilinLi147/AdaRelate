#!/usr/bin/env python3
"""Split one subject into development and held-out archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adarelate.data import (
    CACHE_SPECS,
    prepare_development_archive,
    prepare_outer_archive,
)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(CACHE_SPECS))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--subject", type=int, default=0)
    parser.add_argument("--outer-fold", type=int, default=0)
    args = parser.parse_args()
    spec = CACHE_SPECS[args.dataset]
    if not 0 <= args.subject < spec["subjects"]:
        raise ValueError("subject is outside the dataset contract")
    fold_count = 4 if args.dataset == "mped" else 1
    if not 0 <= args.outer_fold < fold_count:
        raise ValueError("outer fold is outside the dataset contract")
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_subject{args.subject:02d}_fold{args.outer_fold:02d}"
    development = args.output / f"{stem}_development.npz"
    private_outer = args.output / f"{stem}_private_outer.npz"
    prepare_development_archive(
        args.dataset, args.subject, args.outer_fold, development, args.source
    )
    prepare_outer_archive(
        args.dataset, args.subject, args.outer_fold, private_outer, args.source
    )
    print(json.dumps({
        "status": "pass",
        "development_archive": str(development),
        "private_outer_archive": str(private_outer),
    }, indent=2))


def main() -> None:
    try:
        run()
    except (FileNotFoundError, KeyError, PermissionError, ValueError) as error:
        raise SystemExit(f"ERROR: {error}") from None


if __name__ == "__main__":
    main()
