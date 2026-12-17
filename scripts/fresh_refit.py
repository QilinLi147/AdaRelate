#!/usr/bin/env python3
"""Fresh-refit a selected configuration without loading selection weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adarelate.refit import fresh_refit_run


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-run", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(fresh_refit_run(
        args.selection_run, args.archive, args.output, args.device
    ), indent=2))


def main() -> None:
    try:
        run()
    except (FileNotFoundError, KeyError, PermissionError, ValueError) as error:
        raise SystemExit(f"ERROR: {error}") from None


if __name__ == "__main__":
    main()
