#!/usr/bin/env python3
"""Select the training duration on a development split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from adarelate.data import DevelopmentArchive
from adarelate.training import train_run


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", default="adaptive")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    archive = DevelopmentArchive(args.archive)
    if config.get("dataset") != archive.metadata.get("dataset"):
        raise ValueError("configuration/archive dataset mismatch")
    result = train_run(
        archive_path=args.archive,
        output=args.output,
        variant=args.variant,
        seed=args.seed,
        device_name=args.device,
        epochs=int(config["training"]["epochs"]),
        warmup_epochs=int(config["training"]["warmup_epochs"]),
        patience=int(config["training"]["patience"]),
        batch_size=int(config["training"]["batch_size"]),
        learning_rate=float(config["training"]["learning_rate"]),
        width=int(config["model"]["width"]),
        max_actions=int(config["model"]["max_actions"]),
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    try:
        run()
    except (FileNotFoundError, KeyError, PermissionError, ValueError) as error:
        raise SystemExit(f"ERROR: {error}") from None


if __name__ == "__main__":
    main()
