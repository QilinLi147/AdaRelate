"""Evaluate a refitted model on its held-out fold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .model import AdaRelate
from .training import _add_causal_metrics, atomic_json, evaluate_model


def _outer_loader(
    path: Path, mean: np.ndarray, std: np.ndarray, batch_size: int,
) -> tuple[DataLoader, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata.get("scope") != "formal-outer-test":
            raise PermissionError("outer evaluator requires a formal-outer-test archive")
        x = (archive["x"].astype(np.float32) - mean) / std
        arrays = [
            torch.from_numpy(x),
            torch.from_numpy(archive["y"].astype(np.int64)),
            torch.from_numpy(archive["original_index"].astype(np.int64)),
            torch.from_numpy(archive["session"].astype(np.int64)),
            torch.from_numpy(archive["trial"].astype(np.int64)),
        ]
    return DataLoader(
        TensorDataset(*arrays), batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=False,
    ), metadata


def evaluate_outer(
    refit_run: Path,
    outer_archive: Path,
    output: Path,
    device_name: str,
    batch_size: int = 384,
) -> dict[str, Any]:
    refit_run = Path(refit_run)
    outer_archive = Path(outer_archive)
    output = Path(output)
    checkpoint_path = refit_run / "checkpoint.pt"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    with np.load(refit_run / "normalization.npz", allow_pickle=False) as normalisation:
        mean, std = normalisation["mean"], normalisation["std"]
    loader, outer_meta = _outer_loader(outer_archive, mean, std, batch_size)
    for key in ("dataset", "subject_zero_based", "outer_fold"):
        if outer_meta.get(key) != meta.get(key):
            raise ValueError(f"refit/outer {key} mismatch")
    device = torch.device(device_name)
    model = AdaRelate(
        classes=int(meta["classes"]), width=int(meta["width"]),
        max_actions=int(meta["max_actions"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    variant = str(meta["variant"])
    views = {
        "exact_k6": (variant, int(meta["max_actions"]), int(meta["max_actions"])),
        "adaptive": (variant, None, 2),
        "overview": ("overview", 0, 0),
    }
    metrics = {}
    for name, (view_variant, budget, minimum) in views.items():
        values, payload = evaluate_model(
            model, loader, device, variant=view_variant,
            exact_budget=budget, minimum_actions=minimum,
            include_trajectory=True,
        )
        values, payload = _add_causal_metrics(values, payload, str(meta["dataset"]))
        metrics[name] = values
        np.savez_compressed(output / f"outer_{name}.npz", **payload)
    report = {
        "scope": "exploratory-reused-outer",
        "dataset": meta["dataset"],
        "subject_zero_based": meta["subject_zero_based"],
        "outer_fold": meta["outer_fold"],
        "variant": variant,
        "seed": meta["seed"],
        "metrics": metrics,
    }
    atomic_json(output / "result.json", report)
    return report
