"""Fresh same-seed refit without selection-weight loading or outer access."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .data import DevelopmentArchive
from .model import AdaRelate, adaptive_objective
from .training import (
    PROTOCOL_PARAMETERS,
    atomic_json,
    class_weight_contract,
    fit_region_anchor,
    fit_stable_anchor,
    set_reproducible,
    training_stage_label,
    variant_training_options,
    write_csv,
)


def _refit_loader(
    archive: DevelopmentArchive, batch_size: int, seed: int,
) -> tuple[DataLoader, np.ndarray, np.ndarray]:
    mean, std = archive.refit_normalisation()
    normalized = (archive.x - mean) / std
    dataset = TensorDataset(torch.from_numpy(normalized), torch.from_numpy(archive.y))
    generator = torch.Generator().manual_seed(seed)
    name = str(archive.metadata["dataset"])
    session_weight = float(PROTOCOL_PARAMETERS[name]["session3_weight"])
    if name in {"seed", "seediv", "seedv"} and session_weight != 1.0:
        weights = np.where(archive.session == 2, session_weight, 1.0)
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), len(archive.x),
            replacement=True, generator=generator,
        )
        loader = DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=0, pin_memory=True, drop_last=False,
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, generator=generator,
            num_workers=0, pin_memory=True, drop_last=False,
        )
    return loader, mean, std


def _anchor_proxy(archive: DevelopmentArchive) -> SimpleNamespace:
    return SimpleNamespace(
        x=archive.x,
        y=archive.y,
        session=archive.session,
        classes=archive.classes,
        metadata=archive.metadata,
        train_indices=np.arange(len(archive.x), dtype=np.int64),
    )


def fresh_refit_run(
    selection_run: Path,
    archive_path: Path,
    output: Path,
    device_name: str,
) -> dict[str, Any]:
    """Train from a new initialization using only the selected epoch/config."""
    selection_run = Path(selection_run)
    archive_path = Path(archive_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((selection_run / "config.json").read_text())
    selection = json.loads((selection_run / "result.json").read_text())
    variant = str(config["variant"])
    archive = DevelopmentArchive(archive_path)
    for key in ("dataset", "subject_zero_based", "outer_fold"):
        if archive.metadata.get(key) != config.get(key):
            raise ValueError(f"selection/refit {key} mismatch")
    selected_epoch = int(selection["best_epoch"])
    seed = int(selection["seed"])
    batch_size = int(config["batch_size"])
    learning_rate = float(config["learning_rate"])
    max_actions = int(config["max_actions"])
    width = int(config["width"])
    warmup_epochs = int(config["warmup_epochs"])
    options = variant_training_options(variant)
    set_reproducible(seed)
    loader, mean, std = _refit_loader(archive, batch_size, seed)
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = AdaRelate(classes=archive.classes, width=width, max_actions=max_actions).to(device)
    proxy = _anchor_proxy(archive)
    region_anchor = fit_region_anchor(model, proxy, mean, std, device, seed)
    stable_anchor = fit_stable_anchor(model, proxy, seed)
    counts, weight_array, ratio, balancing = class_weight_contract(archive.y, archive.classes)
    class_weights = torch.as_tensor(weight_array, dtype=torch.float32, device=device)
    contribution_parameters = (
        list(model.region_contribution.parameters())
        + list(model.stable_channel_contribution.parameters())
        + list(model.stable_relation_contribution.parameters())
    )
    contribution_ids = {id(parameter) for parameter in contribution_parameters}
    main_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in contribution_ids
    ]
    optimizer = torch.optim.AdamW([
        {"params": main_parameters, "lr": learning_rate},
        {"params": contribution_parameters, "lr": 2.0 * learning_rate},
    ], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(config["epochs"])), eta_min=0.0
    )
    history: list[dict[str, Any]] = []
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, selected_epoch + 1):
        model.train()
        warmup = epoch <= warmup_epochs
        sums: dict[str, float] = {}
        examples = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if use_bfloat16 else torch.float32,
                enabled=use_bfloat16,
            ):
                value = model(
                    x, variant=variant, stochastic=not warmup, warmup=warmup,
                    include_teacher=bool(options["include_teacher"]),
                    forced_budget=max_actions, minimum_actions=max_actions,
                )
                loss, parts = adaptive_objective(
                    value, y, class_weights=class_weights,
                    teacher_weight=float(options["teacher_weight"]),
                    distillation_weight=float(options["distillation_weight"]),
                    enable_policy=not warmup and bool(options["enable_actor_critic"]),
                    enable_static_policy=bool(options["enable_static_policy"]),
                    reward_mode=str(options["reward_mode"]),
                    prefix_safety_weight=float(options["prefix_safety_weight"]),
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite fresh-refit loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite fresh-refit gradient")
            optimizer.step()
            examples += x.shape[0]
            for key, item in parts.items():
                sums[key] = sums.get(key, 0.0) + float(item) * x.shape[0]
        scheduler.step()
        history.append({
            "epoch": epoch,
            "stage": training_stage_label(variant, warmup),
            **{key: item / max(1, examples) for key, item in sums.items()},
        })
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    checkpoint = {
        "model": state,
        "meta": {
            "schema": "adarelate_fresh_refit_checkpoint_v1",
            "scope": "fresh-refit-no-outer",
            "variant": variant,
            "seed": seed,
            "dataset": archive.metadata["dataset"],
            "subject_zero_based": int(archive.metadata["subject_zero_based"]),
            "outer_fold": int(archive.metadata["outer_fold"]),
            "classes": archive.classes,
            "width": width,
            "max_actions": max_actions,
            "selected_epoch": selected_epoch,
            "region_anchor": region_anchor,
            "stable_anchor": stable_anchor,
        },
    }
    torch.save(checkpoint, output / "checkpoint.pt")
    temporary = output / "normalization.tmp.npz"
    np.savez_compressed(temporary, mean=mean, std=std, fit_partition="train+development")
    os.replace(temporary, output / "normalization.npz")
    write_csv(output / "refit_history.csv", history)
    result = {
        "schema": "adarelate_fresh_refit_result_v1",
        "scope": "fresh-refit-no-outer",
        "variant": variant,
        "seed": seed,
        "selected_epoch": selected_epoch,
        "refit_samples": len(archive.x),
        "class_counts": counts.astype(int).tolist(),
        "class_imbalance_ratio": ratio,
        "class_balancing": balancing,
    }
    atomic_json(output / "result.json", result)
    return result
