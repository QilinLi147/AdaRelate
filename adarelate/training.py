"""Development-only selection for the frozen AdaRelate configuration."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import DevelopmentArchive
from .model import AdaRelate, adaptive_objective, STOP, VARIANT_REGISTRY


PROTOCOL_PARAMETERS = {
    "seed": {
        "session3_weight": 20.0, "causal_decay": 0.96,
        "causal_rule": "exponential",
    },
    "seediv": {
        "session3_weight": 12.0, "causal_decay": 0.85,
        "causal_rule": "exponential",
    },
    "seedv": {
        "session3_weight": 40.0, "causal_decay": 0.99,
        "causal_rule": "exponential",
    },
    "mped": {
        "session3_weight": 1.0, "causal_decay": 0.97,
        "causal_rule": "cumulative_uncertainty_prior",
        "causal_class_logit_bias": (-0.25, -0.2, 0.0),
        "causal_uncertainty_power": 6.0,
    },
}


def set_reproducible(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def class_weight_contract(
    labels: np.ndarray, classes: int,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    counts = np.bincount(labels, minlength=classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("training split is missing a class")
    ratio = float(counts.max() / counts.min())
    if ratio > 1.25:
        weights = np.sqrt(counts.sum() / (classes * counts))
        weights = weights / weights.mean()
        mode = "sqrt_inverse_frequency"
    else:
        weights = np.ones(classes, dtype=np.float64)
        mode = "uniform_below_1.25_ratio"
    return counts, weights, ratio, mode


def make_loaders(
    archive: DevelopmentArchive, batch_size: int, seed: int,
) -> tuple[DataLoader, DataLoader, np.ndarray, np.ndarray]:
    mean, std = archive.normalisation()
    x = (archive.x - mean) / std
    train_indices = archive.train_indices
    development_indices = archive.validation_indices
    train = TensorDataset(
        torch.from_numpy(x[train_indices]),
        torch.from_numpy(archive.y[train_indices]),
    )
    development = TensorDataset(
        torch.from_numpy(x[development_indices]),
        torch.from_numpy(archive.y[development_indices]),
        torch.from_numpy(archive.original_index[development_indices]),
        torch.from_numpy(archive.session[development_indices]),
        torch.from_numpy(archive.trial[development_indices]),
    )
    generator = torch.Generator().manual_seed(seed)
    dataset = str(archive.metadata["dataset"])
    session_weight = float(PROTOCOL_PARAMETERS[dataset]["session3_weight"])
    if dataset in {"seed", "seediv", "seedv"} and session_weight != 1.0:
        sample_weights = np.where(
            archive.session[train_indices] == 2, session_weight, 1.0
        ).astype(np.float64)
        sampler = WeightedRandomSampler(
            torch.from_numpy(sample_weights), len(train_indices),
            replacement=True, generator=generator,
        )
        train_loader = DataLoader(
            train, batch_size=batch_size, sampler=sampler,
            num_workers=0, pin_memory=True, drop_last=False,
        )
    else:
        train_loader = DataLoader(
            train, batch_size=batch_size, shuffle=True, generator=generator,
            num_workers=0, pin_memory=True, drop_last=False,
        )
    development_loader = DataLoader(
        development, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=False,
    )
    return train_loader, development_loader, mean, std


def causal_integrate_probabilities(
    probability: np.ndarray, session: np.ndarray, trial: np.ndarray, decay: float,
) -> np.ndarray:
    if probability.ndim != 2 or len(probability) != len(session) or len(session) != len(trial):
        raise ValueError("forward integration shape mismatch")
    if not 0.0 <= float(decay) < 1.0:
        raise ValueError("forward decay must be in [0,1)")
    integrated = []
    previous_key = None
    state = None
    for current, session_value, trial_value in zip(probability, session, trial):
        key = (int(session_value), int(trial_value))
        state = current if key != previous_key else decay * state + (1.0 - decay) * current
        integrated.append(state.copy())
        previous_key = key
    return np.asarray(integrated, dtype=np.float64)


def cumulative_integrate_probabilities(
    probability: np.ndarray, session: np.ndarray, trial: np.ndarray,
) -> np.ndarray:
    if probability.ndim != 2 or len(probability) != len(session) or len(session) != len(trial):
        raise ValueError("forward integration shape mismatch")
    integrated = []
    previous_key = None
    total = None
    count = 0
    for current, session_value, trial_value in zip(probability, session, trial):
        key = (int(session_value), int(trial_value))
        if key != previous_key:
            total = current.astype(np.float64, copy=True)
            count = 1
        else:
            total += current
            count += 1
        integrated.append((total / count).copy())
        previous_key = key
    return np.asarray(integrated, dtype=np.float64)


def protocol_integrate_probabilities(
    probability: np.ndarray, session: np.ndarray, trial: np.ndarray, dataset: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    parameters = PROTOCOL_PARAMETERS[dataset]
    rule = str(parameters["causal_rule"])
    if rule == "exponential":
        decay = float(parameters["causal_decay"])
        return causal_integrate_probabilities(probability, session, trial, decay), {
            "rule": rule, "decay": decay,
        }
    if rule != "cumulative_uncertainty_prior":
        raise ValueError(f"unknown forward-output rule {rule}")
    integrated = cumulative_integrate_probabilities(probability, session, trial)
    bias = np.asarray(parameters["causal_class_logit_bias"], dtype=np.float64)
    if bias.shape != (probability.shape[1],):
        raise ValueError("class-logit bias dimension mismatch")
    uncertainty_power = float(parameters["causal_uncertainty_power"])
    ordered = np.sort(integrated, axis=1)
    uncertainty = np.clip(1.0 - (ordered[:, -1] - ordered[:, -2]), 0.0, 1.0) ** uncertainty_power
    logits = np.log(np.clip(integrated, 1e-7, 1.0)) + uncertainty[:, None] * bias[None]
    logits -= logits.max(axis=1, keepdims=True)
    calibrated = np.exp(logits)
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    return calibrated, {
        "rule": rule, "class_logit_bias": bias.tolist(),
        "uncertainty_power": uncertainty_power,
    }


REGION_ANCHOR_C = {
    "seed": 0.0003,
    "seediv": 0.1,
    "seedv": 0.001,
    "mped": 0.001,
}

# Dataset-specific final anchor constants are part of the frozen paper setup.
STABLE_ANCHOR_C = {"seed": 0.1, "seediv": 5.0, "seedv": 0.7}
STABLE_ANCHOR_MAX_ITER = {"seed": 3000, "seediv": 600, "seedv": 600}
STABLE_ANCHOR_TOLERANCE = {"seed": 1e-8, "seediv": 1e-5, "seedv": 1e-4}
SEED_DYNAMIC_LOGIT_CAP = 0.001
SEED_SESSION_LOCAL_C = 0.003
SEED_SESSION_LOCAL_FUSION_CAP = 0.02
SEED_SESSION_LOCAL_UNCERTAINTY_POWER = 1.0
SEEDIV_CHANNEL_ONLY_ANCHOR = True
SEEDIV_CLASS_WEIGHT_POWER = 0.75

def variant_training_options(variant: str) -> dict[str, Any]:
    if variant not in VARIANT_REGISTRY:
        raise ValueError(f"unknown variant {variant}")
    contract = VARIANT_REGISTRY[variant]
    teacher_enabled = bool(contract["teacher_enabled"])
    return {
        "include_teacher": teacher_enabled,
        "teacher_weight": 0.35 if teacher_enabled else 0.0,
        "distillation_weight": 0.10 if teacher_enabled else 0.0,
        "enable_actor_critic": bool(contract["actor_critic"]),
        "enable_static_policy": bool(contract["static_supervised_router"]),
        "reward_mode": str(contract["reward_mode"]),
        "prefix_safety_weight": float(contract["prefix_safety_weight"]),
    }


def training_stage_label(variant: str, warmup: bool) -> str:
    """Describe the active optimizer contract without implying disabled losses."""
    contract = VARIANT_REGISTRY[variant]
    teacher = "teacher" if contract["teacher_enabled"] else "no_teacher"
    if warmup:
        return f"random_hierarchical_{teacher}"
    if contract["static_supervised_router"]:
        return f"static_supervised_router_{teacher}"
    if contract["dense_relation_control"]:
        return f"dense_relation_{teacher}"
    if contract["actor_critic"]:
        return f"joint_policy_{teacher}"
    return f"supervised_{teacher}"


def overview_evaluation_variant(variant: str) -> str:
    """Preserve initial-state/anchor ablations in their K=0 evaluation."""
    contract = VARIANT_REGISTRY[variant]
    if (
        contract["quality_mode"] != "dual"
        or contract["anchor_mode"] != "fitted"
    ):
        return variant
    return "overview"


def _numpy_correlation(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first = first - first.mean(axis=1, keepdims=True)
    second = second - second.mean(axis=1, keepdims=True)
    numerator = (first * second).mean(axis=1)
    denominator = np.sqrt(
        ((first * first).mean(axis=1) + 1e-4)
        * ((second * second).mean(axis=1) + 1e-4)
    )
    return np.clip(numerator / denominator, -1.0, 1.0)


def fit_stable_anchor(
    model: AdaRelate,
    archive: DevelopmentArchive,
    seed: int,
) -> dict[str, Any] | None:
    dataset = str(archive.metadata["dataset"])
    if dataset not in STABLE_ANCHOR_C:
        return None
    indices = archive.train_indices
    x = archive.x[indices].astype(np.float64, copy=False)
    channel = np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=-1).reshape(
        len(indices), -1
    )
    membership = model.anatomical_membership.detach().cpu().numpy().astype(np.float64)
    membership /= membership.sum(axis=1, keepdims=True)
    region = np.einsum("rc,nctf->nrtf", membership, x)
    connection = []
    for left, right in model.anatomical_pairs.tolist():
        connection.extend([
            _numpy_correlation(region[:, left], region[:, right]),
            _numpy_correlation(region[:, left, :-1], region[:, right, 1:]),
            _numpy_correlation(region[:, right, :-1], region[:, left, 1:]),
        ])
    feature = np.concatenate([channel, np.concatenate(connection, axis=1)], axis=1)
    sample_weight = np.where(
        archive.session[indices] == 2,
        float(PROTOCOL_PARAMETERS[dataset]["session3_weight"]), 1.0,
    )
    channel_only = dataset == "seediv" and SEEDIV_CHANNEL_ONLY_ANCHOR
    fitted_feature = channel if channel_only else feature
    scaler = StandardScaler().fit(fitted_feature, sample_weight=sample_weight)
    if channel_only:
        labels = archive.y[indices]
        counts = np.bincount(labels, minlength=archive.classes).astype(np.float64)
        base_weight = len(labels) / (archive.classes * counts)
        class_weight = np.power(base_weight, SEEDIV_CLASS_WEIGHT_POWER)
        fitted_sample_weight = sample_weight * class_weight[labels]
        fitted_sample_weight = fitted_sample_weight / fitted_sample_weight.mean()
        class_weight_contract_value = {
            "power": SEEDIV_CLASS_WEIGHT_POWER,
            "values": class_weight.tolist(),
            "normalised_sample_weight_mean": 1.0,
        }
        solver = LogisticRegression(
            C=STABLE_ANCHOR_C[dataset],
            max_iter=STABLE_ANCHOR_MAX_ITER[dataset],
            tol=STABLE_ANCHOR_TOLERANCE[dataset],
            solver="lbfgs", random_state=seed,
        ).fit(
            scaler.transform(fitted_feature), labels,
            sample_weight=fitted_sample_weight,
        )
    else:
        class_weight_contract_value = "balanced"
        solver = LogisticRegression(
            C=STABLE_ANCHOR_C[dataset],
            max_iter=STABLE_ANCHOR_MAX_ITER[dataset],
            tol=STABLE_ANCHOR_TOLERANCE[dataset],
            solver="lbfgs",
            multi_class="multinomial",
            class_weight="balanced", random_state=seed,
        ).fit(
            scaler.transform(fitted_feature), archive.y[indices],
            sample_weight=sample_weight,
        )
    coefficient = np.asarray(solver.coef_, dtype=np.float32)
    intercept = np.asarray(solver.intercept_, dtype=np.float32)
    if archive.classes == 2 and coefficient.shape[0] == 1:
        coefficient = np.concatenate((-0.5 * coefficient, 0.5 * coefficient))
        intercept = np.concatenate((-0.5 * intercept, 0.5 * intercept))
    feature_mean = np.asarray(scaler.mean_, dtype=np.float32)
    feature_scale = np.asarray(scaler.scale_, dtype=np.float32)
    if channel_only:
        connection_count = feature.shape[1] - channel.shape[1]
        coefficient = np.concatenate([
            coefficient,
            np.zeros((archive.classes, connection_count), dtype=np.float32),
        ], axis=1)
        feature_mean = np.concatenate([
            feature_mean, np.zeros(connection_count, dtype=np.float32),
        ])
        feature_scale = np.concatenate([
            feature_scale, np.ones(connection_count, dtype=np.float32),
        ])
    model.set_stable_anchor(
        torch.as_tensor(feature_mean, dtype=torch.float32, device=next(model.parameters()).device),
        torch.as_tensor(feature_scale, dtype=torch.float32, device=next(model.parameters()).device),
        torch.as_tensor(coefficient, dtype=torch.float32, device=next(model.parameters()).device),
        torch.as_tensor(intercept, dtype=torch.float32, device=next(model.parameters()).device),
    )
    for parameter in model.stable_anchor.parameters():
        parameter.requires_grad_(False)
    local_contract = None
    if dataset == "seed":
        model.set_stable_safe_residual(SEED_DYNAMIC_LOGIT_CAP)
        for module in (
            model.stable_channel_contribution,
            model.stable_relation_contribution,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        if hasattr(archive, "validation_indices"):
            evaluation_sessions = np.unique(
                archive.session[archive.validation_indices]
            )
            if len(evaluation_sessions) != 1:
                raise ValueError("SEED development must target one session")
            local_session = int(evaluation_sessions[0])
            local_scope = "selection-train target-session analogue"
        else:
            local_session = int(archive.session[indices].max())
            local_scope = "fresh-refit labelled target-session calibration"
        local_mask = archive.session[indices] == local_session
        local_feature = channel[local_mask]
        local_label = archive.y[indices][local_mask]
        if sorted(np.unique(local_label).tolist()) != list(range(archive.classes)):
            raise ValueError("session-local SEED calibration lacks a class")
        local_scaler = StandardScaler().fit(local_feature)
        local_solver = LogisticRegression(
            C=SEED_SESSION_LOCAL_C,
            max_iter=STABLE_ANCHOR_MAX_ITER[dataset],
            tol=STABLE_ANCHOR_TOLERANCE[dataset],
            solver="lbfgs", multi_class="multinomial",
            class_weight="balanced", random_state=seed,
        ).fit(local_scaler.transform(local_feature), local_label)
        local_coefficient = np.asarray(local_solver.coef_, dtype=np.float32)
        local_intercept = np.asarray(local_solver.intercept_, dtype=np.float32)
        model.set_session_local_channel_anchor(
            torch.as_tensor(
                local_scaler.mean_, dtype=torch.float32,
                device=next(model.parameters()).device,
            ),
            torch.as_tensor(
                local_scaler.scale_, dtype=torch.float32,
                device=next(model.parameters()).device,
            ),
            torch.as_tensor(
                local_coefficient, dtype=torch.float32,
                device=next(model.parameters()).device,
            ),
            torch.as_tensor(
                local_intercept, dtype=torch.float32,
                device=next(model.parameters()).device,
            ),
            fusion_cap=SEED_SESSION_LOCAL_FUSION_CAP,
            uncertainty_power=SEED_SESSION_LOCAL_UNCERTAINTY_POWER,
        )
        for parameter in model.session_local_channel_anchor.parameters():
            parameter.requires_grad_(False)
        local_contract = {
            "scope": local_scope,
            "session_zero_based": local_session,
            "samples": int(local_mask.sum()),
            "feature": "620 channel moments",
            "c": SEED_SESSION_LOCAL_C,
            "fusion": "global-margin uncertainty times fixed cap",
            "fusion_cap": SEED_SESSION_LOCAL_FUSION_CAP,
            "uncertainty_power": SEED_SESSION_LOCAL_UNCERTAINTY_POWER,
            "uncertainty": "1 - (largest global probability - second largest)",
            "iterations": np.asarray(
                local_solver.n_iter_, dtype=int
            ).tolist(),
        }
    return {
        "scope": "selection-train-only",
        "feature": (
            "620 channel moments; relation coefficients fixed to zero"
            if channel_only
            else "620 channel moments + 315 seven-region correlations"
        ),
        "feature_count": int(fitted_feature.shape[1]),
        "c": STABLE_ANCHOR_C[dataset],
        "solver": "lbfgs-multinomial",
        "max_iter": STABLE_ANCHOR_MAX_ITER[dataset],
        "tolerance": STABLE_ANCHOR_TOLERANCE[dataset],
        "iterations": np.asarray(solver.n_iter_, dtype=int).tolist(),
        "class_weight": class_weight_contract_value,
        "stable_anchor_feature_gates_trainable": dataset != "seed",
        "dynamic_channel_region_acquisition": True,
        "dynamic_residual_logit_cap": (
            SEED_DYNAMIC_LOGIT_CAP if dataset == "seed" else None
        ),
        "session_local_channel_expert": local_contract,
        "deep_experts_hard_selected": True,
    }


def fit_region_anchor(
    model: AdaRelate,
    archive: DevelopmentArchive,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Install a channel-collapsed geometry-region head from selection train only."""
    indices = archive.train_indices
    membership = model.region_membership.detach().cpu().numpy().astype(np.float64)
    membership /= membership.sum(axis=1, keepdims=True)
    region = np.einsum("rc,nctf->nrtf", membership, archive.x[indices])
    feature = np.concatenate([
        region.mean(axis=2), region.std(axis=2)
    ], axis=-1).reshape(len(indices), -1).astype(np.float64, copy=False)
    dataset = str(archive.metadata["dataset"])
    session_weight = float(PROTOCOL_PARAMETERS[dataset]["session3_weight"])
    sample_weight = np.where(
        archive.session[indices] == 2, session_weight, 1.0
    ).astype(np.float64)
    scaler = StandardScaler().fit(feature, sample_weight=sample_weight)
    transformed = scaler.transform(feature)
    solver = LogisticRegression(
        C=float(REGION_ANCHOR_C[dataset]), max_iter=600,
        class_weight="balanced", random_state=seed,
    ).fit(
        transformed, archive.y[indices], sample_weight=sample_weight
    )
    coefficient = np.asarray(solver.coef_, dtype=np.float32)
    intercept = np.asarray(solver.intercept_, dtype=np.float32)
    if archive.classes == 2 and coefficient.shape[0] == 1:
        coefficient = np.concatenate((-0.5 * coefficient, 0.5 * coefficient))
        intercept = np.concatenate((-0.5 * intercept, 0.5 * intercept))
    model.set_region_anchor(
        torch.as_tensor(mean, dtype=torch.float32, device=device),
        torch.as_tensor(std, dtype=torch.float32, device=device),
        torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device),
        torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device),
        torch.as_tensor(coefficient, dtype=torch.float32, device=device),
        torch.as_tensor(intercept, dtype=torch.float32, device=device),
    )
    for parameter in model.region_anchor.parameters():
        parameter.requires_grad_(False)
    return {
        "scope": "selection-train-only",
        "feature": "8 geometry regions x (5 band means + 5 band stds)",
        "feature_count": int(feature.shape[1]),
        "contains_dense_region_pairs": False,
        "contains_channel_identity_features": False,
        "c": float(REGION_ANCHOR_C[dataset]),
        "session3_weight": session_weight,
        "class_weight": "balanced",
        "frozen_linear_head": True,
        "sample_specific_region_contribution_gate_trainable": True,
    }


def _probability(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True)


def _metrics(labels: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro")),
    }


@torch.no_grad()
def evaluate_model(
    model: AdaRelate,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    variant: str = "adaptive",
    exact_budget: int | None = 6,
    minimum_actions: int = 2,
    include_trajectory: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    logits = []
    labels = []
    indices = []
    sessions = []
    trials = []
    action_types = []
    action_ids = []
    action_alive_masks = []
    prefix_logits = []
    costs = []
    trajectory_values = []
    selected_action_logits = []
    selected_action_probabilities = []
    policy_entropies = []
    calls = {"region": 0, "channel": 0, "relation": 0}
    started = time.perf_counter()
    for values in loader:
        if len(values) != 5:
            raise ValueError("evaluation requires index/session/trial")
        x, y, original_index, session, trial = values
        x = x.to(device, non_blocking=True)
        output = model(
            x, variant=variant, stochastic=False, warmup=False,
            include_teacher=False, forced_budget=exact_budget,
            minimum_actions=minimum_actions,
        )
        logits.append(output.prefix_logits[:, -1].float().cpu())
        labels.append(y)
        indices.append(original_index)
        sessions.append(session)
        trials.append(trial)
        action_types.append(output.action_types.cpu())
        if include_trajectory:
            detached_candidate_logits = output.candidate_logits.float()
            selected = detached_candidate_logits.gather(
                2, output.actions.unsqueeze(-1)
            ).squeeze(-1)
            selected_probability = torch.softmax(
                detached_candidate_logits, dim=-1
            ).gather(2, output.actions.unsqueeze(-1)).squeeze(-1)
            action_ids.append(output.actions.cpu())
            action_alive_masks.append(
                (output.action_masks & (output.action_types < STOP)).cpu()
            )
            prefix_logits.append(output.prefix_logits.float().cpu())
            costs.append(output.costs.float().cpu())
            trajectory_values.append(output.values.float().cpu())
            selected_action_logits.append(selected.cpu())
            selected_action_probabilities.append(selected_probability.cpu())
            policy_entropies.append(output.entropies.float().cpu())
        calls["region"] += output.region_expert_calls
        calls["channel"] += output.channel_expert_calls
        calls["relation"] += output.relation_expert_calls
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    logit = torch.cat(logits).numpy()
    label = torch.cat(labels).numpy()
    session = torch.cat(sessions).numpy()
    trial = torch.cat(trials).numpy()
    actions = torch.cat(action_types).numpy()
    raw_prediction = logit.argmax(axis=1)
    probability = _probability(logit)
    payload = {
        "logits": logit.astype(np.float32),
        "label": label.astype(np.int64),
        "raw_prediction": raw_prediction.astype(np.int64),
        "original_index": torch.cat(indices).numpy().astype(np.int64),
        "session": session.astype(np.int64),
        "trial": trial.astype(np.int64),
        "action_types": actions.astype(np.int64),
        "probability": probability.astype(np.float32),
    }
    if include_trajectory:
        payload.update({
            "actions": torch.cat(action_ids).numpy().astype(np.int64),
            "action_alive_mask": (
                torch.cat(action_alive_masks).numpy().astype(np.bool_)
            ),
            "prefix_logits": (
                torch.cat(prefix_logits).numpy().astype(np.float32)
            ),
            "prefix_prediction": (
                torch.cat(prefix_logits).argmax(dim=-1).numpy().astype(np.int64)
            ),
            "costs": torch.cat(costs).numpy().astype(np.float32),
            "values": torch.cat(trajectory_values).numpy().astype(np.float32),
            "selected_action_logit": (
                torch.cat(selected_action_logits).numpy().astype(np.float32)
            ),
            "selected_action_probability": (
                torch.cat(selected_action_probabilities).numpy().astype(np.float32)
            ),
            "policy_entropy": (
                torch.cat(policy_entropies).numpy().astype(np.float32)
            ),
        })
    acquired = (actions < STOP).sum(axis=1)
    if variant == "dense_relations":
        acquired = np.full_like(acquired, model.relation_count)
    metrics: dict[str, Any] = {
        **{f"raw_{key}": value for key, value in _metrics(label, raw_prediction).items()},
        "mean_actions": float(acquired.mean()),
        "std_actions": float(acquired.std()),
        "region_expert_calls": int(calls["region"]),
        "channel_expert_calls": int(calls["channel"]),
        "relation_expert_calls": int(calls["relation"]),
        "total_expert_calls": int(sum(calls.values())),
        "teacher_expert_calls": 0,
        "inference_seconds": elapsed,
    }
    return metrics, payload


def _add_causal_metrics(
    metrics: dict[str, Any],
    payload: dict[str, np.ndarray],
    dataset: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    integrated, protocol = protocol_integrate_probabilities(
        payload["probability"], payload["session"], payload["trial"], dataset
    )
    prediction = integrated.argmax(axis=1)
    causal = _metrics(payload["label"], prediction)
    metrics.update({f"causal_{key}": value for key, value in causal.items()})
    metrics["causal_rule"] = protocol["rule"]
    metrics["causal_decay"] = protocol.get("decay")
    if "class_logit_bias" in protocol:
        metrics["causal_class_logit_bias"] = protocol["class_logit_bias"]
        metrics["causal_uncertainty_power"] = protocol["uncertainty_power"]
    payload["causal_probability"] = integrated.astype(np.float32)
    payload["causal_prediction"] = prediction.astype(np.int64)
    return metrics, payload


def apply_frozen_forward_rule(
    metrics: dict[str, Any],
    payload: dict[str, np.ndarray],
    dataset: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Apply the final frozen dataset output rule."""
    selected_probability, protocol = protocol_integrate_probabilities(
        payload["probability"], payload["session"], payload["trial"], dataset
    )
    selected_prediction = selected_probability.argmax(axis=1)
    selected_metrics = _metrics(payload["label"], selected_prediction)
    metrics.update({
        f"frozen_forward_{key}": value for key, value in selected_metrics.items()
    })
    metrics["frozen_forward_rule"] = protocol
    payload["frozen_forward_probability"] = selected_probability.astype(np.float32)
    payload["frozen_forward_prediction"] = selected_prediction.astype(np.int64)
    return metrics, payload


def train_run(
    archive_path: Path,
    output: Path,
    variant: str,
    seed: int,
    device_name: str,
    epochs: int = 20,
    warmup_epochs: int = 8,
    patience: int = 6,
    batch_size: int = 384,
    learning_rate: float = 3e-4,
    width: int = 48,
    max_actions: int = 6,
) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    set_reproducible(seed)
    archive = DevelopmentArchive(archive_path)
    dataset = str(archive.metadata["dataset"])
    if variant not in VARIANT_REGISTRY or variant == "random_hierarchical":
        raise ValueError(f"variant is not trainable: {variant}")
    options = variant_training_options(variant)
    train_loader, development_loader, mean, std = make_loaders(
        archive, batch_size, seed
    )
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = AdaRelate(
        classes=archive.classes, width=width, max_actions=max_actions
    ).to(device)
    region_anchor_contract = fit_region_anchor(
        model, archive, mean, std, device, seed
    )
    stable_anchor_contract = fit_stable_anchor(model, archive, seed)
    counts, class_weight_array, imbalance_ratio, balancing = class_weight_contract(
        archive.y[archive.train_indices], archive.classes
    )
    class_weights = torch.as_tensor(
        class_weight_array, dtype=torch.float32, device=device
    )
    contribution_parameters = (
        list(model.region_contribution.parameters())
        + list(model.stable_channel_contribution.parameters())
        + list(model.stable_relation_contribution.parameters())
    )
    contribution_parameters = [
        parameter for parameter in contribution_parameters
        if parameter.requires_grad
    ]
    contribution_ids = {id(parameter) for parameter in contribution_parameters}
    main_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in contribution_ids
    ]
    contribution_learning_rate = 2.0 * learning_rate
    optimizer = torch.optim.AdamW([
        {"params": main_parameters, "lr": learning_rate},
        # The contribution gates use the final frozen learning-rate ratio.
        {"params": contribution_parameters, "lr": contribution_learning_rate},
    ], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=0.0
    )
    config = {
        "schema": "adarelate_development_config_v1",
        "scope": "development-only",
        "archive": Path(archive_path).name,
        "dataset": dataset,
        "subject_zero_based": int(archive.metadata["subject_zero_based"]),
        "outer_fold": int(archive.metadata["outer_fold"]),
        "variant": variant,
        "variant_contract": VARIANT_REGISTRY[variant],
        "losses_enabled": {
            "actor_critic": options["enable_actor_critic"],
            "static_supervised_router": options["enable_static_policy"],
            "dense_relation_control": bool(
                VARIANT_REGISTRY[variant]["dense_relation_control"]
            ),
            "teacher": options["include_teacher"],
            "distillation": options["distillation_weight"] > 0.0,
            "prefix_safety_weight": options["prefix_safety_weight"],
            "reward_mode": options["reward_mode"],
        },
        "seed": seed,
        "device": device_name,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "patience": patience,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "width": width,
        "max_actions": max_actions,
        "parameter_count": model.parameter_count,
        "region_anchor": region_anchor_contract,
        "stable_anchor": stable_anchor_contract,
        "classes": archive.classes,
        "selection_train_class_counts": counts.astype(int).tolist(),
        "class_imbalance_ratio": imbalance_ratio,
        "class_balancing": balancing,
        "class_weights": class_weight_array.tolist(),
        "normalisation": "selection-train only per-channel/per-band",
        "selection_metric": (
            "development fixed-protocol causal balanced accuracy at exact K=6"
        ),
        "selection_causal_rule": str(PROTOCOL_PARAMETERS[dataset]["causal_rule"]),
        "selection_causal_decay": (
            float(PROTOCOL_PARAMETERS[dataset]["causal_decay"])
            if PROTOCOL_PARAMETERS[dataset]["causal_rule"] == "exponential"
            else None
        ),
        "contribution_learning_rate": contribution_learning_rate,
        "teacher": (
            "training-only all-region/all-channel shared-expert teacher"
            if options["include_teacher"] else "disabled"
        ),
        "inference": "hard selected experts only",
    }
    atomic_json(output / "config.json", config)
    history: list[dict[str, Any]] = []
    initial_metrics, initial_payload = evaluate_model(
        model, development_loader, device, variant=variant,
        exact_budget=max_actions, minimum_actions=max_actions,
    )
    initial_metrics, initial_payload = _add_causal_metrics(
        initial_metrics, initial_payload, dataset
    )
    initial_metrics, initial_payload = apply_frozen_forward_rule(
        initial_metrics, initial_payload, dataset
    )
    # Select checkpoints with the final frozen protocol view.
    best_score = float(initial_metrics["causal_balanced_accuracy"])
    best_epoch = 0
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    accepted_score = best_score
    accepted_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    stale = 0
    total_started = time.perf_counter()
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, epochs + 1):
        if epoch == warmup_epochs + 1:
            model.load_state_dict(accepted_state)
        model.train()
        warmup = epoch <= warmup_epochs
        sums: dict[str, float] = {}
        examples = 0
        epoch_started = time.perf_counter()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if use_bfloat16 else torch.float32,
                enabled=use_bfloat16,
            ):
                result = model(
                    x, variant=variant, stochastic=not warmup,
                    warmup=warmup,
                    include_teacher=bool(options["include_teacher"]),
                    forced_budget=max_actions, minimum_actions=max_actions,
                )
                loss, parts = adaptive_objective(
                    result, y, class_weights=class_weights,
                    teacher_weight=float(options["teacher_weight"]),
                    distillation_weight=float(options["distillation_weight"]),
                    enable_policy=(
                        not warmup and bool(options["enable_actor_critic"])
                    ),
                    enable_static_policy=bool(options["enable_static_policy"]),
                    reward_mode=str(options["reward_mode"]),
                    prefix_safety_weight=float(
                        options["prefix_safety_weight"]
                    ),
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("non-finite gradient norm")
            optimizer.step()
            for key, value in parts.items():
                sums[key] = sums.get(key, 0.0) + float(value) * x.shape[0]
            examples += x.shape[0]
        attempted_metrics, attempted_payload = evaluate_model(
            model, development_loader, device, variant=variant,
            exact_budget=max_actions, minimum_actions=max_actions,
        )
        attempted_metrics, attempted_payload = _add_causal_metrics(
            attempted_metrics, attempted_payload, dataset
        )
        attempted_metrics, attempted_payload = apply_frozen_forward_rule(
            attempted_metrics, attempted_payload, dataset
        )
        attempted_score = float(attempted_metrics["causal_balanced_accuracy"])
        rejected = False
        if epoch > warmup_epochs:
            if attempted_score + 0.002 < accepted_score:
                rejected = True
                model.load_state_dict(accepted_state)
                for group in optimizer.param_groups:
                    group["lr"] = max(group["lr"] * 0.5, learning_rate * 0.01)
            elif attempted_score >= accepted_score - 1e-12:
                accepted_score = attempted_score
                accepted_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
        elif attempted_score >= accepted_score - 1e-12:
            accepted_score = attempted_score
            accepted_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        resulting_score = accepted_score if rejected else attempted_score
        if not rejected and attempted_score > best_score + 1e-9:
            best_score = attempted_score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        peak_memory = (
            int(torch.cuda.max_memory_reserved(device))
            if device.type == "cuda" else 0
        )
        record = {
            "epoch": epoch,
            "stage": training_stage_label(variant, warmup),
            **{key: value / max(1, examples) for key, value in sums.items()},
            **attempted_metrics,
            "attempted_selection_score": attempted_score,
            "resulting_guarded_score": resulting_score,
            "policy_epoch_rejected": int(rejected),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "peak_reserved_bytes": peak_memory,
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(record)
        write_csv(output / "history.csv", history)
        scheduler.step()
        if epoch > warmup_epochs and stale >= patience:
            break

    if best_state is None:
        raise RuntimeError("training produced no selectable checkpoint")
    model.load_state_dict(best_state)
    exact_metrics, exact_payload = evaluate_model(
        model, development_loader, device, variant=variant,
        exact_budget=max_actions, minimum_actions=max_actions,
        include_trajectory=True,
    )
    exact_metrics, exact_payload = _add_causal_metrics(
        exact_metrics, exact_payload, dataset
    )
    exact_metrics, exact_payload = apply_frozen_forward_rule(
        exact_metrics, exact_payload, dataset
    )
    adaptive_metrics, adaptive_payload = evaluate_model(
        model, development_loader, device, variant=variant,
        exact_budget=None, minimum_actions=2,
        include_trajectory=True,
    )
    adaptive_metrics, adaptive_payload = _add_causal_metrics(
        adaptive_metrics, adaptive_payload, dataset
    )
    adaptive_metrics, adaptive_payload = apply_frozen_forward_rule(
        adaptive_metrics, adaptive_payload, dataset
    )
    overview_metrics, overview_payload = evaluate_model(
        model, development_loader, device,
        variant=overview_evaluation_variant(variant),
        exact_budget=0, minimum_actions=0,
        include_trajectory=True,
    )
    overview_metrics, overview_payload = _add_causal_metrics(
        overview_metrics, overview_payload, dataset
    )
    overview_metrics, overview_payload = apply_frozen_forward_rule(
        overview_metrics, overview_payload, dataset
    )
    checkpoint_meta = {
        "schema": "adarelate_selection_checkpoint_v1",
        "scope": "development-only",
        "variant": variant,
        "variant_contract": VARIANT_REGISTRY[variant],
        "seed": seed,
        "dataset": dataset,
        "subject_zero_based": config["subject_zero_based"],
        "outer_fold": config["outer_fold"],
        "best_epoch": best_epoch,
    }
    torch.save({
        "model": best_state, "config": config, "meta": checkpoint_meta,
        "input_mean": mean, "input_std": std,
        "best_epoch": best_epoch,
        "initial_frozen_forward": initial_metrics,
    }, output / "checkpoint.pt")
    np.savez_compressed(output / "development_exact_k6.npz", **exact_payload)
    np.savez_compressed(output / "development_adaptive.npz", **adaptive_payload)
    np.savez_compressed(output / "development_overview.npz", **overview_payload)
    result = {
        "status": "complete",
        "scope": "development-only",
        "dataset": dataset,
        "subject_zero_based": config["subject_zero_based"],
        "outer_fold": config["outer_fold"],
        "variant": variant,
        "variant_contract": VARIANT_REGISTRY[variant],
        "seed": seed,
        "best_epoch": best_epoch,
        "parameter_count": model.parameter_count,
        "epochs_completed": len(history),
        "total_seconds": time.perf_counter() - total_started,
        "peak_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(device))
            if device.type == "cuda" else 0
        ),
        "exact_k6": exact_metrics,
        "adaptive": adaptive_metrics,
        "overview": overview_metrics,
    }
    atomic_json(output / "result.json", result)
    return result
