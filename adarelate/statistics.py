"""Deterministic subject-level statistical summaries."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def classification_metrics(
    label: np.ndarray, prediction: np.ndarray,
) -> dict[str, float]:
    label = np.asarray(label)
    prediction = np.asarray(prediction)
    if label.shape != prediction.shape or label.ndim != 1:
        raise ValueError("label and prediction must be aligned one-dimensional arrays")
    recalls: list[float] = []
    f1s: list[float] = []
    for class_id in np.unique(label):
        true_positive = np.sum((label == class_id) & (prediction == class_id))
        false_negative = np.sum((label == class_id) & (prediction != class_id))
        false_positive = np.sum((label != class_id) & (prediction == class_id))
        recalls.append(true_positive / max(true_positive + false_negative, 1))
        f1s.append(
            2 * true_positive
            / max(2 * true_positive + false_positive + false_negative, 1)
        )
    return {
        "accuracy": float(np.mean(label == prediction)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def bootstrap_mean_ci(
    values: Iterable[float], rng: np.random.Generator,
    resamples: int = 20000,
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("bootstrap values must be finite and nonempty")
    bootstrap = array[
        rng.integers(0, len(array), size=(resamples, len(array)))
    ].mean(axis=1)
    return (
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    )


def paired_signflip_p(
    differences: Iterable[float], rng: np.random.Generator,
    draws: int = 100000, chunk_size: int = 5000,
) -> float:
    array = np.asarray(list(differences), dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("paired differences must be finite and nonempty")
    observed = abs(float(array.mean()))
    exceedances = 0
    completed = 0
    while completed < draws:
        count = min(chunk_size, draws - completed)
        signs = rng.choice((-1.0, 1.0), size=(count, len(array)))
        null = np.abs((signs * array).mean(axis=1))
        exceedances += int(np.sum(null >= observed))
        completed += count
    return float((exceedances + 1) / (draws + 1))


def describe(
    values: Iterable[float], rng: np.random.Generator,
    resamples: int = 20000,
) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    low, high = bootstrap_mean_ci(array, rng, resamples=resamples)
    return {
        "n_subjects": int(len(array)), "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "ci95_low": low, "ci95_high": high,
    }


def paired_summary(
    differences: Iterable[float], rng: np.random.Generator,
    bootstrap_resamples: int = 20000, permutation_draws: int = 100000,
) -> dict[str, object]:
    array = np.asarray(list(differences), dtype=np.float64)
    low, high = bootstrap_mean_ci(
        array, rng, resamples=bootstrap_resamples
    )
    p_value = paired_signflip_p(array, rng, draws=permutation_draws)
    sample_sd = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "n_subjects": int(len(array)),
        "mean_delta": float(array.mean()),
        "mean_delta_pp": float(100.0 * array.mean()),
        "ci95_low": low, "ci95_high": high,
        "ci95_low_pp": float(100.0 * low),
        "ci95_high_pp": float(100.0 * high),
        "paired_permutation_p": p_value,
        "permutation_draws": int(permutation_draws),
        "cohens_dz": (
            float(array.mean() / sample_sd) if sample_sd > 0 else 0.0
        ),
        "win_tie_loss": [
            int(np.sum(array > 1e-12)),
            int(np.sum(np.abs(array) <= 1e-12)),
            int(np.sum(array < -1e-12)),
        ],
    }


def holm_adjust(records: Iterable[tuple[str, float]]) -> dict[str, float]:
    values = list(records)
    if len({name for name, _ in values}) != len(values):
        raise ValueError("Holm comparison names must be unique")
    if any(not 0.0 <= p_value <= 1.0 for _, p_value in values):
        raise ValueError("p values must be within [0, 1]")
    ordered = sorted(values, key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    previous = 0.0
    count = len(ordered)
    for rank, (name, p_value) in enumerate(ordered):
        value = min(1.0, max(previous, (count - rank) * p_value))
        adjusted[name] = value
        previous = value
    return adjusted
