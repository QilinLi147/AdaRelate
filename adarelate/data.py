"""Load EEG features and construct subject-specific folds."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np


CACHE_SPECS = {
    "seed": {
        "filename": "seed_stream10_sequence.npz",
        "shape": (146655, 62, 50),
        "dtype": "float16",
        "classes": 3,
        "subjects": 15,
        "folds": 15,
    },
    "seediv": {
        "filename": "seediv_stream10.npz",
        "shape": (27855, 62, 50),
        "dtype": "float16",
        "classes": 4,
        "subjects": 15,
        "folds": 15,
    },
    "seedv": {
        "filename": "seedv_stream10.npz",
        "shape": (22688, 62, 50),
        "dtype": "float16",
        "classes": 5,
        "subjects": 16,
        "folds": 16,
    },
    "mped": {
        "filename": "mped_stream10_float32.npz",
        "shape": (71484, 62, 50),
        "dtype": "float32",
        "classes": 3,
        "subjects": 23,
        "folds": 92,
    },
}


@dataclass(frozen=True)
class Fold:
    subject: int
    outer_fold: int
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def read_source_cache(path: Path | str, include_x: bool = True) -> dict:
    """Read an EEG feature cache."""
    with np.load(Path(path), allow_pickle=False) as archive:
        keys = ["y", "subject", "session", "trial"]
        result = {key: archive[key] for key in keys}
        if include_x:
            result["x"] = archive["x"]
        if "emotion" in archive:
            result["emotion"] = archive["emotion"]
        result["metadata"] = json.loads(str(archive["metadata"]))
    result["y"] = result["y"].astype(np.int64, copy=False)
    return result


def _trial_label(data: dict, subject: int, session: int, trial: int) -> int:
    members = (
        (data["subject"] == subject)
        & (data["session"] == session)
        & (data["trial"] == trial)
    )
    labels = np.unique(data["y"][members])
    if len(labels) != 1:
        raise ValueError("ambiguous trial label")
    return int(labels[0])


def _seed_family_fold(data: dict, subject: int) -> Fold:
    subject_mask = data["subject"] == subject
    classes = sorted(int(value) for value in np.unique(data["y"][subject_mask]))
    expected = int(data["metadata"].get("classes", len(classes)))
    if classes != list(range(expected)):
        raise ValueError("class labels are not contiguous")
    labels_by_session = {}
    for session in range(3):
        trials = sorted(int(v) for v in np.unique(
            data["trial"][subject_mask & (data["session"] == session)]
        ))
        labels_by_session[session] = {
            trial: _trial_label(data, subject, session, trial) for trial in trials
        }
    development_trials = {
        max(t for t, label in labels_by_session[1].items() if label == klass)
        for klass in classes
    }
    calibration_trials = {
        min(t for t, label in labels_by_session[2].items() if label == klass)
        for klass in classes
    }
    session = data["session"]
    trial = data["trial"]
    train = np.flatnonzero(subject_mask & (
        (session == 0)
        | ((session == 1) & ~np.isin(trial, sorted(development_trials)))
        | ((session == 2) & np.isin(trial, sorted(calibration_trials)))
    ))
    validation = np.flatnonzero(
        subject_mask & (session == 1) & np.isin(trial, sorted(development_trials))
    )
    test = np.flatnonzero(
        subject_mask & (session == 2) & ~np.isin(trial, sorted(calibration_trials))
    )
    return Fold(subject, 0, train, validation, test)


def _mped_folds(data: dict, subject: int) -> list[Fold]:
    if "emotion" not in data:
        raise ValueError("MPED cache lacks seven-emotion labels")
    subject_mask = data["subject"] == subject
    trial_emotion = {}
    for trial in np.unique(data["trial"][subject_mask]):
        labels = np.unique(data["emotion"][subject_mask & (data["trial"] == trial)])
        if len(labels) != 1:
            raise ValueError("ambiguous MPED trial emotion")
        trial_emotion[int(trial)] = int(labels[0])
    result = []
    for outer_fold in range(4):
        trials = {"train": [], "validation": [], "test": []}
        for emotion in range(7):
            group = sorted(t for t, e in trial_emotion.items() if e == emotion)
            if len(group) != 4:
                raise ValueError("MPED requires four trials per emotion")
            trials["test"].append(group[outer_fold])
            trials["validation"].append(group[(outer_fold + 1) % 4])
            trials["train"].extend(
                t for t in group
                if t not in {group[outer_fold], group[(outer_fold + 1) % 4]}
            )
        indices = {
            name: np.flatnonzero(subject_mask & np.isin(data["trial"], values))
            for name, values in trials.items()
        }
        result.append(Fold(
            subject, outer_fold,
            indices["train"], indices["validation"], indices["test"],
        ))
    return result


def protocol_folds(data: dict, dataset: str, subjects: Iterable[int]) -> list[Fold]:
    folds = []
    for subject in subjects:
        if dataset == "seed":
            subject_mask = data["subject"] == subject
            session, trial = data["session"], data["trial"]
            train = np.flatnonzero(subject_mask & (
                (session == 0)
                | ((session == 1) & (trial < 12))
                | ((session == 2) & (trial < 3))
            ))
            validation = np.flatnonzero(
                subject_mask & (session == 1) & (trial >= 12)
            )
            test = np.flatnonzero(
                subject_mask & (session == 2) & (trial >= 3)
            )
            folds.append(Fold(subject, 0, train, validation, test))
        elif dataset in {"seediv", "seedv"}:
            folds.append(_seed_family_fold(data, subject))
        elif dataset == "mped":
            folds.extend(_mped_folds(data, subject))
        else:
            raise ValueError(f"unsupported dataset {dataset}")
    return folds


def validate_fold(fold: Fold) -> None:
    parts = [fold.train, fold.validation, fold.test]
    if any(len(values) == 0 for values in parts):
        raise ValueError("empty fold partition")
    if len(np.unique(np.concatenate(parts))) != sum(len(v) for v in parts):
        raise ValueError("sample leakage across split partitions")


def prepare_development_archive(
    dataset: str,
    subject: int,
    outer_fold: int,
    target: Path | str,
    source: Path | str | None = None,
) -> dict:
    """Export training and validation windows for the requested fold."""
    spec = CACHE_SPECS[dataset]
    if source is None:
        raise ValueError("an explicit official-data cache path is required")
    source_path = Path(source)
    data = read_source_cache(source_path, include_x=True)
    candidates = [
        fold for fold in protocol_folds(data, dataset, [subject])
        if fold.outer_fold == outer_fold
    ]
    if len(candidates) != 1:
        raise ValueError("requested fold is not unique")
    fold = candidates[0]
    validate_fold(fold)
    selected = np.concatenate([fold.train, fold.validation])
    partition = np.concatenate([
        np.zeros(len(fold.train), dtype=np.int8),
        np.ones(len(fold.validation), dtype=np.int8),
    ])
    metadata = {
        "schema": "adarelate_development_archive_v1",
        "scope": "development-only",
        "dataset": dataset,
        "subject_zero_based": subject,
        "outer_fold": outer_fold,
        "classes": spec["classes"],
        "source_cache": spec["filename"],
        "train_samples": len(fold.train),
        "development_samples": len(fold.validation),
        "outer_test_samples_excluded": len(fold.test),
        "reshape": "value-preserving [N,62,50] -> [N,62,10,5]",
    }
    x = np.asarray(data["x"][selected], dtype=np.float32).reshape(-1, 62, 10, 5)
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        x=x,
        y=data["y"][selected].astype(np.int64),
        partition=partition,
        original_index=selected.astype(np.int64),
        session=data["session"][selected].astype(np.int64),
        trial=data["trial"][selected].astype(np.int64),
        metadata=json.dumps(metadata, sort_keys=True),
    )
    os.replace(temporary, target_path)
    metadata["development_archive"] = target_path.name
    return metadata


def prepare_outer_archive(
    dataset: str,
    subject: int,
    outer_fold: int,
    target: Path | str,
    source: Path | str | None = None,
) -> dict:
    """Export the held-out windows for the requested fold."""
    spec = CACHE_SPECS[dataset]
    if source is None:
        raise ValueError("an explicit official-data cache path is required")
    source_path = Path(source)
    data = read_source_cache(source_path, include_x=True)
    candidates = [
        fold for fold in protocol_folds(data, dataset, [subject])
        if fold.outer_fold == outer_fold
    ]
    if len(candidates) != 1:
        raise ValueError("requested fold is not unique")
    fold = candidates[0]
    validate_fold(fold)
    metadata = {
        "schema": "adarelate_private_outer_archive_v1",
        "scope": "formal-outer-test",
        "dataset": dataset,
        "subject_zero_based": subject,
        "outer_fold": outer_fold,
        "classes": spec["classes"],
        "source_cache": spec["filename"],
        "outer_test_samples": len(fold.test),
        "redistribution": "private local artifact; do not publish",
    }
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        x=np.asarray(data["x"][fold.test], dtype=np.float32).reshape(-1, 62, 10, 5),
        y=data["y"][fold.test].astype(np.int64),
        original_index=fold.test.astype(np.int64),
        session=data["session"][fold.test].astype(np.int64),
        trial=data["trial"][fold.test].astype(np.int64),
        metadata=json.dumps(metadata, sort_keys=True),
    )
    os.replace(temporary, target_path)
    return {
        **metadata,
        "outer_archive": target_path.name,
    }


class DevelopmentArchive:
    """Training and validation windows from a single development fold."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata.get("scope") != "development-only":
                raise PermissionError("Selection requires a development archive")
            self.x = archive["x"].astype(np.float32, copy=False)
            self.y = archive["y"].astype(np.int64, copy=False)
            self.partition = archive["partition"].astype(np.int8, copy=False)
            self.original_index = archive["original_index"].astype(np.int64, copy=False)
            self.session = archive["session"].astype(np.int64, copy=False)
            self.trial = archive["trial"].astype(np.int64, copy=False)
            self.metadata = metadata
        if self.x.ndim != 4 or self.x.shape[1:] != (62, 10, 5):
            raise ValueError("development tensor must be [N,62,10,5]")
        if not np.all(np.isin(self.partition, [0, 1])):
            raise ValueError("archive contains a non-development partition")
        if not (
            len(self.x) == len(self.y) == len(self.partition)
            == len(self.original_index) == len(self.session) == len(self.trial)
        ):
            raise ValueError("development archive arrays have inconsistent lengths")
        labels = sorted(int(value) for value in np.unique(self.y))
        self.classes = int(metadata.get("classes", len(labels)))
        if labels != list(range(self.classes)):
            raise ValueError("development labels are not contiguous or complete")

    @property
    def train_indices(self) -> np.ndarray:
        return np.flatnonzero(self.partition == 0)

    @property
    def validation_indices(self) -> np.ndarray:
        return np.flatnonzero(self.partition == 1)

    def normalisation(
        self, include_development: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        train = self.x if include_development else self.x[self.train_indices]
        mean = train.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
        std = train.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
        return mean, np.maximum(std, 1e-5)

    def refit_normalisation(self) -> tuple[np.ndarray, np.ndarray]:
        """Formal refit boundary: train plus development, never outer test."""
        return self.normalisation(include_development=True)
