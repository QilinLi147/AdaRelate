from __future__ import annotations

import json

import numpy as np
import pytest

from adarelate.data import DevelopmentArchive, Fold, validate_fold


def _archive(path):
    generator = np.random.default_rng(7)
    x = generator.normal(size=(9, 62, 10, 5)).astype(np.float32)
    metadata = json.dumps({
        "scope": "development-only",
        "dataset": "mped",
        "subject_zero_based": 0,
        "outer_fold": 0,
        "classes": 3,
    })
    np.savez_compressed(
        path, x=x, y=np.arange(9) % 3,
        partition=np.asarray([0] * 6 + [1] * 3, dtype=np.int8),
        original_index=np.arange(9), session=np.zeros(9, dtype=np.int64),
        trial=np.arange(9), metadata=metadata,
    )
    return x


def test_development_archive_excludes_outer_and_has_expected_tensor(tmp_path):
    path = tmp_path / "development.npz"
    _archive(path)
    archive = DevelopmentArchive(path)
    assert archive.x.shape == (9, 62, 10, 5)
    assert len(archive.train_indices) == 6
    assert len(archive.validation_indices) == 3


def test_normalisation_is_fit_on_selection_train_only(tmp_path):
    path = tmp_path / "development.npz"
    x = _archive(path)
    archive = DevelopmentArchive(path)
    mean, std = archive.normalisation()
    assert np.allclose(mean, x[:6].mean(axis=(0, 2), keepdims=True), atol=1e-6)
    assert np.all(std > 0)


def test_loader_rejects_outer_scope(tmp_path):
    path = tmp_path / "outer.npz"
    _archive(path)
    with np.load(path, allow_pickle=False) as source:
        values = {key: source[key] for key in source.files}
    values["metadata"] = json.dumps({"scope": "formal-outer-test"})
    np.savez_compressed(path, **values)
    with pytest.raises(PermissionError):
        DevelopmentArchive(path)


def test_fold_validation_rejects_leakage():
    with pytest.raises(ValueError):
        validate_fold(Fold(0, 0, np.array([0, 1]), np.array([1]), np.array([2])))
