from __future__ import annotations

import numpy as np

from adarelate.statistics import classification_metrics, holm_adjust, paired_summary


def test_three_seed_average_is_computed_within_subject():
    values = np.array([
        [0.60, 0.63, 0.66],
        [0.72, 0.75, 0.78],
    ])
    subject_means = values.mean(axis=1)
    assert np.array_equal(subject_means, np.array([0.63, 0.75]))
    assert np.isclose(subject_means.mean(), values.mean(), atol=1e-15, rtol=0.0)


def test_classification_metrics_use_class_recall():
    value = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert value["accuracy"] == 0.75
    assert value["balanced_accuracy"] == 0.75


def test_paired_summary_and_holm_contracts():
    report = paired_summary([-0.03, -0.02, 0.0, 0.01], np.random.default_rng(7),
                            bootstrap_resamples=1000, permutation_draws=1000)
    assert report["mean_delta_pp"] == -1.0
    assert report["win_tie_loss"] == [1, 1, 2]
    assert holm_adjust([("a", 0.01), ("b", 0.03), ("c", 0.02)]) == {
        "a": 0.03, "c": 0.04, "b": 0.04,
    }
