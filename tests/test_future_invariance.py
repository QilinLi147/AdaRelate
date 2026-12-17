from __future__ import annotations

import numpy as np

from adarelate.training import protocol_integrate_probabilities


def _probability():
    generator = np.random.default_rng(31)
    raw = generator.uniform(size=(12, 3))
    return raw / raw.sum(axis=1, keepdims=True)


def test_future_suffix_changes_do_not_change_current_output():
    probability = _probability()
    session = np.zeros(12, dtype=int)
    trial = np.repeat([0, 1], 6)
    full, _ = protocol_integrate_probabilities(probability, session, trial, "mped")
    for end in range(1, len(trial)):
        prefix, _ = protocol_integrate_probabilities(
            probability[:end], session[:end], trial[:end], "mped"
        )
        np.testing.assert_allclose(prefix, full[:end], rtol=0, atol=0)


def test_trial_boundary_resets_accumulation():
    probability = _probability()
    session = np.zeros(12, dtype=int)
    trial = np.repeat([0, 1], 6)
    integrated, _ = protocol_integrate_probabilities(probability, session, trial, "mped")
    separately, _ = protocol_integrate_probabilities(probability[6:], session[6:], trial[6:], "mped")
    assert np.array_equal(integrated[6:], separately)
