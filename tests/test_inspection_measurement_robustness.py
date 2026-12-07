from types import SimpleNamespace

import numpy as np

from rl_bt.inspection_grouped_dataset import FEATURES
from scripts.train_inspection_measurement_robustness import (
    INPUTS, TARGET, extract, mask, masked_features,
)


def test_unknown_value_does_not_enter_encoded_measurement():
    x = np.ones((2, 2, len(INPUTS)))
    known = mask(x, .5, np.random.default_rng(17))
    changed = np.where(known, x, 1e9)
    mean = np.full(len(INPUTS), .5)
    scale = np.full(len(INPUTS), 2.)
    first = masked_features(x, known, mean, scale)
    second = masked_features(changed, known, mean, scale)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:, 0, len(INPUTS):], first[:, 1, len(INPUTS):])
    np.testing.assert_array_equal(first[..., len(INPUTS):], np.broadcast_to(known, x.shape))


def test_descriptive_target_does_not_require_outcomes_or_action_scores():
    public = np.arange(2*2*len(FEATURES), dtype=float).reshape(2, 2, len(FEATURES))
    x, y = extract(SimpleNamespace(public_features=public))
    np.testing.assert_array_equal(x, public[..., [FEATURES.index(k) for k in INPUTS]])
    np.testing.assert_array_equal(y, public[..., FEATURES.index(TARGET)])
    assert TARGET not in INPUTS
