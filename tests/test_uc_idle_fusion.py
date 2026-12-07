import numpy as np
import pytest

from rl_bt.uc_idle_fusion import arbitrate_idle


def test_idle_recovery_changes_only_fresh_no_task_no_pending_network_zero():
    s = np.zeros((6, 55), np.float32); c = np.zeros((6, 9, 33), np.float32)
    mask = np.ones((6, 9), bool)
    s[:, 2] = 1; s[:, 16] = 1
    s[1, 16] = 0; s[1, 17] = 1  # active task1
    s[2, 28] = 1/8  # pending task1
    s[3, 2] = 0  # gate closed
    proposed = np.array([0, 0, 0, 0, 8, 0]); bt = np.array([4, 4, 4, 4, 4, 0])
    a, changed = arbitrate_idle((s, c, mask), proposed, bt)
    assert np.array_equal(a, [4, 0, 0, 0, 8, 0])
    assert np.array_equal(changed, [True, False, False, False, False, False])


def test_idle_recovery_rejects_illegal_bt_suggestion():
    s = np.zeros((1, 55), np.float32); c = np.zeros((1, 9, 33), np.float32)
    mask = np.zeros((1, 9), bool); mask[:, 0] = True
    with pytest.raises(ValueError, match='mask'):
        arbitrate_idle((s, c, mask), np.array([0]), np.array([4]))


def test_fusion_wrapper_never_forges_ppo_log_probability():
    from scripts.evaluate_uc_robust_fusion import IdleFusionAgent
    with pytest.raises(ValueError, match='evaluation-only'):
        IdleFusionAgent(None).choose(None, None, sample=True)
