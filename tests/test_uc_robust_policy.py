from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_bt.uc_robust_learning import RobustEnv, terminal_preference, variant_settings
from rl_bt.uc_robust_shadow import RobustShadow, validate_intent
from rl_bt.uc_signal_learning import SignalPolicy
from rl_bt.uc_source_ledger import UCSourceLedger
from scripts.train_uc_robust_policy import rollout, ppo_update
from scripts.uc_selector_experiment import Agent

torch.set_num_threads(2)


def resources():
    root = Path('runs/uc_adaptive_policy_v1_20261206')
    reg = json.loads((root/'registration.json').read_text())
    settings = reg['settings']; settings.update(json.loads(Path('configs/uc_robust_policy_v1.json').read_text()))
    return settings, reg['course'], np.load(root/'travel.npy')


def environment(condition='mixed', seeds=(131, 137), variant='aligned'):
    s, c, t = resources()
    return RobustEnv(seeds, t, c, variant_settings(s, variant), condition=condition)


@pytest.mark.parametrize('condition', ['mixed', 'opponent_guard', 'combined_fault'])
def test_aligned_episode_return_exactly_settles_terminal_objective(condition):
    e = environment(condition)
    initial = e.observed_utility().copy(); total = np.zeros(e.n)
    for _ in range(210):
        task, posture = e.teacher(); reward, _ = e.step(task, posture); total += reward
    target = terminal_preference(e.results(), e.settings)-initial-e.reward_switch_cost-e.reward_death_cost
    assert np.allclose(total, target, atol=1e-10)
    assert not e.expired_intent_applies.any() and not e.bad_heal.any()


def test_terminal_reward_truth_does_not_rewrite_received_features():
    e = environment(); before = tuple(x.copy() for x in e.observe())
    e.base[:] -= 1000; e.home[:] -= 500
    e.control_enemy[:] += 100
    assert all(np.array_equal(a, b) for a, b in zip(before, e.observe()))


def test_fault_schedule_is_deterministic_and_shared_by_return_variants():
    a, b = environment('combined_fault'), environment('combined_fault', variant='legacy_return')
    assert a.settings['gamma'] == 1 and b.settings['gamma'] == .997
    for name in ('position_error', 'eta_multiplier', 'blocked', 'intent_delay'):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert all(np.array_equal(a.queues.delays[k], b.queues.delays[k]) for k in a.queues.delays)
    assert np.isinf(a.queues.delays['self']).sum() > 0
    assert not a.queues.lock_plan.all()


def test_source_receipts_keep_position_noise_causal_and_centimeter_quantized():
    e = environment('position_bias'); e.observe()
    before = tuple(x.copy() for x in e.last_observation)
    e.position_error[1:] += 10
    assert all(np.array_equal(a, b) for a, b in zip(before, e.observe()))
    words = e.queues.values['positions'][0]*100
    assert np.allclose(words, np.round(words))


def test_expired_pending_is_rejected_even_when_current_sources_are_fresh():
    e = environment(seeds=(131,))
    e.pending[:] = 2; e.pending_issued[:] = -4; e.pending_due[:] = 0
    e.intent_delay[0] = 6
    e.observe(); e.step(np.array([1]), np.array([0]))
    assert e.expired_intents[0] == 1 and e.target[0] != 2
    assert e.expired_intent_applies[0] == 0


def test_route_failure_is_processed_independently_during_main_source_outage():
    e = environment(); e.target[:] = 1; e.pending[:] = 1; e.remaining[:] = 10
    e.age[:] = 6; e.signals['required_valid'][:, 0] = False
    e.cached_block[:, 1] = True; e.receipts['navigation']['sequence'][:] += 1
    s, _, mask = e.observe()
    assert not s[:, 2].any() and (e.target == 0).all() and (e.pending == 0).all()
    assert (mask.sum(1) == 1).all()


@pytest.mark.parametrize('condition', ['navigation_shift', 'bursty_gap', 'combined_fault'])
def test_bt_echo_pair_and_no_closed_gate_dispatch_under_new_faults(condition):
    s, c, t = resources()
    class Echo(Agent):
        def choose(self, obs, bt, *, sample=False):
            return bt.copy(), np.zeros(len(bt)), np.zeros(len(bt))
    a, _, audit = rollout(Agent('bt'), [131, 137], t, c, s, condition=condition)
    b, _, _ = rollout(Echo('echo'), [131, 137], t, c, s, condition=condition)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert audit.get('closed_gate_dispatch', 0) == audit.get('mask_errors', 0) == 0
    assert not a['expired_intent_applies'].any() and not a['bad_heal'].any()


def intent():
    return dict(candidate_id=1, sequence=3, issued_s=2., ttl_s=2., candidate_version='v2')


@pytest.mark.parametrize('patch,kwargs,reason', [
    ({}, dict(now_s=5), 'expired_or_future_intent'),
    ({}, dict(now_s=1), 'expired_or_future_intent'),
    ({'candidate_version': 'v1'}, {}, 'candidate_version_changed'),
    ({'sequence': 2}, {}, 'duplicate_or_old_sequence'),
    ({}, dict(source_fresh=False), 'source_not_fresh'),
    ({'candidate_id': 7}, dict(legal_mask=np.array([True]*7+[False, True])), 'candidate_not_legal'),
])
def test_bt_receipt_rejects_expiry_sequence_version_and_illegality(patch, kwargs, reason):
    value = intent(); value.update(patch)
    args = dict(now_s=3., last_sequence=2, candidate_version='v2', legal_mask=np.ones(9, bool), source_fresh=True)
    args.update(kwargs); result = validate_intent(value, **args)
    assert not result['accepted'] and result['reason'] == reason and not result['actuation']


def test_valid_intent_receipt_is_read_only_and_shadow_version_check_precedes_inference():
    result = validate_intent(intent(), now_s=3., last_sequence=2, candidate_version='v2',
        legal_mask=np.ones(9, bool), source_fresh=True)
    assert result['accepted'] and not result['actuation']
    s, _, _ = resources(); model = SignalPolicy()
    ledger = UCSourceLedger(session_id='synthetic', sentry_id=7, radar_id=9, byte_order='little')
    runtime = RobustShadow({k: v.detach().numpy() for k, v in model.state_dict().items()}, s, ledger,
                            map_hash='synthetic-map', candidate_version='v2')
    result = runtime.recommend(dict(candidate_version='v1'))
    assert result['candidate_id'] is None and result['reason'] == 'candidate_version_changed'


def test_ppo_update_on_aligned_reward_is_finite():
    s, c, t = resources(); s = variant_settings(s, 'aligned'); s.update(ppo_epochs=1, ppo_minibatch=512)
    model = SignalPolicy()
    _, batch, _ = rollout(Agent('ppo', model), [131, 137], t, c, s, collect=True, condition='combined_fault')
    loss = ppo_update(model, torch.optim.Adam(model.parameters()), batch, s, np.random.default_rng(7))
    assert np.isfinite(loss).all()
