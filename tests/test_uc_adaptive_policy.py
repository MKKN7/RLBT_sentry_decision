from copy import deepcopy
import json
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from rl_bt.uc_adaptive_learning import AdaptiveEnv, ScreeningAgents
from rl_bt.uc_adaptive_observation import (SCHEMA, ReceivedRiskHistory, effective_signals,
                                            encode_adaptive, model_inputs)
from rl_bt.uc_adaptive_shadow import AdaptiveShadow
from rl_bt.uc_adaptive_export import load_adaptive_shadow
from rl_bt.uc_pressure_observation import EXTRA_BINDINGS as PRESSURE_BINDINGS
from rl_bt.uc_selector_shadow import EXTRA_BINDINGS as MAP_BINDINGS
from rl_bt.uc_signal_learning import SignalPolicy
from rl_bt.uc_signal_observation import SIGNAL_BINDINGS, signals_from_ledger
from rl_bt.uc_source_ledger import UCSourceLedger, PacketReceipt
from rl_bt.uc_tempo_observation import REQUIRED_BINDINGS
from rl_bt.uc_tempo_source_gate import TIMED_SOURCES
from scripts.train_uc_adaptive_policy import rollout, ppo_update, selection_key
from scripts.uc_selector_experiment import Agent

torch.set_num_threads(2)


def resources():
    root = Path('runs/uc_signal_policy_v1_20261206')
    reg = json.loads((root/'registration.json').read_text())
    settings = reg['settings']; settings.update(json.loads(Path('configs/uc_adaptive_policy_v1.json').read_text()))
    return settings, reg['course'], np.load(root/'travel.npy')


def environment(seeds=(131, 137), condition='mixed'):
    s, c, t = resources()
    return AdaptiveEnv(seeds, t, c, s, condition=condition)


def test_official_zero_bonus_is_nominal_and_50_bonus_is_150_effective():
    e = environment(); raw = deepcopy(e.signals)
    raw['own_buff'][:, 4] = [0, 50]
    raw['enemy_buffs'][:, :, 4] = 0
    converted = effective_signals(raw)
    assert np.array_equal(converted['own_buff'][:, 4], [100, 150])
    assert (converted['enemy_buffs'][:, :, 4] == 100).all()
    assert np.array_equal(raw['own_buff'][:, 4], [0, 50])
    assert np.array_equal(converted['own_buff'][:, 1], raw['own_buff'][:, 1])


def test_simulated_wire_and_encoder_share_bonus_mapping_without_mutation():
    e = environment(); obs = e.observe()
    assert set(np.unique(e.signals['own_buff'][:, 4])).issubset({0., 50., 100.})
    assert np.allclose(e.signals['own_buff'][:, 4]+100, e.own_buffs[0, :, 4])
    shared = encode_adaptive(e.raw_observation, e.geometry, np.asarray(e.settings['stations']['xy'])[:9])
    assert all(np.array_equal(a, b) for a, b in zip(obs, shared.tensors()))
    assert obs[0].shape == (2, 55) and obs[1].shape == (2, 9, 33)


def test_received_risk_history_duplicates_gap_and_reverse_timestamp():
    h = ReceivedRiskHistory(1)
    v = np.full((1, 9), .2); valid = np.ones((1, 9), bool)
    assert not h.update(v, valid, np.zeros((1, 9)), 0).any()
    trend = h.update(v+.3, valid, np.full((1, 9), 2), 2)
    assert np.allclose(trend, .3)
    assert np.array_equal(trend, h.update(v+.3, valid, np.full((1, 9), 2), 2))
    assert not h.update(v, ~valid, np.full((1, 9), 2), 6).any()
    assert not h.update(v, valid, np.full((1, 9), 8), 8).any()
    with pytest.raises(ValueError, match='backwards'):
        h.update(v, valid, np.full((1, 9), 7), 8)


def test_hidden_screen_plan_cannot_rewrite_received_observation():
    e = environment(condition='perimeter_shift')
    obs = tuple(v.copy() for v in e.observe())
    e.agents.screen[:] = 3; e.own_buffs[1:] = [0, 200, 0, 100, 200]
    e.agents.plan[:] = 0
    assert all(np.array_equal(a, b) for a, b in zip(obs, e.observe()))


def test_core_control_masks_new_features_without_changing_candidates_or_gate():
    e = environment(); original = e.observe(); limited = model_inputs(original, 'core')
    assert not limited[0][:, 34:].any() and not limited[1][:, :, 27:].any()
    assert np.array_equal(limited[0][:, :34], original[0][:, :34])
    assert np.array_equal(limited[1][:, :, :27], original[1][:, :, :27])
    assert np.array_equal(limited[2], original[2])


def test_screening_remains_synthetic_entity_movement_and_keeps_noise_unchanged():
    settings, _, _ = resources()
    a = ScreeningAgents([131, 137], settings['stations'], settings, 'perimeter_shift')
    noise = a.noise.copy()
    for tick in range(45):
        a.advance(tick, np.full(2, 1000), np.full(2, 1000), np.ones(2, int), np.ones(2, bool))
    assert np.array_equal(noise, a.noise)
    assert a.switches.sum() > 0 and np.isfinite(a.weights).all()
    assert np.allclose(a.weights.sum(-1), 1)


def test_same_information_bt_echo_and_small_ppo_update():
    settings, course, travel = resources(); settings.update(ppo_epochs=1, ppo_minibatch=512)
    class Echo(Agent):
        def choose(self, obs, bt, *, sample=False):
            return bt.copy(), np.zeros(len(bt)), np.zeros(len(bt))
    one, _, audit = rollout(Agent('bt'), [131, 137], travel, course, settings, condition='perimeter_shift')
    two, _, _ = rollout(Echo('echo'), [131, 137], travel, course, settings, condition='perimeter_shift')
    assert all(np.array_equal(one[k], two[k]) for k in one)
    assert audit.get('mask_errors', 0) == audit.get('closed_gate_dispatch', 0) == 0
    assert audit['nonzero_received_trend_frames'] > 0
    model = SignalPolicy()
    _, batch, _ = rollout(Agent('ppo', model), [131, 137], travel, course, settings, collect=True)
    metrics = ppo_update(model, torch.optim.Adam(model.parameters()), batch, settings, np.random.default_rng(7))
    assert np.isfinite(metrics).all()


def test_no_free_healing_and_low_hp_return_gate():
    e = environment(); e.hp[:] = 100; e.cached_hp[:] = 100
    _, _, mask = e.observe()
    assert mask[:, 7].all() and (mask.sum(1) == 1).all()
    assert not e.bad_heal.any()
    with pytest.raises(ValueError):
        e.step(np.ones(2, int), np.zeros(2, int))


def test_selection_penalizes_regression_in_guard_even_when_mean_is_better():
    settings, _, _ = resources()
    bt = {c: dict(balanced_objective=.1, enemy_base_zero=.9, restricted_end_s=200,
                   bad_heal=0, gate_errors=0) for c in ['mixed', 'opponent_guard']}
    a, b = deepcopy(bt), deepcopy(bt)
    a['mixed']['balanced_objective'] = .2; a['opponent_guard']['balanced_objective'] = .09
    b['mixed']['balanced_objective'] = .12; b['opponent_guard']['balanced_objective'] = .101
    assert selection_key(b, bt, settings) > selection_key(a, bt, settings)


def ledger_for(e):
    ledger = UCSourceLedger(session_id='synthetic', sentry_id=7, radar_id=9, byte_order='little')
    ledger.set_radio_lock(True, at_ms=0)
    own = e.signals['own_buff'][0].astype(int); own[4] = 50
    ledger.ingest(PacketReceipt('synthetic', 7, 'referee_self', 0x0204, struct.pack('<BHBBH', *own), 0, 0, 0))
    return ledger


def test_numpy_shadow_uses_raw_bonus_contract_and_default_binding_rejection():
    e = environment((131,)); e.observe(); ledger = ledger_for(e)
    model = SignalPolicy(); weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    raw = deepcopy(e.raw_observation)
    signals = signals_from_ledger(ledger.snapshot(at_ms=0), required_age_s=[0]*4,
        required_valid=[True]*4, field_to_map=np.eye(3))
    bindings = {k: 'verified' for k in REQUIRED_BINDINGS+MAP_BINDINGS+PRESSURE_BINDINGS+SIGNAL_BINDINGS}
    encoded = encode_adaptive(dict(raw, signals=signals, risk_trend=np.zeros((1, 9))),
        e.geometry, np.asarray(e.settings['stations']['xy'])[:9], bindings=bindings)
    assert encoded.state[0, 38] == .75
    with torch.no_grad():
        expected, _, _ = model(*[torch.as_tensor(x) for x in encoded.tensors()])
    envelope = dict(profile='uc', robot_id=7, map_hash='synthetic-map', frame_id='map', candidate_ids=list(range(9)),
        raw=raw, source_times={k: dict(sample_s=0., received_s=0., sequence=0) for k in TIMED_SOURCES},
        schema=SCHEMA, session_id='synthetic', observation_version='v1', candidate_version='v1')
    runtime = AdaptiveShadow(weights, e.settings, ledger, map_hash='synthetic-map', bindings=bindings, field_to_map=np.eye(3))
    result = runtime.recommend(envelope)
    assert result['candidate_id'] == int(expected.argmax(1)[0]) and not result['dispatch_allowed']
    default = json.loads(Path('configs/uc_signal_deployment_contract_v1.json').read_text())['bindings']
    runtime = AdaptiveShadow(weights, e.settings, ledger, map_hash='synthetic-map', bindings=default)
    assert runtime.recommend(envelope)['candidate_id'] is None
    envelope['schema'] = 'uc_signal_observation_v1'
    with pytest.raises(ValueError, match='schema'):
        runtime.recommend(envelope)


def test_export_loader_checks_source_and_weight_identity(tmp_path):
    import hashlib
    e = environment((131,)); ledger = ledger_for(e)
    weights = {k: v.detach().numpy() for k, v in SignalPolicy().state_dict().items()}
    export = tmp_path/'numpy_export'; export.mkdir(); (tmp_path/'models').mkdir()
    np.savez_compressed(export/'full_98103.npz', **weights)
    original = tmp_path/'models/full_98103.pt'; original.write_bytes(b'synthetic-weight-identity')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    sources = ['rl_bt/uc_adaptive_observation.py', 'rl_bt/uc_adaptive_shadow.py',
               'rl_bt/uc_signal_observation.py', 'rl_bt/uc_source_ledger.py', 'rl_bt/uc_selector_numpy.py']
    (tmp_path/'registration.json').write_text(json.dumps(dict(settings=e.settings, sources={p: sha(p) for p in sources})))
    check = dict(passed=True, models={'full_98103': dict(input_mode='full',
        export_sha256=sha(export/'full_98103.npz'), weight_sha256=sha(original))})
    (export/'verification.json').write_text(json.dumps(check))
    runtime = load_adaptive_shadow(tmp_path, 98103, ledger, map_hash='synthetic-map')
    assert isinstance(runtime, AdaptiveShadow)
    with pytest.raises(ValueError, match='full-input'):
        load_adaptive_shadow(tmp_path, 98107, ledger, map_hash='synthetic-map')
    original.write_bytes(b'changed')
    with pytest.raises(ValueError, match='weight changed'):
        load_adaptive_shadow(tmp_path, 98103, ledger, map_hash='synthetic-map')
