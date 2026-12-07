from copy import deepcopy
import json
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from rl_bt.uc_pressure_learning import PressurePolicy
from rl_bt.uc_signal_learning import SignalEnv, SignalPolicy, ReceiptQueues, WIDTHS
from rl_bt.uc_signal_observation import encode_signals, signals_from_ledger, SIGNAL_BINDINGS
from rl_bt.uc_signal_shadow import SignalShadow, SCHEMA
from rl_bt.uc_source_ledger import UCSourceLedger, PacketReceipt
from rl_bt.uc_pressure_observation import EXTRA_BINDINGS as PRESSURE_BINDINGS
from rl_bt.uc_selector_shadow import EXTRA_BINDINGS as MAP_BINDINGS
from rl_bt.uc_tempo_observation import REQUIRED_BINDINGS
from rl_bt.uc_tempo_source_gate import TIMED_SOURCES
from scripts.train_uc_signal_policy import rollout
from scripts.uc_selector_experiment import Agent, ppo_update

torch.set_num_threads(2)


def resources():
    root = Path('runs/uc_pressure_styles_v1_20261206')
    reg = json.loads((root/'registration.json').read_text())
    settings = reg['settings']; settings.update(json.loads(Path('configs/uc_signal_policy_v1.json').read_text()))
    return settings, reg['course'], np.load(root/'travel.npy')


def env(seeds=(131, 137), **kwargs):
    s, c, t = resources()
    return SignalEnv(seeds, t, c, s, **kwargs)


def test_signal_dimensions_and_encoder_shared_without_true_plans():
    e = env(); obs = e.observe()
    encoded = encode_signals(e.raw_observation, e.geometry, np.asarray(e.settings['stations']['xy'])[:9])
    assert obs[0].shape == (2, 55) and obs[1].shape == (2, 9, 33)
    assert all(np.array_equal(a, b) for a, b in zip(obs, encoded.tensors()))
    assert not any('plan' in k or 'future' in k for k in e.raw_observation)


def test_warmstart_appended_inputs_do_not_change_old_function():
    torch.manual_seed(9); old = PressurePolicy(); new = SignalPolicy(); new.load_pressure(old.state_dict())
    s = torch.randn(3, 55); c = torch.randn(3, 9, 33); m = torch.ones(3, 9, dtype=torch.bool)
    a, v, _ = old(s[:, :34], c[:, :, :27], m); b, w, _ = new(s, c, m)
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(v, w, atol=1e-6)


def test_hidden_buff_and_entity_plan_changes_do_not_rewrite_received_obs():
    e = env(); before = tuple(x.copy() for x in e.observe())
    e.own_buffs[:] = [0, 200, 0, 100, 200]
    e.enemy_buffs[:] = 0; e.agents.plan[:] = 3
    after = e.observe()
    assert all(np.array_equal(a, b) for a, b in zip(before, after))


def test_separate_receipts_age_independently_and_clear_only_radio_epoch():
    s, _, _ = resources(); q = ReceiptQueues([131], s, 'mixed')
    q.lock_plan[1, 0] = False; q.lock_plan[2:, 0] = True
    for key in WIDTHS: q.delays[key][:] = 0
    values = {k: np.ones((1, width)) for k, width in WIDTHS.items()}
    q.issue(0, values); a = q.receive(0)
    assert a['positions']['valid'][0] and a['own_buff']['valid'][0]
    b = q.receive(2)
    assert not b['positions']['valid'][0] and b['own_buff']['valid'][0]
    q.issue(1, values); q.delays['positions'][2, 0] = 3
    q.issue(2, values); c = q.receive(4)
    assert not c['positions']['valid'][0] and c['own_buff']['valid'][0]
    assert q.rejected_epoch[0] > 0


def test_late_old_packet_cannot_replace_newer_source_sample():
    s, _, _ = resources(); q = ReceiptQueues([131], s, 'mixed')
    for key in WIDTHS: q.delays[key][:] = 0
    q.ttl['self'] = 4; q.delays['self'][0, 0] = 3
    values = {k: np.zeros((1, width)) for k, width in WIDTHS.items()}
    q.issue(0, values); q.receive(0)
    values['self'][:] = 200; q.issue(1, values)
    assert q.receive(2)['self']['value'][0, 0] == 200
    assert q.receive(4)['self']['value'][0, 0] == 200 and q.rejected_old[0] > 0


def test_fault_conditions_preserve_other_source_delay_plans():
    s, _, _ = resources()
    mixed = ReceiptQueues([131, 137], s, 'mixed')
    radio = ReceiptQueues([131, 137], s, 'radio_gap')
    referee = ReceiptQueues([131, 137], s, 'referee_gap')
    assert all(np.array_equal(mixed.delays[k], radio.delays[k]) for k in WIDTHS)
    assert all(np.array_equal(mixed.delays[k], referee.delays[k]) for k in WIDTHS if k not in ('self', 'structures', 'control'))


def test_critical_source_invalidity_masks_all_new_dispatches():
    e = env(); e.signals['required_valid'][:, 2] = False
    s, _, m = e.observe()
    assert not s[:, 2].any() and m[:, 0].all() and (m.sum(1) == 1).all()
    with pytest.raises(ValueError): e.step(np.ones(2, int), np.zeros(2, int))


def test_buff_unknown_or_high_multiplier_denies_pressure_but_keeps_recovery():
    e = env(); e.signals['own_buff_valid'][:] = False
    _, _, m = e.observe(); assert not m[:, [1, 2, 3, 8]].any()
    e.signals['own_buff_valid'][:] = True; e.signals['own_buff'][:] = [0, 50, 25, 100, 200]
    e.target[:] = 1; e.pending[:] = 2; e.remaining[:] = 5
    _, _, m = e.observe()
    assert (e.target == 0).all() and (e.pending == 0).all() and not m[:, [1, 2, 3, 8]].any()
    e.cached_hp[:] = 100; e.hp[:] = 100
    _, _, m = e.observe(); assert m[:, 7].all() and (m.sum(1) == 1).all()


def test_independent_navigation_failure_cancels_during_referee_gap():
    e = env(); e.target[:] = 1; e.pending[:] = 1; e.remaining[:] = 10
    e.age[:] = 6; e.signals['required_valid'][:, 0] = False
    e.cached_block[:, 1] = True; e.receipts['navigation']['sequence'][:] += 1
    _, _, m = e.observe()
    assert (e.target == 0).all() and (e.pending == 0).all() and (m.sum(1) == 1).all()


def staged(attack=100, defense=0, vulnerability=0):
    e = env((131,)); e.target[:] = 1; e.remaining[:] = 0; e.rate[:] = 100
    e.own_buffs[0, 0] = [0, 50, defense, vulnerability, attack]
    e.signals['own_buff'][0] = e.own_buffs[0, 0]
    e.signals['own_buff_valid'][:] = True
    return e


def test_received_buff_has_real_abstract_consequences_without_double_counting():
    a, b = staged(100), staged(200)
    for e in (a, b):
        e.observe(); e.step(np.array([1]), np.array([0]))
    assert b.outpost[0] < a.outpost[0]
    protected, exposed = staged(defense=50), staged(vulnerability=40)
    for e in (protected, exposed):
        e.observe(); e.step(np.array([1]), np.array([0]))
    assert exposed.hp[0] < protected.hp[0]


def test_no_buff_free_healing_outside_base_and_terminal_results_freeze():
    e = staged(); e.hp[:] = 200; e.cached_hp[:] = 200
    e.own_buffs[:, :, 0] = 20
    e.observe(); e.step(np.array([1]), np.array([0]))
    assert e.hp[0] <= 200 and not e.bad_heal.any()
    e.outpost[:] = 0; e.cached_out[:] = 0; e.base[:] = 0; e.done[:] = True
    before = e.results()['base_difference'].copy()
    for _ in range(5):
        a, p = e.teacher(); e.step(a, p)
    assert np.array_equal(before, e.results()['base_difference'])


def test_full_rollout_and_ppo_have_no_mask_errors_or_nonfinite_updates():
    s, c, t = resources(); s.update(ppo_epochs=1, ppo_minibatch=512)
    class Echo(Agent):
        def choose(self, obs, bt, *, sample=False): return bt.copy(), np.zeros(len(bt)), np.zeros(len(bt))
    one, _, audit = rollout(Agent('bt'), [131, 137], t, c, s)
    two, _, _ = rollout(Echo('echo'), [131, 137], t, c, s)
    assert all(np.array_equal(one[k], two[k]) for k in one)
    assert audit['mask_errors'] == audit['closed_gate_dispatch'] == 0
    model = SignalPolicy()
    _, batch, _ = rollout(Agent('ppo', model), [131, 137], t, c, s, collect=True)
    assert np.isfinite(ppo_update(model, torch.optim.Adam(model.parameters()), batch, s, np.random.default_rng(1))).all()


def test_radio_and_own_buff_features_are_zeroed_when_old_not_relabelled_as_clear():
    e = env(); e.observe()
    e.signals['own_buff_age_s'][:] = 4
    e.signals['position_age_s'][:] = 4; e.signals['enemy_buff_age_s'][:] = 4
    s, c, _ = e.observe()
    assert not s[:, 34:40].any() and not c[:, :, 27:30].any()
    assert (s[:, 40] > 0).all() and (c[:, :, 30] > 0).all()


def test_ledger_and_numpy_adapter_share_observation_contract_and_gates():
    e = env((131,)); e.observe()
    ledger = UCSourceLedger(session_id='smoke', sentry_id=7, radar_id=9, byte_order='little')
    ledger.set_radio_lock(True, at_ms=0)
    own = e.signals['own_buff'][0].astype(int)
    ledger.ingest(PacketReceipt('smoke', 7, 'referee_self', 0x0204, struct.pack('<BHBBH', *own), 0, 0, 0))
    status = e.signals['radar_status'][0].astype(int)
    ledger.ingest(PacketReceipt('smoke', 9, 'radar_regular', 0x020E,
        struct.pack('<BB3H', int(status[0]) | (int(status[1]) << 2) | (int(status[2]) << 3), 0, 0, 0, 0), 0, 0, 0))
    rows = e.signals['enemy_xy'][0]*100; words = np.zeros(12, int)
    for point, slot in zip(rows.astype(int), (0, 4, 6, 10)): words[slot:slot+2] = point
    ledger.ingest(PacketReceipt('smoke', 9, 'radar_wireless', 0x0A01, struct.pack('<12H', *words), 0, 0, 0))
    payload = bytearray(47)
    for buff, offset in zip(e.signals['enemy_buffs'][0].astype(int), (0, 14, 21, 28)):
        struct.pack_into('<BHBBH', payload, offset, *buff)
    payload[35] = 1
    ledger.ingest(PacketReceipt('smoke', 9, 'radar_wireless', 0x0A05, bytes(payload), 0, 0, 0))
    snapshot = ledger.snapshot(at_ms=0)
    normalized = signals_from_ledger(snapshot, required_age_s=[0]*4, required_valid=[True]*4, field_to_map=np.eye(3))
    without_map = signals_from_ledger(snapshot, required_age_s=[0]*4, required_valid=[True]*4)
    assert not without_map['position_valid'][0]
    bindings = {k: 'verified' for k in REQUIRED_BINDINGS+MAP_BINDINGS+PRESSURE_BINDINGS+SIGNAL_BINDINGS}
    model = SignalPolicy(); weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    runtime = SignalShadow(weights, e.settings, ledger, map_hash='smoke-map', bindings=bindings, field_to_map=np.eye(3))
    raw = deepcopy(e.raw_observation); raw['signals'] = normalized
    encoded = encode_signals(raw, e.geometry, np.asarray(e.settings['stations']['xy'])[:9], bindings=bindings)
    with torch.no_grad(): expected, _, _ = model(*[torch.as_tensor(x) for x in encoded.tensors()])
    result = runtime.recommend(dict(profile='uc', robot_id=7, map_hash='smoke-map', frame_id='map',
        candidate_ids=list(range(9)), raw=raw, source_times={
            k: dict(sample_s=0., received_s=0., sequence=0) for k in TIMED_SOURCES},
        schema=SCHEMA, session_id='smoke', observation_version='v1', candidate_version='v1'))
    assert result['candidate_id'] == int(expected.argmax(1)[0])
    assert not result['dispatch_allowed'] and result['signal_features_consumed']
