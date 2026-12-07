"""Recheck frozen hashes and actual NumPy source-ledger inference without Torch."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

from rl_bt.uc_signal_shadow import SignalShadow, SCHEMA
from rl_bt.uc_source_ledger import UCSourceLedger, PacketReceipt
from rl_bt.uc_signal_observation import SIGNAL_BINDINGS
from rl_bt.uc_pressure_observation import EXTRA_BINDINGS as PRESSURE_BINDINGS
from rl_bt.uc_selector_shadow import EXTRA_BINDINGS as MAP_BINDINGS
from rl_bt.uc_tempo_observation import REQUIRED_BINDINGS
from rl_bt.uc_tempo_source_gate import TIMED_SOURCES


def verify(root):
    read = lambda p: json.loads(Path(p).read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    reg, frozen = read(root/'registration.json'), read(root/'frozen_selection.json')
    envelope = read(root/'evaluation_envelope.json')
    checks = {}
    def hashes(name, values, base=Path('.')):
        checks[name] = all(sha(base/p) == h for p, h in values.items())
    hashes('registered_sources', reg['sources'])
    hashes('frozen_sources', frozen['sources'])
    hashes('weights', frozen['weights'], root)
    hashes('warmstart_weights', reg['previous_weights'])
    hashes('report_sources', envelope['reporting_sources'])
    hashes('frozen_inputs', {
        'registration.json': frozen['registration_sha256'], 'identities.npz': frozen['identities_sha256'],
        'travel.npy': frozen['travel_sha256'], 'frozen_selection.json': envelope['frozen_selection_sha256'],
        'bc_submissions.npz': envelope['dataset_sha256'], 'dataset_manifest.json': envelope['dataset_manifest_sha256']}, root)
    previous = Path(reg['previous_weight_order'][0]).parents[1]
    old = read(previous/'frozen_selection.json')
    hashes('previous_sources', old['sources']); hashes('previous_weights', old['weights'], previous)
    with np.load(root/'identities.npz') as f:
        train, dev, test = f['train'], f['dev'], f['test']
    checks['disjoint_splits'] = bool(not np.intersect1d(train, dev).size and not np.intersect1d(train, test).size
                                     and not np.intersect1d(dev, test).size and len(np.unique(test)) == len(test))
    with np.load(root/'numpy_export/received_fixture.npz') as f:
        raw = {k[5:]: f[k].copy() for k in f.files if k.startswith('raw__')}
        signal = {k[8:]: f[k].copy() for k in f.files if k.startswith('signal__')}
    bindings = {k: 'verified' for k in REQUIRED_BINDINGS+MAP_BINDINGS+PRESSURE_BINDINGS+SIGNAL_BINDINGS}
    closed_contract = read('configs/uc_signal_deployment_contract_v1.json')

    def ledger():
        store = UCSourceLedger(session_id='synthetic', sentry_id=7, radar_id=9, byte_order='little')
        store.set_radio_lock(True, at_ms=0)
        store.ingest(PacketReceipt('synthetic', 7, 'referee_self', 0x0204,
            struct.pack('<BHBBH', *signal['own_buff'][0].astype(int)), 0, 0, 0))
        status = signal['radar_status'][0].astype(int)
        store.ingest(PacketReceipt('synthetic', 9, 'radar_regular', 0x020E,
            struct.pack('<BB3H', int(status[0]) | (int(status[1]) << 2) | (int(status[2]) << 3), 0, 0, 0, 0), 0, 0, 0))
        words = np.zeros(12, int)
        for xy, slot in zip(np.rint(signal['enemy_xy'][0]*100).astype(int), (0, 4, 6, 10)):
            words[slot:slot+2] = xy
        store.ingest(PacketReceipt('synthetic', 9, 'radar_wireless', 0x0A01, struct.pack('<12H', *words), 0, 0, 0))
        payload = bytearray(47)
        for buff, offset in zip(signal['enemy_buffs'][0].astype(int), (0, 14, 21, 28)):
            struct.pack_into('<BHBBH', payload, offset, *buff)
        payload[35] = 1
        store.ingest(PacketReceipt('synthetic', 9, 'radar_wireless', 0x0A05, bytes(payload), 0, 0, 0))
        return store

    def observation():
        return dict(profile='uc', robot_id=7, map_hash='synthetic-map', frame_id='map', candidate_ids=list(range(9)),
            raw={k: v.copy() for k, v in raw.items()}, source_times={
                k: dict(sample_s=0., received_s=0., sequence=0) for k in TIMED_SOURCES},
            schema=SCHEMA, session_id='synthetic', observation_version='smoke-v1', candidate_version='smoke-v1')

    models = {}
    for seed in reg['settings']['model_seeds']:
        def adapter(selected_bindings, transform):
            return SignalShadow.from_export(root, seed, ledger(), map_hash='synthetic-map',
                                            bindings=selected_bindings, field_to_map=transform)
        fresh = adapter(bindings, np.eye(3)).recommend(observation())
        closed = adapter(closed_contract['bindings'], None).recommend(observation())
        stale_observation = observation(); stale_observation['raw']['now_s'] = np.asarray(3.)
        stale = adapter(bindings, np.eye(3)).recommend(stale_observation)
        repeat = adapter(bindings, np.eye(3)); repeat.recommend(observation()); duplicate = repeat.recommend(observation())
        passed = (fresh.get('candidate_id') is not None and closed.get('candidate_id') is None
                  and stale.get('intent') is None and stale.get('reason', '').startswith('stale_source:')
                  and duplicate.get('candidate_id') is None
                  and all(not v.get('dispatch_allowed', False) for v in (fresh, closed, stale, duplicate)))
        models[str(seed)] = dict(passed=passed, fresh_choice=fresh.get('candidate_id'),
            default_contract_choice=closed.get('candidate_id'), stale_reason=stale.get('reason'),
            signal_features_consumed=fresh.get('signal_features_consumed'))
    checks['numpy_source_cases'] = all(v['passed'] for v in models.values())
    checks['default_contract_closed'] = not closed_contract['dispatch_enabled'] and all(v != 'verified' for v in closed_contract['bindings'].values())
    checks['no_torch_import'] = not any(k == 'torch' or k.startswith('torch.') for k in sys.modules)
    result = dict(passed=all(checks.values()), checks=checks, models=models,
        live_recording_alignment=False, simulated_verified_bindings_only=True,
        current_contract_prevents_formal_dispatch=True, source_sha256=sha(__file__))
    (root/'delivery_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    if not result['passed']: raise ValueError('Signal delivery check failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trained', type=Path, required=True)
    verify(p.parse_args().trained)
