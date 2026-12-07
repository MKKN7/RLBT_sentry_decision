"""No-Torch frozen hashes, paired budgets, raw bonus and shadow gate checks."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

from rl_bt.uc_robust_shadow import load_robust_shadow, validate_intent
from rl_bt.uc_adaptive_observation import SCHEMA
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
    checks = {}
    checks['registered_sources'] = all(sha(p) == h for p, h in reg['sources'].items())
    checks['frozen_weights'] = all(sha(root/p) == h for p, h in frozen['weights'].items())
    checks['warmstart_weights'] = all(sha(p) == h for p, h in reg['previous_weights'].items())
    checks['frozen_inputs'] = all(sha(root/name) == frozen[key] for key, name in [
        ('registration_sha256', 'registration.json'), ('identities_sha256', 'identities.npz'),
        ('travel_sha256', 'travel.npy')])
    with np.load(root/'identities.npz') as f:
        train, dev, test = f['train'], f['dev'], f['test']
    checks['disjoint_splits'] = bool(not np.intersect1d(train, dev).size and not np.intersect1d(train, test).size
        and not np.intersect1d(dev, test).size and len(np.unique(test)) == len(test))
    previous = Path(reg['previous_weight_order'][0]).parents[1]
    with np.load(previous/'identities.npz') as f:
        checks['prior_final_not_reused'] = not bool(np.intersect1d(test, f['test']).size)
    pair_checks = {}
    for seed in reg['settings']['model_seeds']:
        with np.load(root/'models'/f'aligned_{seed}_identities.npz') as a, np.load(root/'models'/f'legacy_return_{seed}_identities.npz') as b:
            same = np.array_equal(a['batches'], b['batches'])
            training_only = np.isin(a['batches'], train).all() and np.isin(b['batches'], train).all()
        full = read(root/'models'/f'aligned_{seed}_training.json')
        core = read(root/'models'/f'legacy_return_{seed}_training.json')
        steps = lambda rows: sum(v['padded_steps'] for v in rows)
        pair_checks[str(seed)] = bool(same and training_only and steps(full) == steps(core)
            == reg['settings']['ppo_rounds']*reg['settings']['ppo_lanes']*210)
    checks['equal_sampling_budget_and_training_identity_schedule'] = all(pair_checks.values())
    fixture_path = Path('runs/uc_signal_policy_v1_20261206/numpy_export/received_fixture.npz')
    with np.load(fixture_path) as f:
        raw = {k[5:]: f[k].copy() for k in f.files if k.startswith('raw__')}
    bindings = {k: 'verified' for k in REQUIRED_BINDINGS+MAP_BINDINGS+PRESSURE_BINDINGS+SIGNAL_BINDINGS}
    default = read('configs/uc_robust_deployment_contract_v1.json')

    def ledger():
        result = UCSourceLedger(session_id='synthetic', sentry_id=7, radar_id=9, byte_order='little')
        result.set_radio_lock(True, at_ms=0)
        result.ingest(PacketReceipt('synthetic', 7, 'referee_self', 0x0204,
            struct.pack('<BHBBH', 0, 50, 0, 0, 50), 0, 0, 0))
        return result

    def envelope():
        return dict(profile='uc', robot_id=7, map_hash='synthetic-map', frame_id='map',
            candidate_ids=list(range(9)), raw={k: v.copy() for k, v in raw.items()},
            source_times={k: dict(sample_s=0., received_s=0., sequence=0) for k in TIMED_SOURCES},
            schema=SCHEMA, session_id='synthetic', observation_version='fixture-v1', candidate_version='fixture-v1')

    models = {}
    for seed in reg['settings']['model_seeds']:
        def runtime(selected, transform):
            return load_robust_shadow(root, seed, ledger(), map_hash='synthetic-map', candidate_version='fixture-v1',
                                         bindings=selected, field_to_map=transform)
        accepted = runtime(bindings, np.eye(3)).recommend(envelope())
        closed = runtime(default['bindings'], None).recommend(envelope())
        item = envelope(); item['raw']['now_s'] = np.asarray(3.)
        stale = runtime(bindings, np.eye(3)).recommend(item)
        repeat = runtime(bindings, np.eye(3)); repeat.recommend(envelope())
        duplicate = repeat.recommend(envelope())
        wrong = envelope(); wrong['candidate_version'] = 'old-registry'
        wrong_result = runtime(bindings, np.eye(3)).recommend(wrong)
        models[str(seed)] = dict(passed=wrong_result.get('candidate_id') is None and accepted.get('candidate_id') is not None and closed.get('candidate_id') is None
            and stale.get('reason', '').startswith('stale_source:') and duplicate.get('candidate_id') is None
            and all(not v.get('dispatch_allowed', False) for v in (accepted, closed, stale, duplicate)),
            synthetic_verified_choice=accepted.get('candidate_id'), default_choice=closed.get('candidate_id'),
            stale_reason=stale.get('reason'), raw_attack_semantics=accepted.get('raw_attack_semantics'))
    checks['shadow_cases'] = all(v['passed'] for v in models.values())
    base = dict(candidate_id=1, sequence=3, issued_s=2., ttl_s=2., candidate_version='v2')
    defaults = dict(now_s=3., last_sequence=2, candidate_version='v2', legal_mask=np.ones(9, bool), source_fresh=True)
    cases = {}
    for name, patch, args in [
        ('fresh', {}, {}), ('expired', {}, dict(now_s=6.)),
        ('future', {}, dict(now_s=1.)), ('repeated', dict(sequence=2), {}),
        ('wrong_registry', dict(candidate_version='v1'), {}),
        ('closed_source', {}, dict(source_fresh=False)),
        ('route_revoked', {}, dict(legal_mask=np.zeros(9, bool)))]:
        item, options = dict(base), dict(defaults); item.update(patch); options.update(args)
        cases[name] = validate_intent(item, **options)
    checks['adoption_fault_matrix'] = cases['fresh']['accepted'] and all(
        not v['accepted'] and not v['actuation'] for k, v in cases.items() if k != 'fresh')
    checks['default_contract_closed'] = not default['dispatch_enabled'] and all(v != 'verified' for v in default['bindings'].values())
    checks['no_torch_import'] = not any(k == 'torch' or k.startswith('torch.') for k in sys.modules)
    result = dict(passed=all(checks.values()), checks=checks, models=models, paired_training_schedules=pair_checks,
        adoption_fault_matrix=cases,
        real_recording_alignment=False, deployment='shadow_only', simulated_verified_bindings_only=True,
        delivery_sources={p: sha(p) for p in ['rl_bt/uc_robust_shadow.py', __file__]})
    (root/'delivery_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise ValueError('Robust delivery verification failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trained', type=Path, required=True)
    verify(p.parse_args().trained)
