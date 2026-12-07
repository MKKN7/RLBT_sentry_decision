"""Verify frozen UC artifacts and run the exported shadow without importing Torch.

The fixture is a synthetic received observation, never an action label or a
claim that ROS source bindings have been verified on a robot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from rl_bt.uc_pressure_observation import EXTRA_BINDINGS as PRESSURE_BINDINGS
from rl_bt.uc_pressure_shadow import PressureShadow
from rl_bt.uc_selector_shadow import EXTRA_BINDINGS as MAP_BINDINGS
from rl_bt.uc_tempo_observation import REQUIRED_BINDINGS


def verify(root):
    root = Path(root)
    checks = {}

    def read(path):
        return json.loads(Path(path).read_text())

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def check_hashes(name, mapping, base=Path('.')):
        failures = [str(base / p) for p, expected in mapping.items()
                    if sha(base / p) != expected]
        checks[name] = not failures
        if failures:
            raise ValueError(f'{name}: changed files {failures}')

    reg = read(root / 'registration.json')
    frozen = read(root / 'frozen_selection.json')
    envelope = read(root / 'evaluation_envelope.json')
    check_hashes('learning_sources', frozen['sources'])
    check_hashes('new_weights', frozen['weights'], root)
    check_hashes('warmstart_weights', reg['previous_weights'])
    check_hashes('frozen_inputs', {
        'registration.json': frozen['registration_sha256'],
        'identities.npz': frozen['identities_sha256'],
        'travel.npy': frozen['travel_sha256'],
        'frozen_selection.json': envelope['frozen_selection_sha256'],
        'dataset_manifest.json': envelope['dataset_manifest_sha256'],
        'bc_submissions.npz': envelope['dataset_sha256'],
        'perimeter_ablation_registration.json': envelope['perimeter_registration_sha256'],
    }, root)
    check_hashes('evaluation_sources', envelope['reporting_and_ablation_sources'])
    check_hashes('registered_config', {
        'configs/uc_pressure_styles_v1.json': reg['config_sha256']})
    prepared = Path(reg['prepared'])
    check_hashes('geometry_manifest', {'manifest.json': reg['geometry_preparation_sha256']}, prepared)
    geometry = read(prepared / 'manifest.json')
    check_hashes('geometry_outputs', geometry['output_sha256'], prepared)
    check_hashes('geometry_sources', geometry['source_sha256'])
    check_hashes('unchanged_uc_mesh', {
        'assets/navigation_reference/uc_original/field.stl': geometry['mesh_sha256']})
    previous = Path(reg['previous_weight_order'][0]).parents[1]
    old = read(previous / 'evaluation_envelope.json')
    check_hashes('previous_frozen_artifacts', old['files'], previous)
    check_hashes('previous_frozen_sources', old['sources'])
    with np.load(root / 'identities.npz') as f:
        train, dev, test = f['train'], f['dev'], f['test']
    checks['disjoint_splits'] = bool(
        not np.intersect1d(train, dev).size and not np.intersect1d(train, test).size
        and not np.intersect1d(dev, test).size and len(np.unique(test)) == len(test))

    fixture = root / 'numpy_export/shadow_observation_fixture.npz'
    with np.load(fixture, allow_pickle=False) as f:
        raw = {k: f[k].copy() for k in f.files}
    bindings = {k: 'verified' for k in REQUIRED_BINDINGS + MAP_BINDINGS + PRESSURE_BINDINGS}
    models = {}
    for seed in reg['settings']['model_seeds']:
        def adapter():
            return PressureShadow.from_export(root, seed)
        fresh = adapter().recommend(raw, bindings=bindings, candidate_version='synthetic-smoke-v1')
        missing = adapter().recommend(raw, candidate_version='synthetic-smoke-v1')
        no_version = adapter().recommend(raw, bindings=bindings)
        stale_raw = {k: v.copy() for k, v in raw.items()}
        stale_raw['now_s'] = np.asarray(raw['now_s']) + 4
        stale = adapter().recommend(stale_raw, bindings=bindings, candidate_version='synthetic-smoke-v1')
        replay = adapter()
        replay.recommend(raw, bindings=bindings, candidate_version='synthetic-smoke-v1')
        duplicate = replay.recommend(raw, bindings=bindings, candidate_version='synthetic-smoke-v1')
        passed = (fresh['candidate_id'] is not None and bool(raw['mask'][0, fresh['candidate_id']])
                  and all(r['candidate_id'] is None for r in [missing, no_version, stale, duplicate])
                  and all(not r['dispatch_allowed'] for r in [fresh, missing, no_version, stale, duplicate]))
        models[str(seed)] = dict(passed=bool(passed), fresh_choice=fresh['candidate_id'],
                                 stale_choice=stale['candidate_id'], dispatch_allowed=False)
    checks['numpy_shadow_cases'] = all(v['passed'] for v in models.values())
    checks['no_torch_import'] = not any(k == 'torch' or k.startswith('torch.') for k in sys.modules)
    result = dict(passed=all(checks.values()), checks=checks, models=models,
                  fixture_sha256=sha(fixture), verification_source_sha256=sha(__file__),
                  fixture_scope='synthetic smoke only; verified binding strings are test inputs, not ROS evidence',
                  deployment='shadow_only', used_for_selection=False)
    (root / 'delivery_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise ValueError('UC pressure delivery verification failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trained', type=Path, required=True)
    verify(parser.parse_args().trained)
