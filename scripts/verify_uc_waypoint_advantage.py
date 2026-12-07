"""Verify data, source, weights and config before opening a fresh evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rl_bt.inspection_grouped_dataset import sha256
from scripts.prepare_uc_mission_course import write_json


def verify(trained, frozen, out):
    reg=json.loads((trained/'registration.json').read_text())
    complete=json.loads((trained/'complete.json').read_text())
    final=json.loads((frozen/'registration.json').read_text())
    prepared=Path(reg['prepared'])
    assert reg['config']==final['config'],'Training/final settings differ'
    assert reg['config_sha256']==final['config_sha256'],'Config hash differs'
    assert sha256(prepared/'manifest.json')==reg['prepared_manifest_sha256'],'Prepared manifest changed'
    manifest=json.loads((prepared/'manifest.json').read_text())
    checked={}
    for name,digest in manifest['outputs_sha256'].items():
        assert sha256(prepared/name)==digest,f'Prepared data changed: {name}'
        checked[str(prepared/name)]=digest
    assert sha256(frozen/'fresh_test_ids.npy')==final['scenario_ids_sha256'],'Fresh IDs changed'
    for record in [reg,final]:
        for name,digest in record['sources_sha256'].items():
            assert sha256(Path(name))==digest,f'Source changed: {name}'
            checked[name]=digest
    actual={p.name:sha256(p) for p in trained.glob('*.pt')}
    assert actual==complete['weights'],'Frozen weights changed'
    provenance=json.loads((trained/'data_provenance.json').read_text())
    assert sha256(trained/'simulated_option_returns.npz')==provenance['data_sha256'],'Training rows changed'
    assert provenance['historical_action_labels']==0 and provenance['tdt_training_rows']==0
    write_json(out,dict(passed=True,checked=checked,weights=actual,
        training_complete_sha256=sha256(trained/'complete.json'),
        training_data_sha256=provenance['data_sha256'],
        frozen_registration_sha256=sha256(frozen/'registration.json'),
        scope='read-only hash checks; no final rollout or outcome read'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['trained','frozen','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();verify(a.trained,a.frozen,a.out)
