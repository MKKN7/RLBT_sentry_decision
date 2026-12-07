import json

import pytest

from rl_bt.inspection_grouped_dataset import sha256
from scripts.verify_uc_waypoint_advantage import verify


def setup_artifacts(root):
    prepared=root/'prepared';trained=root/'trained';frozen=root/'frozen'
    for p in [prepared,trained,frozen]:p.mkdir()
    def put(path,value):path.write_text(json.dumps(value))
    (prepared/'config.json').write_text('{}')
    put(prepared/'manifest.json',dict(outputs_sha256={'config.json':sha256(prepared/'config.json')}))
    (frozen/'fresh_test_ids.npy').write_bytes(b'fixture identity bytes; never loaded as outcomes')
    (trained/'1.pt').write_bytes(b'fixture frozen weight bytes')
    (trained/'simulated_option_returns.npz').write_bytes(b'fixture simulated return bytes')
    put(trained/'data_provenance.json',dict(data_sha256=sha256(trained/'simulated_option_returns.npz'),
                                         historical_action_labels=0,tdt_training_rows=0))
    put(trained/'complete.json',dict(weights={'1.pt':sha256(trained/'1.pt')}))
    reg=dict(config={'version':1},config_sha256='fixture-config-hash',sources_sha256={})
    put(trained/'registration.json',dict(reg,prepared=str(prepared),
        prepared_manifest_sha256=sha256(prepared/'manifest.json')))
    put(frozen/'registration.json',dict(reg,scenario_ids_sha256=sha256(frozen/'fresh_test_ids.npy')))
    return prepared,trained,frozen


def test_verification_records_intact_frozen_inputs_without_outcome_access(tmp_path):
    _,trained,frozen=setup_artifacts(tmp_path)
    output=tmp_path/'verified.json'
    verify(trained,frozen,output)
    assert json.loads(output.read_text())['passed'] is True


@pytest.mark.parametrize('target',['weight','prepared','split','training_data','config'])
def test_verification_rejects_replaced_data_weights_or_mismatched_registration(tmp_path,target):
    prepared,trained,frozen=setup_artifacts(tmp_path)
    if target=='weight':(trained/'1.pt').write_bytes(b'replaced')
    if target=='prepared':(prepared/'config.json').write_text('{"replaced":true}')
    if target=='split':(frozen/'fresh_test_ids.npy').write_bytes(b'replaced')
    if target=='training_data':(trained/'simulated_option_returns.npz').write_bytes(b'replaced')
    if target=='config':
        path=frozen/'registration.json';value=json.loads(path.read_text());value['config']={'version':2}
        path.write_text(json.dumps(value))
    with pytest.raises(AssertionError):verify(trained,frozen,tmp_path/'verified.json')
