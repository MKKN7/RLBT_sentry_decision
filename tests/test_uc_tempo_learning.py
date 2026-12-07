import json
from pathlib import Path
import numpy as np
import pytest
import torch
from rl_bt.uc_tempo_learning import TempoEnv,TempoPolicy,tempo_reward
from rl_bt.match_state_replay import scoreboard


def make():
    cfg=json.loads(Path('configs/uc_tempo_course_v1.json').read_text())
    travel=np.full((9,9),10.);np.fill_diagonal(travel,0);travel[:,0]=0
    e=TempoEnv([1],travel,cfg)
    e.missing[:]=False;e.cue_missing[:]=False;e.risk[:]=0;e.cached_risk[:]=0
    e.requests[:]=False;e.cached_req[:]=False;e.home_rate[:]=0;e.intent_delay[:]=0
    return e


def step(e,a=0,p=0):e.observe();return e.step(np.array([a]),np.array([p]))


def reward(e,**changes):
    x=dict(out_delta=0.,enemy_base_delta=0.,own_base_delta=0.,hp_loss=0.,changed=False,spin=False,
           live=True,newly=False,enemy_zero=False,own_zero=False,now_s=100,base_difference=0.,
           control_difference=0.,control_delta=0.)
    x.update(changes);return tempo_reward(e.config,**x)


def test_equal_normalized_control_and_base_rewards():
    e=make();zero=reward(e)
    assert reward(e,enemy_base_delta=100)-zero==pytest.approx(reward(e,control_delta=4.2)-zero)
    assert reward(e,own_base_delta=100)-zero==pytest.approx(-(reward(e,enemy_base_delta=100)-zero))


def test_earlier_win_strictly_better_and_idle_costs_time():
    e=make()
    assert reward(e,newly=True,enemy_zero=True,now_s=80)>reward(e,newly=True,enemy_zero=True,now_s=300)
    assert reward(e)<0 and reward(e,live=False)==0


def test_no_200_second_artificial_base_gate():
    e=make();e.outpost[:]=e.cached_out[:]=0;e.root[:,8]=0
    step(e,8)
    assert e.t==2 and e.base[0]<10000


def test_delayed_proposal_keeps_eta_until_execution_and_can_be_revoked():
    e=make();e.intent_delay[:]=4
    step(e,1);assert e.target[0]==0 and e.pending[0]==1
    step(e,1);assert e.target[0]==0 and e.pending_due[0]==4
    step(e,1);assert e.target[0]==1 and e.pending[0]==0
    e=make();e.intent_delay[:]=4;step(e,1);e.cached_block[:,1]=True
    step(e,0);assert e.pending[0]==0 and e.target[0]==0


def test_low_hp_bypasses_simulated_discretionary_execution_delay():
    e=make();e.intent_delay[:]=4;e.hp[:]=e.cached_hp[:]=100
    step(e,7);assert e.target[0]==7 and e.remaining[0]<10


def test_missed_risk_detection_keeps_old_cue_with_validity():
    e=make();e.cached_risk[:,1]=.2;e.risk[1,:,1]=.9;e.cue_missing[1,:,1]=True
    step(e)
    _,c,_=e.observe()
    assert c[0,1,10]==pytest.approx(.2) and c[0,1,17]==0 and c[0,1,18]>0


def test_unknown_control_not_leaked_during_stream_gap():
    e=make();obs=[x.copy() for x in e.observe()]
    e.control_own[:]=200;e.control_enemy[:]=100
    for a,b in zip(obs,e.observe()):np.testing.assert_array_equal(a,b)


def test_teacher_cannot_use_unencoded_smoothing_memory():
    e=make();e.cached_out[:]=0;e.cached_req[:]=True;e.cached_home[:]=1500
    a=e.teacher();e.public_home_rate[:]=10000
    b=e.teacher()
    np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])


def test_official_timeout_still_uses_control_first():
    out=scoreboard('uc',elapsed_ms=420000,control=(1,2),damage=(100,0),remaining_hp=(400,400),base_hp=(9000,100))
    assert out.winner==1 and out.reason=='control'


def test_new_network_shapes():
    torch.set_num_threads(1);e=make();obs=e.observe()
    assert obs[0].shape==(1,32) and obs[1].shape==(1,9,19)
    a,p,v=TempoPolicy()(*(torch.as_tensor(x) for x in obs))
    assert a.shape==(1,9) and p.shape==(1,2) and v.shape==(1,)


def test_training_encoder_is_identical_to_shadow_adapter():
    from rl_bt.uc_tempo_observation import encode_tempo
    e=make();sim=e.observe();deployment=encode_tempo(e.raw_observation)
    for a,b in zip(sim,deployment.tensors()):np.testing.assert_array_equal(a,b)
    assert not deployment.dispatch_allowed[0] and deployment.missing_bindings


def test_source_acquisition_age_not_receive_time_and_future_rejected():
    from rl_bt.uc_tempo_observation import encode_tempo
    e=make();e.observe();raw=e.raw_observation.copy()
    raw.update(now_s=10,sample_at_s=0,received_at_s=10)
    obs=encode_tempo(raw)
    assert not obs.critical_fresh[0] and np.flatnonzero(obs.mask[0]).tolist()==[0]
    raw.update(sample_at_s=11)
    with pytest.raises(ValueError):encode_tempo(raw)


def test_runtime_requires_verified_bindings_and_sticky_terminal():
    from rl_bt.uc_tempo_runtime import TempoShadowRuntime
    from rl_bt.uc_tempo_observation import SCHEMA,REQUIRED_BINDINGS
    e=make();e.observe();raw=e.raw_observation.copy()
    runtime=TempoShadowRuntime(TempoPolicy(),session_id='fixture')
    args=dict(schema=SCHEMA,session_id='fixture',observation_version=0,candidate_version=0)
    assert runtime.infer(raw,**args)['intent'] is None
    with pytest.raises(ValueError):runtime.infer(raw,**args)
    verified=TempoShadowRuntime(TempoPolicy(),session_id='fixture',bindings={k:'verified' for k in REQUIRED_BINDINGS})
    assert verified.infer(raw,**args)['intent'] is not None
    raw['finished']=np.array([True]);args['observation_version']=1
    assert verified.infer(raw,**args)['reason']=='session_finished'
    raw['finished']=np.array([False]);args['observation_version']=2
    assert verified.infer(raw,**args)['intent'] is None


def test_tempo_real_ppo_update_runs_on_proposed_delayed_actions():
    from scripts.train_uc_tempo import rollout
    from scripts.train_uc_mission import ppo_update
    e=make();model=TempoPolicy();opt=torch.optim.Adam(model.parameters(),lr=.0001)
    result,rows,counts,_=rollout(model,[1,2],e.travel,e.config,sample=True,collect=True)
    before=[p.detach().clone() for p in model.parameters()]
    losses=ppo_update(model,opt,rows,e.config,np.random.default_rng(1))
    assert np.isfinite(losses).all()
    assert any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))
    assert counts['gate_errors']==0 and result['bad_heal'].sum()==0


def test_each_deployment_source_must_be_fresh_and_correct_robot():
    from rl_bt.uc_tempo_source_gate import ValidatedTempoShadow,TIMED_SOURCES
    from rl_bt.uc_tempo_runtime import TempoShadowRuntime
    from rl_bt.uc_tempo_observation import SCHEMA,REQUIRED_BINDINGS
    e=make();e.t=10;e.observe();raw=e.raw_observation.copy()
    runtime=TempoShadowRuntime(TempoPolicy(),session_id='fixture',bindings={k:'verified' for k in REQUIRED_BINDINGS})
    gate=ValidatedTempoShadow(runtime,robot_id='red7',map_hash='abc')
    envelope=dict(raw=raw,profile='uc',robot_id='red7',map_hash='abc',frame_id='map',candidate_ids=list(range(9)),
        source_times={k:dict(sample_s=10,received_s=10,sequence=1) for k in TIMED_SOURCES},
        schema=SCHEMA,session_id='fixture',observation_version=0,candidate_version=0)
    envelope['source_times']['referee_self']['sample_s']=0
    assert gate.infer(envelope)['reason']=='stale_source:referee_self'
    envelope['source_times']['referee_self']['sample_s']=10
    raw['eta_s']=np.asarray(raw['eta_s']).copy();raw['mask']=np.asarray(raw['mask']).copy()
    raw['eta_s'][0,4]=np.inf;raw['mask'][0,4]=False
    assert gate.infer(envelope)['intent'] is not None
    envelope['robot_id']='blue7';envelope['observation_version']=1
    with pytest.raises(ValueError):gate.infer(envelope)
    envelope['robot_id']='red7';raw['now_s']=420
    assert gate.infer(envelope)['reason']=='session_finished'
    raw['now_s']=421
    assert gate.infer(envelope)['intent'] is None


def test_onnx_loader_rejects_hash_mismatch_before_loading(tmp_path):
    from rl_bt.uc_tempo_onnx import OnnxTempoActor
    from rl_bt.uc_tempo_observation import SCHEMA
    path=tmp_path/'fake.onnx';path.write_bytes(b'not a model')
    contract=tmp_path/'contract.json'
    contract.write_text(json.dumps(dict(schema=SCHEMA,artifacts={'1':dict(onnx_sha256='wrong')})))
    with pytest.raises(ValueError,match='hash mismatch'):OnnxTempoActor(path,contract,model_seed=1)


def test_all_tempo_entrypoints_import_without_side_effects():
    import importlib
    for name in ['prepare_uc_tempo','train_uc_tempo','evaluate_uc_tempo','export_uc_tempo',
                 'audit_tdt_tempo_reference','audit_uc_tempo_changes','probe_uc_tempo_reactions','report_uc_tempo']:
        assert importlib.import_module('scripts.'+name)


def test_saved_frozen_finalization_accepts_numpy_boolean_metrics(tmp_path):
    from scripts.evaluate_uc_tempo import finalize_saved
    from rl_bt.inspection_grouped_dataset import sha256
    trained=tmp_path/'trained';trained.mkdir();out=tmp_path/'eval';out.mkdir()
    (trained/'1_selected.pt').write_bytes(b'fixture weight')
    weights={'1_selected.pt':sha256(trained/'1_selected.pt')}
    (trained/'registration.json').write_text(json.dumps(dict(seeds=[1])))
    (out/'registration.json').write_text(json.dumps(dict(weights=weights,fold='dev')))
    values={k:np.array([1.,2.]) for k in ['return_','balanced_objective','base_difference','control_difference','restricted_end_s']}
    values.update(enemy_base_zero=np.array([True,False]),own_base_zero=np.array([False,False]),
        gate_errors=np.array([0,0]),bad_heal=np.array([0,0]))
    for condition in ['normal','stress']:
        for name in ['bt','legacy_bt','1_bc','1_final','1_selected']:
            np.savez(out/f'{condition}_{name}_results.npz',**values)
    finalize_saved(tmp_path,trained,out)
    result=json.loads((out/'summary.json').read_text())
    assert result['weights_unchanged'] and result['finalization_recovered_from_saved_results']
    assert result['acceptance']['normal']['zero_gate_errors'] is True
