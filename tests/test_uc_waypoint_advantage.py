import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_bt.uc_tempo_learning import TempoEnv
from rl_bt.uc_waypoint_advantage import AdvantageController, WaypointAdvantage
from scripts.train_uc_waypoint_advantage import candidate_branches, option_returns


def fixture(n=2):
    settings = json.loads(Path('configs/uc_waypoint_advantage_v1.json').read_text())
    course = json.loads(Path('configs/uc_tempo_course_v3.json').read_text())
    travel = np.full((9,9),10.)
    np.fill_diagonal(travel,0.)
    env = TempoEnv(np.arange(n)+51,travel,course)
    return settings,env


def test_zero_advantage_reproduces_changing_bt_without_added_commitment():
    settings,env=fixture()
    control=AdvantageController(env.n,settings)
    for frame in range(5):
        obs=env.observe()
        bt=np.full(env.n,1+frame%3)
        action,info=control.select(obs,bt,np.zeros((env.n,9)),np.zeros((env.n,9)))
        assert np.array_equal(action,bt)
        assert (info['owner']=='BT').all()
        env.step(bt,np.zeros(env.n,int))


def test_network_option_commits_and_request_event_interrupts():
    settings,env=fixture()
    control=AdvantageController(env.n,settings)
    obs=env.observe();bt=np.ones(env.n,int)
    gain=np.zeros((env.n,9));gain[:,3]=1
    action,info=control.select(obs,bt,gain,np.zeros_like(gain))
    assert (action==3).all() and (info['owner']=='RL').all()
    env.step(action,np.zeros(env.n,int));obs=env.observe()
    action,info=control.select(obs,bt,np.zeros_like(gain),np.zeros_like(gain))
    assert (action==3).all() and (info['owner']=='RL_commit').all()
    s,c,m=[x.copy() for x in obs];s[:,8]=1
    action,info=control.select((s,c,m),bt,np.zeros_like(gain),np.zeros_like(gain))
    assert (action==bt).all() and info['urgent'].all()


def test_illegal_high_score_and_nonfinite_prediction_cannot_take_control():
    settings,env=fixture();obs=env.observe();bt=env.legacy_teacher()[0]
    control=AdvantageController(env.n,settings)
    gain=np.zeros((env.n,9));gain[:,7]=100
    action,_=control.select(obs,bt,gain,np.zeros_like(gain))
    assert np.array_equal(action,bt)
    gain[:,3]=2
    control.select(obs,bt,gain,np.zeros_like(gain))
    action,_=control.select(obs,bt,np.full_like(gain,np.nan),np.zeros_like(gain))
    assert np.array_equal(action,bt)


def test_recovery_and_stale_snapshot_override_active_network_option():
    settings,env=fixture();control=AdvantageController(env.n,settings)
    obs=env.observe();bt=env.legacy_teacher()[0]
    gain=np.zeros((env.n,9));gain[:,3]=1
    control.select(obs,bt,gain,np.zeros_like(gain))
    s,c,m=[x.copy() for x in obs];s[:,13]=1;m[:]=False;m[:,7]=True
    action,_=control.select((s,c,m),np.full(env.n,7),gain,np.zeros_like(gain))
    assert (action==7).all()
    s[:,2]=0;m[:]=False;m[:,0]=True
    action,_=control.select((s,c,m),np.zeros(env.n,int),gain,np.zeros_like(gain))
    assert (action==0).all()


def test_advantage_network_anchors_bt_exactly_and_ignores_masked_logits():
    settings,env=fixture();obs=env.observe();bt=env.legacy_teacher()[0]
    network=WaypointAdvantage()
    prediction=network(*[torch.as_tensor(x) for x in obs],torch.as_tensor(bt))
    assert prediction.shape==(env.n,9)
    assert torch.equal(prediction[torch.arange(env.n),bt],torch.zeros(env.n))
    assert torch.equal(prediction[~torch.as_tensor(obs[2])],torch.zeros((~torch.as_tensor(obs[2])).sum()))


def test_simulated_branches_share_futures_but_cannot_mutate_source():
    settings,env=fixture();env.observe()
    branch=candidate_branches(env)
    assert branch.n==env.n*9
    for lane in range(env.n):
        np.testing.assert_array_equal(branch.risk[:,lane*9],env.risk[:,lane])
        np.testing.assert_array_equal(branch.risk[:,lane*9],branch.risk[:,lane*9+8])
    branch.hp[:]=1;branch.risk[:]=0
    assert (env.hp==400).all() and env.risk.max()>0


@pytest.mark.parametrize('objective',['tempo','balanced_terminal_speed','multiobjective'])
def test_return_label_baseline_is_actual_bt_continuation_not_held_bt_action(objective):
    settings,env=fixture(n=1)
    if objective in ['balanced_terminal_speed','multiobjective']:
        settings.update(return_target=objective,terminal_fraction=.1,early_win_fraction=.05)
    for _ in range(30):
        env.observe();env.step(*env.legacy_teacher())
    assert not env.done[0]
    obs=env.observe();bt=env.legacy_teacher()[0]
    before=env.hp.copy()
    advantage,returns=option_returns(env,obs,bt,settings)
    assert (advantage[0,bt[0]]==0).all()
    baseline=0.
    while env.t<420:
        env.observe();reward,_=env.step(*env.legacy_teacher())
        baseline+=reward[0]/settings['return_scale']
    if objective=='balanced_terminal_speed':
        result=env.results();won=result['enemy_base_zero'][0]
        baseline=(result['balanced_objective'][0]+.1*(float(won)-result['own_base_zero'][0])
                  +.05*won*(420-result['end_s'][0])/420)
    if objective=='multiobjective':
        result=env.results();won=result['enemy_base_zero'][0]
        baseline=np.array([result['balanced_objective'][0],float(won)-result['own_base_zero'][0],
                           -result['restricted_end_s'][0]/420])
    assert np.abs(baseline).sum()>1e-6
    np.testing.assert_allclose(returns[0,bt[0]],baseline,atol=1e-9)


def test_shadow_keeps_source_binding_and_version_gates_and_never_outputs_posture():
    from rl_bt.uc_waypoint_advantage import AdvantageTempoShadow
    from rl_bt.uc_tempo_observation import SCHEMA
    settings,env=fixture(n=1);env.observe()
    raw=env.raw_observation.copy()
    raw['bt_fallback_candidate_id']=int(env.legacy_teacher()[0][0])
    shadow=AdvantageTempoShadow([WaypointAdvantage()],settings,
        selection=dict(margin=.01,disagreement=.5),session_id='test')
    result=shadow.infer(raw,schema=SCHEMA,session_id='test',observation_version=0,candidate_version=0)
    assert result['intent'] is None and result['missing_bindings']
    assert result['simulated_posture'] is None and result['posture_owner']=='BT'
    with pytest.raises(ValueError,match='version'):
        shadow.infer(raw,schema=SCHEMA,session_id='test',observation_version=0,candidate_version=0)


def test_validated_shadow_rejects_wrong_map_stale_source_and_latches_terminal():
    from rl_bt.uc_waypoint_advantage import AdvantageTempoShadow
    from rl_bt.uc_tempo_observation import SCHEMA,REQUIRED_BINDINGS
    from rl_bt.uc_tempo_source_gate import ValidatedTempoShadow,TIMED_SOURCES
    settings,env=fixture(n=1);env.observe()
    raw=env.raw_observation.copy();bt=int(env.legacy_teacher()[0][0])
    raw['bt_fallback_candidate_id']=bt
    shadow=AdvantageTempoShadow([WaypointAdvantage()],settings,
        selection=dict(margin=1e6,disagreement=0),session_id='s',
        bindings={k:'verified' for k in REQUIRED_BINDINGS})
    gate=ValidatedTempoShadow(shadow,robot_id='fixture',map_hash='map-fixture')
    envelope=dict(raw=raw,profile='uc',robot_id='fixture',map_hash='map-fixture',frame_id='map',
        candidate_ids=list(range(9)),schema=SCHEMA,session_id='s',observation_version=0,candidate_version=0,
        source_times={k:dict(sample_s=0,received_s=0,sequence=0) for k in TIMED_SOURCES})
    result=gate.infer(envelope)
    assert result['intent'].candidate_id==bt
    with pytest.raises(ValueError,match='identity'):
        gate.infer(dict(envelope,map_hash='other-map'))
    raw=dict(raw,now_s=4)
    result=gate.infer(dict(envelope,raw=raw,observation_version=1))
    assert result['intent'] is None and result['reason'].startswith('stale_source')
    result=gate.infer(dict(envelope,raw=dict(raw,now_s=420),observation_version=2))
    assert result['intent'] is None and result['reason']=='session_finished'


def test_complete_zero_advantage_rollout_equals_unmodified_bt():
    settings,env=fixture(n=2)
    reference=TempoEnv([51,52],env.travel,env.config)
    control=AdvantageController(env.n,settings)
    for _ in range(210):
        obs=env.observe();bt,spin=env.legacy_teacher()
        action,_=control.select(obs,bt,np.zeros((env.n,9)),np.zeros((env.n,9)))
        env.step(action,spin)
        reference.observe();reference.step(*reference.legacy_teacher())
    for key,value in reference.results().items():
        np.testing.assert_array_equal(value,env.results()[key],err_msg=key)


def test_separate_return_heads_block_predicted_terminal_and_speed_tradeoffs():
    from rl_bt.uc_waypoint_advantage import constrained_gain
    mean=np.zeros((1,9,3));std=np.zeros_like(mean)
    mean[0,1]=[.03,-.1,.01]
    mean[0,2]=[.02,.01,-.1]
    mean[0,3]=[.01,0,.005]
    gain,_=constrained_gain(mean,std,dict(terminal_tolerance=.002,time_tolerance=.002))
    assert gain.argmax(1)[0]==3
    assert gain[0,1]<0 and gain[0,2]<0


def test_three_component_network_preserves_baseline_and_batch_schema():
    _,env=fixture();obs=env.observe();bt=env.legacy_teacher()[0]
    model=WaypointAdvantage(3)
    scores=model(*[torch.as_tensor(x) for x in obs],torch.as_tensor(bt))
    assert scores.shape==(env.n,9,3)
    assert (scores[torch.arange(env.n),bt]==0).all()


def test_three_component_shadow_uses_shared_encoder_and_keeps_default_dispatch_closed():
    from rl_bt.uc_waypoint_advantage import AdvantageTempoShadow
    from rl_bt.uc_tempo_observation import SCHEMA
    settings,env=fixture(n=1);env.observe()
    settings['objective_constraints']=dict(terminal_tolerance=.002,time_tolerance=.002)
    raw=env.raw_observation.copy();raw['bt_fallback_candidate_id']=int(env.legacy_teacher()[0][0])
    shadow=AdvantageTempoShadow([WaypointAdvantage(3)],settings,
        selection=dict(margin=.01,disagreement=.5),session_id='s')
    result=shadow.infer(raw,schema=SCHEMA,session_id='s',observation_version=0,candidate_version=0)
    assert result['intent'] is None
    assert np.shape(result['component_mean'])==(9,3)


def test_training_collection_records_actual_option_length_and_synthetic_provenance(tmp_path):
    from scripts.train_uc_waypoint_advantage import collect
    settings,env=fixture(n=1)
    settings.update(training_scenarios=1,scenario_batch=1,snapshot_frames=[0],option_seconds=20)
    data=collect(np.array([51]),env.travel,env.config,settings,tmp_path)
    provenance=json.loads((tmp_path/'data_provenance.json').read_text())
    assert '20 seconds' in provenance['action_semantics']
    assert provenance['historical_action_labels']==0 and provenance['tdt_training_rows']==0
    assert data['scenario'].tolist()==[51]
    assert provenance['observed_decision_rows']==1
