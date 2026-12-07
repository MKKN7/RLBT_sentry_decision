import json
from pathlib import Path
import numpy as np
import pytest
from rl_bt.uc_hybrid_waypoint import HybridWaypointSelector


def fixture():
    cfg=json.loads(Path('configs/uc_hybrid_waypoint_v1.json').read_text())
    s=np.zeros(32);s[2]=1;s[4]=1;s[16]=1
    c=np.zeros((9,19));c[:,17]=1;m=np.ones(9,bool);m[7]=False
    return HybridWaypointSelector(cfg),s,c,m


def select(selector,s,c,m,network=1,bt=2):
    logits=np.zeros(9);logits[network]=10
    return selector.select(s,c,m,bt_candidate=bt,network_logits=logits)


def test_network_freely_selects_legal_candidate_not_only_bt_ties():
    a,s,c,m=fixture();r=select(a,s,c,m,network=3)
    assert r.candidate_id==3 and r.owner=='RL'


def test_commitment_and_pending_intent_survive_without_random_mixture():
    a,s,c,m=fixture();select(a,s,c,m)
    s[0]=2/420;s[28]=1/8;s[29]=.5
    r=select(a,s,c,m,network=3)
    assert r.candidate_id==1 and not r.reconsidered
    s[0]=6/420;r=select(a,s,c,m,network=3)
    assert r.candidate_id==3 and r.reconsidered


def test_task_request_event_allows_immediate_network_reconsideration():
    a,s,c,m=fixture();select(a,s,c,m)
    s[0]=2/420;s[8]=1
    r=select(a,s,c,m,network=5)
    assert r.candidate_id==5 and 'request_changed' in r.reason


def test_bt_recovery_and_missing_observation_override_network():
    a,s,c,m=fixture();s[13]=1;m[:]=False;m[7]=True
    assert select(a,s,c,m,network=1,bt=7).candidate_id==7
    s[13]=0;s[2]=0;m[:]=False;m[0]=True
    assert select(a,s,c,m,network=1,bt=0).candidate_id==0


def test_illegal_candidate_is_excluded_and_network_fault_falls_back():
    a,s,c,m=fixture();m[1]=False
    assert select(a,s,c,m).candidate_id!=1
    r=a.select(s,c,m,bt_candidate=2,network_logits=np.full(9,np.nan))
    assert r.candidate_id==2 and r.owner=='BT'


def test_goal_invalidation_and_recovery_release_trigger_new_ranking():
    a,s,c,m=fixture();s[16]=0;s[17]=1;s[12]=.5;select(a,s,c,m)
    s[0]=2/420;m[1]=False
    assert 'goal_invalidated' in select(a,s,c,m,network=3).reason
    s[0]=4/420;s[13]=1;m[:]=False;m[7]=True;select(a,s,c,m,bt=7)
    s[0]=6/420;s[13]=0;m[:]=True;m[7]=False
    assert 'recovery_released' in select(a,s,c,m,network=6).reason


def test_shadow_wrapper_cannot_bypass_source_binding_gate():
    import torch
    from rl_bt.uc_tempo_learning import TempoEnv,TempoPolicy
    from rl_bt.uc_tempo_runtime import TempoShadowRuntime
    from rl_bt.uc_tempo_observation import SCHEMA
    from rl_bt.uc_hybrid_waypoint import HybridTempoShadow
    cfg=json.loads(Path('configs/uc_tempo_course_v3.json').read_text())
    travel=np.full((9,9),10.);np.fill_diagonal(travel,0)
    e=TempoEnv([1],travel,cfg);e.observe();bt=int(e.teacher()[0][0])
    selector,_,_,_=fixture()
    wrapper=HybridTempoShadow(TempoShadowRuntime(TempoPolicy(),session_id='s'),selector)
    result=wrapper.infer(e.raw_observation,bt_candidate=bt,schema=SCHEMA,session_id='s',
                         observation_version=0,candidate_version=0)
    assert result['intent'] is None and result['missing_bindings']


def test_fusion_can_run_behind_existing_per_source_gate():
    from rl_bt.uc_tempo_learning import TempoEnv,TempoPolicy
    from rl_bt.uc_tempo_runtime import TempoShadowRuntime
    from rl_bt.uc_tempo_source_gate import ValidatedTempoShadow,TIMED_SOURCES
    from rl_bt.uc_tempo_observation import SCHEMA,REQUIRED_BINDINGS
    from rl_bt.uc_hybrid_waypoint import HybridTempoShadow
    cfg=json.loads(Path('configs/uc_tempo_course_v3.json').read_text());travel=np.full((9,9),10.)
    np.fill_diagonal(travel,0);e=TempoEnv([1],travel,cfg);e.observe()
    raw=e.raw_observation.copy();raw['bt_fallback_candidate_id']=int(e.teacher()[0][0])
    selector,_,_,_=fixture()
    shadow=HybridTempoShadow(TempoShadowRuntime(TempoPolicy(),session_id='s',
        bindings={k:'verified' for k in REQUIRED_BINDINGS}),selector)
    gate=ValidatedTempoShadow(shadow,robot_id='fixture7',map_hash='fixture-map')
    envelope=dict(raw=raw,profile='uc',robot_id='fixture7',map_hash='fixture-map',frame_id='map',
        candidate_ids=list(range(9)),schema=SCHEMA,session_id='s',observation_version=0,candidate_version=0,
        source_times={k:dict(sample_s=0,received_s=0,sequence=0) for k in TIMED_SOURCES})
    result=gate.infer(envelope)
    assert result['intent'] is not None and 'decision_owner' in result
