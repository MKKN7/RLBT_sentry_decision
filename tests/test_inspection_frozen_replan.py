"""Synthetic tiny scenes only; never tune on archived held-out layouts."""
import numpy as np
import pytest
import torch

from rl_bt.inspection_frozen_replan import (Perturbations, rank_from_costs, public_features, simulate)
from rl_bt.inspection_round_batch import Course, SERVICE_MS
from rl_bt.inspection_round_rule import choose_three_step
from rl_bt.match_timeline import RoundProfile
from scripts.train_inspection_round_ppo import features
from scripts.train_inspection_tie_ppo import TieRanker


def tiny():
    profile=RoundProfile(12000,500)
    travel=np.array([[0,2500,3500],[2500,0,1500],[3500,1500,0]],np.int64)
    c=Course(np.array([0]),np.array([[1,2,1]]),np.array([[0,0,6000]]),
             np.array([[6000,6000,12000]]),np.array([[3,3,4]]),travel)
    p=Perturbations(np.r_[np.ones((24,1),bool),np.zeros((1,1),bool)],
        np.full((1,3),-1),np.array([1]),np.array([20000]),np.array([21000]))
    return profile,c,p


def run(c,p,profile,model=None):
    return simulate(profile,c,p,scene='test',map_record={'map_hash':'fixed-test'},
                    stations=np.array([[0,0],[1,0],[2,0]],float),model=model)


def test_station_rule_and_features_exactly_match_original():
    rng=np.random.default_rng(1203)
    for _ in range(30):
        profile,c,_=tiny()
        sites=np.tile(c.tasks,(4,1));position=rng.integers(0,3,4)
        first=c.travel_ms[position[:,None],sites]
        legal=rng.random((4,3))>.4;legal[:,0]=True
        deadline=np.tile(c.deadline_ms,(4,1));reward=np.tile(c.reward,(4,1));release=np.zeros((4,3),np.int64)
        old=choose_three_step(1000,position,sites,release,deadline,reward,legal,c.travel_ms,500,500,return_ties=True)
        new=rank_from_costs(1000,first,sites,deadline,reward,legal,c.travel_ms,500)
        for a,b in zip(old,new,strict=True):np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(features(profile,c.travel_ms,1000,position,sites,release,deadline,reward,legal),
            public_features(profile,c.travel_ms,1000,first,sites,release,deadline,reward,legal))


def test_withdrawal_cancels_without_completion_credit_or_teleport():
    profile,c,p=tiny();p.withdraw_ms[0,0]=1000
    r=run(c,p,profile)
    canceled=[x for x in r['dispatches'] if x['outcome']=='task_withdrawn']
    assert len(canceled)==1 and canceled[0]['residual_min_station_eta_ms']>0
    assert r['finished_at'][0,0]==-1
    assert r['interrupted_transit_ms'][0]==1000
    next_row=r['dispatches'][1]
    assert next_row['at_ms']>=1500 and next_row['cause']=='task_withdrawn'
    # At 1s along a 2.5s leg, reaching the alternative via station1 is 3s, not a free reset.
    assert next_row['eta_ms']==3000
    assert r['points'][0]==7 and r['disruption_switches'][0]==1
    assert [x['kind'] for x in r['navigation_commands'][:4]]==[
        'send_goal','cancel_goal','synthetic_cancel_terminal','send_goal']


def test_blocked_forward_leg_requires_return_prefix_and_waits_if_deadline_infeasible():
    profile,c,p=tiny();p.block_start_ms[0]=1000;p.block_end_ms[0]=8000
    r=run(c,p,profile)
    first=r['dispatches'][0]
    assert first['outcome']=='route_unreachable'
    assert first['residual_min_station_eta_ms']==1000
    assert not any(x['site']==1 and 1000<=x['at_ms']<8000 for x in r['dispatches'])
    assert all(x['outcome']!='in_flight' for x in r['dispatches'])


def test_closed_gate_prevents_all_network_calls_and_interface_sends():
    profile,c,p=tiny();p.gate[:]=False
    class Forbidden:
        def __call__(self,*args):pytest.fail('Closed gate must not call model')
    r=run(c,p,profile,Forbidden())
    assert not r['dispatches'] and not r['inferences'] and not r['navigation_commands']
    assert r['points'][0]==0


def test_recovery_reselects_only_after_fresh_gate_and_no_completion_on_send():
    profile,c,p=tiny();p.gate[:4]=False
    r=run(c,p,profile)
    assert r['dispatches'][0]['at_ms']==2000
    assert r['dispatches'][0]['cause']=='observation_or_link_recovery'
    assert all(x['finished_at_ms']>x['at_ms'] for x in r['dispatches'] if x['outcome']=='completed')
    assert r['finished_at'][0,0]==5000


def test_frozen_network_replays_logits_masks_and_is_distinct_from_rule():
    profile,c,p=tiny();torch.set_num_threads(1);torch.manual_seed(17)
    model=TieRanker().eval();before={k:v.clone() for k,v in model.state_dict().items()}
    r=run(c,p,profile,model)
    assert len(r['inferences'])>=1
    for row in r['inferences']:
        with torch.inference_mode():logits,_=model(torch.from_numpy(row['inputs'][None]),torch.from_numpy(row['mask'][None]))
        np.testing.assert_array_equal(logits[0].numpy(),row['logits'])
        assert row['mask'][row['action']]
        assert r['dispatches'][row['dispatch_index']]['neural']
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_terminal_gate_shape_and_dtype_checked():
    profile,c,p=tiny();p.gate[-1]=True
    with pytest.raises(ValueError):run(c,p,profile)


def test_healthy_matches_original_batch_simulator_and_frozen_tie_rollout():
    from types import MappingProxyType
    from rl_bt.match_timeline import Frame,Sample
    from rl_bt.inspection_round_batch import simulate as original
    profile,c,p=tiny()
    frames=[Frame(t,'decision' if t<12000 else 'terminal',12000-t,
        MappingProxyType({'phase':Sample(1 if t<12000 else 0,t,t)})) for t in range(0,12001,500)]
    def choose(lanes,now,pos,sites,release,deadline,reward,legal):
        return choose_three_step(now,pos,sites,release,deadline,reward,legal,c.travel_ms,500,500)
    a=original(profile,frames,c,choose=choose);b=run(c,p,profile)
    np.testing.assert_array_equal(a['reward'],b['points'])
    np.testing.assert_array_equal(a['finished_at'],b['finished_at'])


def test_fixture_is_policy_independent_and_preserves_existing_link_groups():
    from scripts.evaluate_inspection_frozen_replan import fixture
    from rl_bt.match_timeline import ROUND_PROFILES
    profile=ROUND_PROFILES['uc'];_,c,_=tiny()
    # Minimal fixture with the same 24-task schema, using synthetic inputs only.
    c=Course(c.origin,np.tile(c.tasks,(1,8)),np.arange(24)[None]*2000,
             np.arange(24)[None]*2000+20000,np.ones((1,24),int),c.travel_ms)
    a=fixture('uc',c,'combined',np.array([[0]]),np.array([609121]))
    b=fixture('uc',c,'combined',np.array([[0]]),np.array([609121]))
    for key in a.__dataclass_fields__:np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
    assert not a.gate[-1].any()
    assert np.all(a.withdraw_ms[:,:3]==1000)


def test_trace_pairs_network_BT_on_identical_observation_and_navigation_result(tmp_path):
    from scripts.evaluate_inspection_frozen_replan import save_trace,metrics
    profile,c,p=tiny();torch.manual_seed(9);model=TieRanker().eval()
    r=run(c,p,profile,model)
    proof=save_trace(tmp_path/'result',r,model,np.array([123]))
    assert proof['replay_argmax_mismatches']==0
    with np.load(tmp_path/'result/trace.npz',allow_pickle=False) as a:
        assert a['inputs'].shape[1:]==(3,9)
        assert np.all(a['inference_layout_index']==123)
        assert np.all(a['action_mask'][np.arange(len(a['action'])),a['action']])
    assert metrics(r,p,500)['erroneous_send_while_gate_closed']==0


def test_progress_status_can_transition_without_overwriting_immutable_summary(tmp_path):
    import json
    from scripts.evaluate_inspection_frozen_replan import update_status
    from scripts.report_inspection_round_batch import write
    update_status(tmp_path,{'status':'running'})
    update_status(tmp_path,{'status':'complete'})
    assert json.loads((tmp_path/'status.json').read_text())['status']=='complete'
    write(tmp_path/'summary.json',{'evidence':'keep'})
    with pytest.raises(FileExistsError):write(tmp_path/'summary.json',{'evidence':'overwrite'})


def test_evaluation_defaults_to_UC_and_rejects_invalid_profiles_before_IO(tmp_path):
    import inspect
    from scripts.evaluate_inspection_frozen_replan import run
    assert inspect.signature(run).parameters['profiles'].default==('uc',)
    for profiles in ((),('uc','uc'),('unknown',)):
        with pytest.raises(ValueError,match='profiles'):
            run(tmp_path/'unused',tmp_path/'missing',profiles)
    assert not (tmp_path/'unused').exists()


def report_fixture(tmp_path):
    from scripts.evaluate_inspection_frozen_replan import save_trace,metrics
    profile,c,p=tiny();torch.manual_seed(27);model=TieRanker().eval()
    r=run(c,p,profile,model)
    folder=tmp_path/'uc_healthy_trained_test'
    proof=save_trace(folder,r,model,np.array([0]))
    np.savez_compressed(tmp_path/'uc_fixtures.npz',tasks=c.tasks,deadline_ms=c.deadline_ms,
        reward=c.reward,travel_ms=c.travel_ms,healthy_gate=p.gate)
    summary={'profiles':{'uc':{'conditions':{'healthy':{'policies':{'trained_test':dict(metrics(r,p,500),**proof)}}}}}}
    return summary


def test_report_recomputes_BT_from_identical_saved_network_inputs(tmp_path):
    from scripts.report_inspection_frozen_replan import audit_trace
    summary=report_fixture(tmp_path)
    proof=audit_trace(tmp_path,'uc','healthy','trained_test',summary)
    assert proof['network_frames']>0
    assert proof['same_observation_BT_replay_mismatches']==0 and proof['wrong_sends']==0


def test_report_rejects_modified_recorded_network_or_command_evidence(tmp_path):
    from scripts.report_inspection_frozen_replan import audit_trace
    summary=report_fixture(tmp_path)
    with (tmp_path/'uc_healthy_trained_test/navigation.jsonl').open('a') as f:f.write('{}\n')
    with pytest.raises(ValueError,match='artifact changed'):
        audit_trace(tmp_path,'uc','healthy','trained_test',summary)
