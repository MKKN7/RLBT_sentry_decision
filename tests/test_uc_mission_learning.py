import json
from pathlib import Path
import numpy as np
import pytest
import torch
from rl_bt.uc_mission_learning import MissionEnv, MissionPolicy, MAX_HP


def env(n=1):
    config=json.loads(Path('configs/uc_mission_course_v1.json').read_text())
    travel=np.full((9,9),10.);np.fill_diagonal(travel,0);travel[:,0]=0
    e=MissionEnv(np.arange(n),travel,config)
    e.missing[:]=False;e.risk[:]=0;e.requests[:]=False;e.blocked[:]=False
    e.cached_risk[:]=0;e.cached_req[:]=False;e.home_rate[:]=0
    return e


def step(e,task=None,posture=0):
    _,_,mask=e.observe()
    e.step(np.array([mask[0].argmax() if task is None else task]),np.array([posture]))


def test_low_hp_latch_threshold_and_confirmed_exit():
    e=env();e.hp[:]=e.cached_hp[:]=120
    assert np.flatnonzero(e.observe()[2][0]).tolist()==[7]
    step(e,7);assert e.hp[0]==120 # in transit cannot heal
    for _ in range(4):step(e)
    assert e.remaining[0]==0 and e.hp[0]==120 # arrival is not activation
    step(e);assert e.hp[0]>120
    while e.cached_hp[0]<280:step(e)
    root=e.root.copy();_,_,mask=e.observe()
    assert not e.latch[0] and e.supply_exits[0]==1 and e.target[0]==0
    assert not mask[0,7]
    np.testing.assert_allclose(e.root,root) # no teleport after resuming


def test_hysteresis_and_supply_block_not_overridden():
    e=env();e.hp[:]=e.cached_hp[:]=119;e.observe()
    e.hp[:]=e.cached_hp[:]=240
    assert np.flatnonzero(e.observe()[2][0]).tolist()==[7]
    e.cached_block[:,7]=True
    assert np.flatnonzero(e.observe()[2][0]).tolist()==[0]


def test_blocked_return_cancels_previous_normal_task():
    e=env();step(e,1)
    e.hp[:]=e.cached_hp[:]=100;e.cached_block[:,7]=True
    before=e.root.copy();step(e,0)
    assert e.latch[0] and e.target[0]==0 and e.remaining[0]==0
    np.testing.assert_array_equal(before,e.root)


def test_recovery_cannot_exit_before_activation_even_above_hp_threshold():
    e=env();e.latch[:]=True;e.target[:]=7;e.remaining[:]=0;e.dock[:]=2
    e.hp[:]=e.cached_hp[:]=300
    e.observe();assert e.latch[0] and e.supply_exits[0]==0


def test_front_destroyed_while_healing_resume_requires_new_goal():
    e=env();e.hp[:]=e.cached_hp[:]=120;step(e,7)
    e.outpost[:]=e.cached_out[:]=0
    while e.cached_hp[0]<280:step(e)
    mask=e.observe()[2]
    assert not mask[0,1:4].any() and e.target[0]==0
    step(e,6);assert e.target[0]==6 and e.supply_exits[0]==1


def test_base_exterior_can_stage_while_effect_remains_protected():
    e=env();e.cached_out[:]=e.outpost[:]=0;e.root[:,8]=0
    assert e.observe()[2][0,8] and not e.cached_open[0]
    before=e.base.copy();step(e,8)
    np.testing.assert_array_equal(e.base,before)


def test_missing_report_no_new_goal_and_recovery():
    e=env();step(e,1);e.age[:]=4
    _,_,mask=e.observe();assert np.flatnonzero(mask[0]).tolist()==[0]
    with pytest.raises(ValueError):e.step(np.array([2]),np.array([0]))
    before=e.remaining.copy();e.step(np.array([0]),np.array([0]))
    assert e.remaining[0]<before[0] and e.target[0]==1
    assert e.observe()[2][0,2]


def test_route_revoke_preserves_current_metric():
    e=env();step(e,1);root=e.root.copy();e.cached_block[:,1]=True
    step(e,0)
    assert e.target[0]==0
    np.testing.assert_allclose(e.root,root)


def test_no_hidden_hp_hit_or_risk_leaks_into_policy():
    e=env();a=tuple(x.copy() for x in e.observe())
    e.hp[:]=200;e.last_hit[:]=0;e.risk[:]=1
    b=e.observe()
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)


def test_support_reward_once_per_request():
    e=env();e.requests[:]=True;e.cached_req[:]=True;e.root[:,5]=0
    for _ in range(12):step(e,5)
    assert e.supports[0]==1


def test_dead_or_terminal_does_not_dispatch_or_heal():
    for key in ('dead','terminal'):
        e=env()
        if key=='dead':e.hp[:]=e.cached_hp[:]=0
        else:e.done[:]=True
        assert np.flatnonzero(e.observe()[2][0]).tolist()==[0]
        step(e,0);assert e.supply_entries[0]==0 and e.bad_heal[0]==0


def test_base_zero_settles_then_masks_all_new_missions():
    e=env();e.base[:]=0;step(e,0)
    assert e.done[0] and e.ended[0]==2
    assert np.flatnonzero(e.observe()[2][0]).tolist()==[0]
    with pytest.raises(ValueError):e.step(np.array([1]),np.array([0]))


def test_policy_shapes_and_invalid_posture():
    torch.set_num_threads(1);e=env(3);obs=e.observe()
    a,b,v=MissionPolicy()(*(torch.as_tensor(x) for x in obs))
    assert (a.shape,b.shape,v.shape)==((3,9),(3,2),(3,))
    assert torch.isfinite(a).all()
    with pytest.raises(ValueError):e.step(np.zeros(3,int),np.full(3,2))


def test_teacher_completes_round_without_remote_healing():
    e=env(8)
    for _ in range(210):e.observe();e.step(*e.teacher())
    assert e.done.all() and e.bad_heal.sum()==0 and e.gate_errors.sum()==0
    assert MAX_HP==400


def test_real_ppo_update_has_finite_losses_and_changes_weights():
    from scripts.train_uc_mission import rollout, ppo_update
    e=env(4);model=MissionPolicy();before=[p.detach().clone() for p in model.parameters()]
    result,rows,_,_=rollout(model,np.arange(4),e.travel,e.config,sample=True,collect=True)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    losses=ppo_update(model,opt,rows,e.config,np.random.default_rng(1))
    assert len(rows)==210 and np.isfinite(losses).all()
    assert any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))


def test_navigation_interface_replay_is_explicitly_separate(tmp_path):
    from scripts.train_uc_mission import rollout
    from scripts.replay_uc_mission_navigation import replay
    from rl_bt.uc_mission_learning import NAMES
    e=env(4)
    _,_,_,trace=rollout(None,np.arange(4),e.travel,e.config,trace=4)
    np.savez_compressed(tmp_path/'trace.npz',seeds=np.arange(4),**trace)
    (tmp_path/'routes.json').write_text(json.dumps(dict(map_identity=dict(map_id='fixture',map_hash='hash'),
        points={k:[float(i),0.] for i,k in enumerate(NAMES[1:])})))
    replay(tmp_path/'trace.npz',tmp_path,tmp_path/'navigation')
    result=json.loads((tmp_path/'navigation/summary.json').read_text())
    assert result['goals']>0 and result['closed_gate_sends']==0 and result['terminal_sends']==0
    assert result['post_terminal_rejections']==4


def test_frozen_report_bootstrap_is_deterministic():
    from scripts.evaluate_uc_mission import paired
    assert paired([1,2,3])==paired([1,2,3])


def test_recovery_trace_report_serializes_numpy_indices(tmp_path):
    from scripts.report_uc_mission import trace_events
    # Two frames, synthetic exit then a new guard proposal.
    state=np.zeros((2,1,25),np.float32);state[:,:,2]=1;state[:,:,1]=.75
    trace=dict(state=state,changed=np.array([[False],[True]]),target=np.array([[0],[6]]),
        old_target=np.array([[7],[0]]),shadow_bt=np.array([[6],[6]]),invalidated=np.zeros((2,1),bool),
        remaining_after=np.array([[0.],[0.]]),outpost=np.zeros((2,1)),base=np.ones((2,1)),
        exited=np.array([[True],[False]]),task=np.array([[0],[6]]),seeds=np.array([123]))
    run=tmp_path/'run';run.mkdir();out=tmp_path/'out';out.mkdir()
    np.savez(run/'normal_91021_dev_selected_trace.npz',**trace)
    r=trace_events(run,out);assert r['recovery_exits']==1 and r['reselected']==1
    assert json.loads((out/'recovery_frames.json').read_text())[0]['latency_s']==2
