import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_bt.uc_pressure_learning import PressureEnv,PressurePolicy,StyleAgents
from rl_bt.uc_pressure_observation import encode_pressure
from rl_bt.uc_selector_benchmark import SelectorModel
from scripts.train_uc_pressure_styles import rollout
from scripts.uc_selector_experiment import Agent,ppo_update
from rl_bt.uc_pressure_shadow import PressureShadow
from rl_bt.uc_selector_shadow import EXTRA_BINDINGS as BASE_EXTRA
from rl_bt.uc_pressure_observation import EXTRA_BINDINGS as PRESSURE_EXTRA
from rl_bt.uc_tempo_observation import REQUIRED_BINDINGS
from scripts.evaluate_uc_pressure_perimeters import PerimeterEnv

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def resources():
    p=ROOT/'runs/uc_pressure_geometry_v2_20261206'
    s=json.loads((ROOT/'configs/uc_pressure_styles_v1.json').read_text())
    s['geometry']=json.loads((p/'geometry.json').read_text())
    with np.load(p/'stations.npz') as f:s['stations']={k:f[k].tolist() for k in f.files}
    return s,json.loads((p/'course.json').read_text()),np.load(p/'travel.npy')


def env(seeds=(131,137),**kwargs):
    s,c,t=resources();return PressureEnv(seeds,t,c,s,**kwargs)


def test_revised_perimeter_geometry_neighbourhood_and_routes():
    s,c,t=resources();g=s['geometry']
    assert g['sampled_ray_count']==360
    assert all(p['geometry_eligible'] and p['footprint_neighbourhood_pass'] for p in g['points'])
    assert sum(len(x['checks']) for x in g['footprint_checks'])==240
    assert g['points'][0]['xy_m']==[19.65,12.52]
    assert g['points'][-1]['xy_m']==[22.7,7.1]
    assert np.isfinite(t).all() and t[0,8]>0


def test_warmstart_keeps_old_function_before_learning_extra_fields():
    torch.manual_seed(2);old=SelectorModel();new=PressurePolicy();new.load_previous(old.state_dict())
    s=torch.randn(4,34);c=torch.randn(4,9,27);m=torch.ones(4,9,dtype=torch.bool)
    a,v,_=old(s[:,:32],c[:,:,:23],m);b,w,_=new(s,c,m)
    assert torch.allclose(a,b,atol=1e-6) and torch.allclose(v,w,atol=1e-6)


def test_styles_independent_switch_midgame_and_condition_overrides():
    e=env();a=e.agents
    assert len(np.unique(a.plan))==4
    assert (a.plan[0]!=a.plan[100]).any()
    assert np.any(a.plan[:,:,0]!=a.plan[:,:,1])
    rush=env(condition='opponent_rush').agents
    assert (rush.plan[:,:,3:]==0).all()
    guard=env(condition='ally_guard').agents
    assert (guard.plan[:,:,:3]==1).all()
    assert len(np.unique(guard.plan[:,:,3:]))==4


def test_observations_do_not_expose_true_style_and_share_shadow_encoder():
    e=env();s,c,m=e.observe();same=encode_pressure(e.raw_observation,e.geometry)
    assert s.shape==(2,34) and c.shape==(2,9,27)
    assert np.array_equal(s,same.state) and np.array_equal(c,same.candidates)
    assert not same.dispatch_allowed.any()
    assert not any('style_id' in k or 'latent' in k for k in e.raw_observation)
    before=tuple(x.copy() for x in e.last_observation)
    e.agents.plan[:]=3
    after=e.observe()
    assert all(np.array_equal(x,y) for x,y in zip(before,after))


def test_own_preference_validated_and_visible():
    e=env(preference=[.2,.85]);s,_,_=e.observe()
    assert np.allclose(s[:,-2],[.2,.85])
    with pytest.raises(ValueError):env(preference=1.2)


def test_terminal_freezes_all_results_after_first_base_zero():
    e=env();e.outpost[:]=0;e.cached_out[:]=0;e.base[:]=1;e.cached_base[:]=1
    e.target[:]=8;e.remaining[:]=0;e.intent_delay[:]=0
    e.observe();e.step(np.zeros(2,int),np.zeros(2,int))
    assert e.done.all() and (e.base==0).all()
    before={k:v.copy() for k,v in e.results().items()}
    for _ in range(12):e.observe();e.step(np.zeros(2,int),np.zeros(2,int))
    after=e.results()
    assert all(np.array_equal(v,after[k]) for k,v in before.items())


def test_fresh_source_and_recovery_masks_override_pressure_preference():
    e=env();e.age[:]=8
    s,c,m=e.observe();assert m[:,0].all() and (m.sum(1)==1).all()
    with pytest.raises(ValueError):e.step(np.ones(2,int),np.zeros(2,int))
    e.age[:]=0;e.hp[:]=100;e.cached_hp[:]=100;e.gate_clock=None
    s,c,m=e.observe();assert m[:,7].all() and (m.sum(1)==1).all()
    a,p=e.teacher();e.step(a,p)
    assert (e.target==7).all() and e.bad_heal.sum()==0


def test_ally_missing_preserves_received_value_with_age():
    e=env();e.observe();before=e.cached_cover.copy();e.ally_missing[1]=True
    a,p=e.teacher();e.step(a,p)
    assert np.array_equal(e.cached_cover,before)
    assert (e.ally_age==2).all() and not e.ally_valid.any()


def test_entity_motion_has_no_zero_time_teleport():
    e=env();a=e.agents
    assert (a.remaining>0).any()
    assert (a.node[:,:3]==6).all() and (a.node[:,3:]==8).all()
    previous=a.remaining.copy();a.advance(1,e.outpost,e.own_outpost,e.target,~e.done)
    moving=previous>2
    assert np.allclose(a.remaining[moving],previous[moving]-2)


def test_teacher_echo_reproducible_and_full_ppo_update_finite():
    s,c,t=resources();s.update(ppo_epochs=1,ppo_minibatch=512)
    class Echo(Agent):
        def choose(self,obs,bt,*,sample=False):return bt.copy(),np.zeros(len(bt)),np.zeros(len(bt))
    one,_,_=rollout(Agent('bt'),[131,137],t,c,s)
    two,_,_=rollout(Echo('echo'),[131,137],t,c,s)
    assert all(np.array_equal(one[k],two[k]) for k in one)
    model=PressurePolicy();_,batch,_=rollout(Agent('ppo',model),[131,137],t,c,s,collect=True)
    losses=ppo_update(model,torch.optim.Adam(model.parameters()),batch,s,np.random.default_rng(7))
    assert np.isfinite(losses).all()


def test_injected_events_record_denominators_and_no_stale_goals():
    s,c,t=resources();r,_,audit=rollout(Agent('bt'),[131,137,139,149],t,c,s,events=True,condition='stress')
    assert audit['block_exposed']>0 and audit['blocked_target_cleared']==audit['block_exposed']
    assert audit['closed_gate_dispatch']==audit['mask_errors']==0
    assert audit['health_shock_recovery']==audit['health_shock_exposed']
    assert r['bad_heal'].sum()==0 and audit['agent_style_changes']>0


def test_numpy_shadow_parity_new_dimensions_sources_and_style():
    e=env((131,));s,c,m=e.observe();model=PressurePolicy()
    weights={k:v.detach().numpy() for k,v in model.state_dict().items()}
    shadow=PressureShadow(weights,e.geometry)
    logits,_,_=shadow.model.forward(s,c,m)
    with torch.no_grad():reference,_,_=model(torch.as_tensor(s),torch.as_tensor(c),torch.as_tensor(m))
    assert np.allclose(logits,reference.numpy(),atol=1e-6)
    result=shadow.recommend(e.raw_observation)
    assert result['candidate_id'] is None and not result['dispatch_allowed']
    shadow=PressureShadow(weights,e.geometry)
    bindings={k:'verified' for k in REQUIRED_BINDINGS+BASE_EXTRA+PRESSURE_EXTRA}
    result=shadow.recommend(e.raw_observation,bindings=bindings,candidate_version='pressure-test')
    assert result['candidate_id'] in np.flatnonzero(m[0])
    assert result['attack_preference']==pytest.approx(.85) and not result['dispatch_allowed']


def test_fixed_perimeter_ablation_keeps_source_and_recovery_gates():
    s,c,t=resources();e=PerimeterEnv([131],t,c,s,mode='only_2')
    _,_,m=e.observe();assert m[0,2] and not m[0,[1,3]].any()
    e.age[:]=8
    _,_,m=e.observe();assert m[0,0] and m.sum()==1
    e.age[:]=0;e.cached_hp[:]=100;e.hp[:]=100;e.gate_clock=None
    _,_,m=e.observe();assert m[0,7] and m.sum()==1


def test_sticky_perimeter_releases_lock_when_actual_route_is_blocked():
    s,c,t=resources();e=PerimeterEnv([131],t,c,s,mode='sticky')
    e.target[:]=1;e.remaining[:]=0
    _,_,m=e.observe();assert e.front_lock[0]==1 and not m[0,[2,3]].any()
    e.cached_block[:,1]=True;e.gate_clock=None
    _,_,m=e.observe();assert e.front_lock[0]==0 and not m[0,1] and m[0,[2,3]].all()
