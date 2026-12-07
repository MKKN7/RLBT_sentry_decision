import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_bt.uc_selector_geometry import TriangleSight, geometry_features, terrain_support
from rl_bt.uc_selector_benchmark import (SelectorEnv, SelectorModel, ImplicitValues,
                                        ReturnTransformer, encode_selector, gae, expectile_loss)
from scripts.uc_selector_experiment import (Agent, rollout, tensor_data, dt_batch,
                                            iql_update, ppo_update, train_bc)


torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[1]


def settings():
    s=json.loads((ROOT/'configs/uc_selector_comparison_v1.json').read_text())
    s['geometry']=dict(points=[dict(candidate_id=i,horizontal_distance_m=3,
        target_minus_support_z_m=.6,selected_height_clear_fraction=1,geometry_eligible=True)
        for i in [1,2,3,8]])
    return s


def env(seeds=(131,137)):
    return SelectorEnv(seeds,np.load(ROOT/'runs/uc_tempo_course_v4_20261206/travel.npy'),
        json.loads((ROOT/'runs/uc_tempo_course_v4_20261206/config.json').read_text()),settings())


def test_triangle_sight_vertical_wall_height_and_two_sided():
    triangles=np.array([[[0,-1,0],[0,1,0],[0,0,1.]]])
    sight=TriangleSight(triangles)
    assert sight.first_hit([-1,0,.5],[1,0,.5]) is not None
    assert sight.first_hit([1,0,.5],[-1,0,.5]) is not None
    assert sight.first_hit([-1,0,1.1],[1,0,1.1]) is None
    assert sight.first_hit([-1,2,.5],[1,2,.5]) is None


def test_triangle_concave_gap_is_not_filled_by_convex_hull():
    tri=np.array([[[0,-2,0],[0,-1,0],[0,-1,2]],[[0,1,0],[0,2,0],[0,1,2]]])
    assert TriangleSight(tri).first_hit([-1,0,.5],[1,0,.5]) is None


def test_unknown_support_does_not_become_zero():
    class Query:
        def vertical_hits(self,xy):return np.array([[0.,0.],[.9,0.]])
    with pytest.raises(ValueError):terrain_support(Query(),[1,2])


def test_shared_encoding_geometry_mask_and_missing_deployment_sources():
    e=env();s,c,m=e.observe()
    encoded,obs=encode_selector(e.raw_observation,e.geometry)
    assert c.shape==(2,9,23)
    assert np.array_equal(obs[0],s) and np.array_equal(obs[1],c)
    assert not encoded.dispatch_allowed.any() and encoded.missing_bindings
    e.settings['geometry']['points'][0]['geometry_eligible']=False
    e.gate_clock=None
    assert not e.observe()[2][:,1].any()


def test_executor_zero_is_not_an_illegal_policy_action_on_hold_frames():
    e=env()
    for _ in range(5):
        e.observe();a,p=e.teacher();e.step(a,p)
    assert e.gate_errors.sum()==0


def test_stale_source_gate_and_recovery_cannot_be_overridden():
    e=env();e.age[:]=8
    s,c,m=e.observe();assert np.all(m.sum(1)==1) and m[:,0].all()
    with pytest.raises(ValueError):e.step(np.array([1,1]),np.zeros(2,int))
    e.age[:]=0;e.cached_hp[:]=80;e.gate_clock=None
    s,c,m=e.observe();assert m[:,7].all() and (m.sum(1)==1).all()
    assert e.teacher()[0].tolist()==[7,7]


def test_gae_persistent_done_and_padding():
    r=np.array([[1.],[2.],[0.],[0.]])
    v=np.array([[.3],[.4],[.8],[.9]])
    done=np.array([[False],[True],[True],[True]])
    alive=np.array([[True],[True],[False],[False]])
    a,returns=gae(r,v,done,alive,.9,1.)
    assert np.allclose(a[:2,0],[2.5,1.6])
    assert np.all(a[2:]==0)
    assert np.allclose(returns[:2,0],[2.8,2.])


@pytest.mark.parametrize('recurrent',[False,True])
def test_selector_mask_and_sequence_step_parity(recurrent):
    model=SelectorModel(recurrent)
    s=torch.randn(5,2,32);c=torch.randn(5,2,9,23);m=torch.ones(5,2,9,dtype=torch.bool);m[:,:,2]=False
    output,_,_=model(s,c,m);hidden=None;single=[]
    for t in range(5):
        logits,_,hidden=model(s[t],c[t],m[t],hidden);single.append(logits)
    assert torch.allclose(output,torch.stack(single),atol=1e-6)
    assert (output[:,:,2]<-1e8).all()


def test_dt_cannot_see_current_action_or_future_tokens():
    torch.manual_seed(2);model=ReturnTransformer();s=torch.randn(2,4,32);c=torch.randn(2,4,9,23)
    m=torch.ones(2,4,9,dtype=torch.bool);a=torch.zeros(2,4,dtype=torch.long)
    r=torch.rand(2,4);times=torch.arange(4).repeat(2,1)
    before=model(s,c,m,a,r,times)
    a2=a.clone();a2[:,1:]=8;s2=s.clone();s2[:,2:]=99;c2=c.clone();c2[:,2:]=98
    after=model(s2,c2,m,a2,r,times)
    assert torch.allclose(before[:,:2],after[:,:2],atol=1e-6)
    assert not torch.allclose(before[:,2:],after[:,2:])


def test_rtg_rollout_updates_from_received_reward_not_future_labels():
    model=ReturnTransformer();agent=Agent('dt',model,rtg=.8)
    e=env();obs=e.observe();bt,_=e.teacher();agent.choose(obs,bt)
    agent.reward(np.array([.1,.2]),.99)
    assert np.allclose(agent.budget,[(.8-.1)/.99,(.8-.2)/.99])


def test_full_algorithm_updates_are_finite_and_data_is_executed():
    s=settings();s.update(batch_size=8,ppo_epochs=1,ppo_minibatch=512,ppo_sequence_lanes=1,dt_batch_size=2)
    e=env();model=SelectorModel();rng=np.random.default_rng(5)
    _,batch,_=rollout(Agent('ppo',model),[131,137],e.travel,e.config,s,collect=True)
    assert (batch['mask'][np.arange(210)[:,None],np.arange(2)[None,:],batch['a']]).all()
    assert batch['applied'].shape==batch['a'].shape
    data=tensor_data(batch);train_bc(model,data,s,rng,1)
    flat={k:v.flatten(0,1) for k,v in data.items()};values=ImplicitValues();target=ImplicitValues()
    losses=iql_update(model,values,target,flat,np.arange(8),torch.optim.Adam(model.parameters()),
        torch.optim.Adam(values.parameters()),s)
    assert np.isfinite(losses).all()
    assert np.isfinite(ppo_update(model,torch.optim.Adam(model.parameters()),batch,s,rng)).all()
    rtg=np.cumsum(batch['r'][::-1],0)[::-1].copy()
    b=dt_batch(data,rtg,rng,2,16);dt=ReturnTransformer()
    logits=dt(b['s'],b['c'],b['mask'],b['a'],b['rtg'],b['times'],b['valid'])
    assert torch.isfinite(logits).all() and b['valid'][:,0].all()
    # Pure expectile fixture validates the sign convention.
    assert expectile_loss(torch.tensor([1.,-1.]),.7)==.5


def test_same_observation_bt_recommendation_reproduces_bt_episode():
    class EchoBT(Agent):
        def choose(self,obs,bt,*,sample=False):
            return bt.copy(),np.zeros(len(bt)),np.zeros(len(bt))
    e=env()
    one,_,_=rollout(Agent('bt'),[131,137],e.travel,e.config,settings())
    two,_,audit=rollout(EchoBT('echo'),[131,137],e.travel,e.config,settings())
    assert all(np.array_equal(one[k],two[k]) for k in one)
    assert audit['network_differences']==0 and audit['closed_gate_dispatch']==0


def test_delayed_submission_is_not_relabelled_as_applied_action():
    e=env();e.intent_delay[:]=4;e.observe();task,spin=e.teacher()
    assert (task>0).all()
    e.step(task,spin)
    assert (e.applied==0).all() and np.array_equal(e.pending,task)
    assert (e.target==0).all()


def test_iql_bootstrap_never_maximizes_unrecorded_q():
    torch.manual_seed(71);actor=SelectorModel();values=ImplicitValues()
    class Target(torch.nn.Module):
        def __init__(self,unseen):super().__init__();self.unseen=unseen
        def forward(self,s,c):
            q=torch.zeros(len(s),9,2);q[:,8]=self.unseen
            return q,torch.zeros(len(s))
    data=dict(s=torch.zeros(3,32),c=torch.zeros(3,9,23),mask=torch.ones(3,9,dtype=torch.bool),
        a=torch.ones(3,dtype=torch.long),r=torch.zeros(3),done=torch.zeros(3,dtype=torch.bool),
        ns=torch.zeros(3,32),nc=torch.zeros(3,9,23),free=torch.ones(3,dtype=torch.bool))
    results=[]
    for unseen in [0,1e6]:
        results.append(iql_update(actor,values,Target(unseen),data,np.arange(3),
            torch.optim.Adam(actor.parameters(),lr=0),torch.optim.Adam(values.parameters(),lr=0),settings()))
    assert np.allclose(results[0],results[1])
