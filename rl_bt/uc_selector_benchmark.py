"""Shared UC task interface and small selector models for comparative learning.

BT owns task candidates, recovery, timing and posture. No velocity/fire I/O.
The opening task boundary is a declared BT mission preference, not a rule law.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from rl_bt.uc_tempo_learning import TempoEnv
from rl_bt.uc_tempo_observation import encode_tempo
from rl_bt.uc_selector_geometry import geometry_features

STATE_DIM=32
CAND_DIM=23


def encode_selector(raw,geometry,*,bindings=None,ttl_s=2):
    """Same causal feature contract for simulation and a future shadow adapter."""
    features,allowed=geometry_features(geometry)
    raw=dict(raw);raw['mask']=np.asarray(raw['mask'],bool)&allowed
    raw['mask'][~raw['mask'].any(1),0]=True
    encoded=encode_tempo(raw,bindings=bindings,ttl_s=ttl_s)
    c=np.concatenate((encoded.candidates,np.broadcast_to(features,(len(encoded.state),9,4))),-1)
    return encoded,(encoded.state,c,encoded.mask)


class SelectorEnv(TempoEnv):
    def __init__(self,seeds,travel,course,settings,*,stress=False):
        super().__init__(seeds,travel,course,stress=stress)
        self.settings=settings
        self.previous_physical=None
        self.gate_clock=None
        self.cached_gate=None
        self.selector_return=np.zeros(self.n)
        self.geometry=settings['geometry']

    def observe(self):
        s,c,physical=super().observe()
        _,allowed=geometry_features(self.geometry)
        mask=physical&allowed
        opening=(s[:,4]>0)&(s[:,13]<.5)&(s[:,2]>.5)
        if self.settings['opening_task_family']:
            allowed=np.zeros_like(mask);allowed[:,:4]=True;allowed[:,7]=True
            emergency=(s[:,6]<.3)&(s[:,8]>.5)
            allowed[emergency,5:7]=True
            mask[opening]&=allowed[opening]
        if self.gate_clock!=self.t:
            due=np.full(self.n,self.t%self.settings['decision_period_s']==0)
            if self.previous_physical is not None:
                old,oldmask,oldc=self.previous_physical
                due|=(s[:,4]<=0)!=(old[:,4]<=0)
                due|=(s[:,8]>.5)!=(old[:,8]>.5)
                due|=(s[:,13]>.5)!=(old[:,13]>.5)
                due|=(s[:,2]>.5)&(old[:,2]<.5)
                due|=(s[:,12]<=1e-6)&(old[:,12]>1e-6)
                due|=(mask!=oldmask).any(1)
                due|=(np.where(c[:,:,17]>.5,np.abs(c[:,:,10]-oldc[:,:,10]),0).max(1)>=.25)
            self.previous_physical=(s.copy(),mask.copy(),c.copy())
            keep=np.where((self.pending>0)&mask[self.ids,self.pending],self.pending,self.target)
            keep=np.where(mask[self.ids,keep],keep,0)
            hold=(~due)&(mask.sum(1)>1)&(s[:,13]<.5)
            mask[hold]=False;mask[self.ids[hold],keep[hold]]=True
            self.cached_gate=mask.copy();self.gate_clock=self.t
        else:
            mask&=self.cached_gate
        mask[~mask.any(1),0]=True
        self.raw_observation['mask']=mask
        # Preserve the decision clock mask after shared source/geometry encoding.
        _,obs=encode_selector(self.raw_observation,self.geometry,ttl_s=self.config['sample_ttl_s'])
        self.last_observation=(obs[0],obs[1],obs[2]&mask)
        return self.last_observation

    def observed_utility(self):
        return .5*((self.cached_home-self.cached_base)/10000
                    +(self.cached_control_own-self.cached_control_enemy)/420)

    def step(self,task,posture):
        state,c,mask=self.last_observation
        task=np.asarray(task,int)
        if task.shape!=(self.n,) or ((task<0)|(task>8)).any() or not mask[self.ids,task].all():
            raise ValueError('Selector proposed a BT-blocked task')
        # Internal executor's no-new-intent action is distinct from the policy's
        # forced keep-current candidate on a nondecision frame.
        internal=mask.copy();internal[:,0]=True
        self.last_observation=state,c,internal
        old=self.observed_utility();oldout=self.cached_out.copy();live=~self.done
        _,newly=super().step(task,posture)
        r=self.settings['reward']
        won=(self.cached_base<=0)&(self.cached_home>0)
        lost=(self.cached_home<=0)&(self.cached_base>0)
        reward=self.observed_utility()-old+r['outpost_progress']*(oldout-self.cached_out)/1000
        reward+=newly*(r['terminal']*(won.astype(float)-lost)+r['early_terminal']*won*(420-self.t)/420)
        reward-=r['switch']*self.last_changed
        reward*=live
        self.selector_return+=reward
        return reward,newly

    def teacher(self):
        return super().teacher()

    def results(self):
        result=super().results();result['return_']=self.selector_return.copy()
        return result


class FeatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.candidate=nn.Sequential(nn.Linear(CAND_DIM,32),nn.Tanh())
        self.global_state=nn.Sequential(nn.Linear(96,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())

    def forward(self,state,candidates):
        c=self.candidate(candidates)
        z=self.global_state(torch.cat((state,c.mean(-2),c.max(-2).values),-1))
        return z,c


class SelectorModel(nn.Module):
    def __init__(self,recurrent=False):
        super().__init__()
        self.recurrent=recurrent
        self.features=FeatureEncoder()
        if recurrent:self.memory=nn.GRU(64,64)
        self.actor=nn.Sequential(nn.Linear(96,64),nn.Tanh(),nn.Linear(64,1))
        self.value=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))

    def forward(self,state,candidates,mask,hidden=None):
        step=state.ndim==2
        z,c=self.features(state,candidates)
        if self.recurrent:
            z,hidden=self.memory(z[None] if step else z,hidden)
            if step:z=z[0]
        logits=self.actor(torch.cat((z[...,None,:].expand(*c.shape[:-1],64),c),-1)).squeeze(-1)
        return logits.masked_fill(~mask,-1e9),self.value(z).squeeze(-1),hidden


class ImplicitValues(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=FeatureEncoder()
        self.q=nn.Sequential(nn.Linear(96,64),nn.Tanh(),nn.Linear(64,2))
        self.v=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))

    def forward(self,state,candidates):
        z,c=self.features(state,candidates)
        return self.q(torch.cat((z[...,None,:].expand(*c.shape[:-1],64),c),-1)),self.v(z).squeeze(-1)


class ReturnTransformer(nn.Module):
    """Causal (desired return, observation, action) tokens; predict at state."""
    def __init__(self,context=16):
        super().__init__();self.context=context
        self.state=nn.Linear(STATE_DIM+9*CAND_DIM+9,48);self.rtg=nn.Linear(1,48);self.action=nn.Embedding(9,48)
        self.time=nn.Embedding(211,48);self.norm=nn.LayerNorm(48)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(48,4,96,dropout=0.,activation='relu',
                                  batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Linear(48,9)

    def forward(self,state,candidates,mask,actions,rtg,times,valid=None):
        b,t,_=state.shape
        flat=torch.cat((state,candidates.flatten(-2),mask.to(state.dtype)),-1)
        clock=self.time(times)
        tokens=torch.stack((self.rtg(rtg[...,None])+clock,self.state(flat)+clock,
                            self.action(actions)+clock),2).reshape(b,t*3,48)
        x=self.norm(tokens)
        causal=torch.ones(t*3,t*3,dtype=torch.bool,device=x.device).triu(1)
        padding=None if valid is None else ~valid.repeat_interleave(3,1)
        for block in self.blocks:x=block(x,src_mask=causal,src_key_padding_mask=padding)
        return self.head(x[:,1::3]).masked_fill(~mask,-1e9)


def expectile_loss(difference,tau):
    return (torch.where(difference>0,tau,1-tau)*difference.square()).mean()


def gae(rewards,values,done,alive,gamma,lam):
    result=np.zeros_like(rewards);last=np.zeros(rewards.shape[1]);next_value=np.zeros_like(last)
    for t in range(len(rewards)-1,-1,-1):
        continuation=~done[t]
        delta=rewards[t]+gamma*next_value*continuation-values[t]
        last=(delta+gamma*lam*continuation*last)*alive[t]
        result[t]=last;next_value=values[t]
    return result,result+values
