"""UC task-course revision with symmetric base potential and explicit timing.

Keep the previous frozen MissionEnv unchanged. This subclass is a new proxy,
not a referee emulator. Received telemetry and delayed intents remain separate.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from rl_bt.uc_mission_learning import MissionEnv, MissionPolicy, DT, MAX_HP
from rl_bt.uc_tempo_observation import encode_tempo

STATE_DIM=32
CAND_DIM=19


class TempoPolicy(MissionPolicy):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(STATE_DIM,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.candidate=nn.Sequential(nn.Linear(CAND_DIM,32),nn.Tanh())
        self.value=nn.Sequential(nn.Linear(129,64),nn.Tanh(),nn.Linear(64,1))

    def forward(self,state,candidates,mask):
        z=self.state(state);c=self.candidate(candidates)
        logits=self.task(torch.cat((z[:,None].expand(-1,9,-1),c),-1)).squeeze(-1)
        weights=mask[:,:,None].to(c.dtype)
        pooled=(c*weights).sum(1)/weights.sum(1).clamp(min=1)
        maximum=c.masked_fill(~mask[:,:,None],-1e9).max(1).values
        critic_input=torch.cat((z,pooled,maximum,mask.float().mean(1,keepdim=True)),1)
        return logits.masked_fill(~mask,-1e9),self.posture(z),self.value(critic_input).squeeze(-1)


def tempo_reward(config,*,out_delta,enemy_base_delta,own_base_delta,hp_loss,changed,spin,live,newly,
                 enemy_zero,own_zero,now_s,base_difference,control_difference,control_delta):
    """Equal normalized base/control preference, separate from official outcome."""
    r=config['reward']
    value=r['base_difference_progress']*(enemy_base_delta-own_base_delta)/10000
    value+=r['control_difference_progress']*control_delta/r['control_scale']
    value+=r['outpost_fraction']*out_delta/1000+r['self_hp_loss_fraction']*hp_loss/MAX_HP
    value+=r['task_switch']*changed+r['spin_per_step']*spin+r['elapsed_second']*DT
    won=enemy_zero&~own_zero;lost=own_zero&~enemy_zero
    value+=newly*(won*(r['base_terminal_win']+r['early_win_max']*(420-now_s)/420)
                  +lost*r['base_terminal_loss'])
    return value*live


class TempoEnv(MissionEnv):
    def __init__(self,seeds,travel,config,*,stress=False):
        super().__init__(seeds,travel,config,stress=stress)
        # Model the simplified post-outpost control transition, never a fixed wait.
        self.open_at[:]=0
        self.control_own=np.zeros(self.n);self.control_enemy=np.zeros(self.n)
        self.cached_control_own=np.zeros(self.n);self.cached_control_enemy=np.zeros(self.n)
        self.pending=np.zeros(self.n,int);self.pending_due=np.full(self.n,-1)
        self.pending_issued=np.full(self.n,-1);self.applied_issued=np.full(self.n,-1)
        self.intent_delay=np.zeros((211,self.n),int)
        self.cue_missing=np.zeros((211,self.n,9),bool);self.eta_jitter=np.zeros((211,self.n,9))
        self.cue_age=np.zeros((self.n,9));self.cue_valid=np.ones((self.n,9),bool)
        self.received_home_loss=np.zeros(self.n);self.received_enemy_loss=np.zeros(self.n)
        self.public_home_rate=np.zeros(self.n)
        self.applied=np.zeros(self.n,int);self.delayed_proposals=np.zeros(self.n,int)
        for lane,seed in enumerate(seeds):
            rng=np.random.default_rng(np.random.SeedSequence([int(seed),781]))
            self.intent_delay[:,lane]=rng.choice(config['execution_delay_choices_s'],211)
            self.cue_missing[:,lane]=rng.random((211,9))<config['risk_detection_miss_fraction']*(1.6 if stress else 1)
            self.cue_missing[0,lane]=False
            self.eta_jitter[:,lane]=rng.uniform(-1,1,(211,9))*config['eta_noise_fraction']*(1.5 if stress else 1)
        self.new_total_reward=np.zeros(self.n);self.last_new_reward=np.zeros(self.n)

    def observe(self):
        state,candidates,mask=super().observe()
        idx=min(self.t//DT,210)
        eta=self.root.copy();eta[:,0]=0
        # The same received ETA drives every derived feature; no noiseless side channel.
        eta*=1+self.eta_jitter[idx]
        raw=dict(target=self.target,now_s=self.t,sample_at_s=self.t-self.age,received_at_s=self.t-self.age,
            alive=self.hp>0,finished=self.done,hp=self.cached_hp,outpost_hp=self.cached_out,
            enemy_base_hp=self.cached_base,own_base_hp=self.cached_home,mask=mask,eta_s=eta,
            risk=self.cached_risk,cue_age_s=self.cue_age,cue_valid=self.cue_valid,request=self.cached_req,
            public_last_hit_s=self.public_last_hit,hp_drop=self.hp_drop,base_exposed=self.cached_open,
            spin=self.spin,remaining_s=self.remaining,latch=self.latch,dock_s=self.dock,
            own_control=self.cached_control_own,enemy_control=self.cached_control_enemy,
            pending=self.pending,pending_due_s=self.pending_due,observed_own_base_loss=self.received_home_loss,
            observed_enemy_base_loss=self.received_enemy_loss,capability=self.rate/165,last_switch_s=self.last_switch)
        self.raw_observation=raw
        self.last_observation=encode_tempo(raw,ttl_s=self.config['sample_ttl_s']).tensors()
        return self.last_observation

    def teacher(self):
        """Auditable mission BT reference, not an execution of Combat XML."""
        state,c,mask=self.observe();eta=c[:,:,9]*40;risk=c[:,:,10]
        score=np.full((self.n,9),-1000.)
        score[:,0]=-.1
        # Front first; select a reachable exterior using travel and received risk.
        score[:,1:4]=5-.08*eta[:,1:4]-risk[:,1:4]
        score[:,7]=100
        post=self.cached_out<=0
        effective=self.rate*(1-.65*risk[:,8])*.8
        attack_value=effective/np.maximum(8,eta[:,8]+15)
        # Use only received home HP declines, not the latent opponent rate.
        observed_rate=self.received_home_loss/DT
        protect_value=observed_rate*.75/np.maximum(8,eta[:,5]+12)
        emergency=(self.cached_home<2500)&self.cached_req
        score[:,8]=np.where(post,3+attack_value,-1000)
        score[:,5]=np.where(post&self.cached_req,2+protect_value+3*emergency,-1000)
        score[:,6]=np.where(post&emergency,2+observed_rate*.85/np.maximum(8,eta[:,6]+12),-2)
        score[:,4]=-.3-.04*eta[:,4]
        # Ordinary priorities are suggestions, never hard masks.
        score+=.3*(self.target[:,None]==np.arange(9))
        task=np.where(mask,score,-1e8).argmax(1)
        spin=(self.hp_drop>0)|((self.spin)&((self.t-self.public_last_hit<4)|
                      (self.cached_risk[self.ids,self.target]>.5)))
        return task,spin.astype(int)

    def legacy_teacher(self):
        return MissionEnv.teacher(self)

    def step(self,task,posture):
        if self.last_observation is None:self.observe()
        state,c,mask=self.last_observation;task=np.asarray(task,int)
        if task.shape!=(self.n,) or np.any((task<0)|(task>=9)) or not mask[self.ids,task].all():
            raise ValueError('Proposal violates current BT mask')
        live=~self.done;fresh=state[:,2].astype(bool);idx=min(self.t//DT,210)
        # Same intended target does not restart its delay on every decision tick.
        new=(task>0)&(task!=self.target)&(task!=self.pending)&fresh&live
        cancel_pending=(task==self.target)&(task>0)&fresh
        self.pending[cancel_pending]=0;self.pending_due[cancel_pending]=-1
        self.pending[new]=task[new];self.pending_due[new]=self.t+self.intent_delay[idx,new]
        self.pending_issued[new]=self.t
        self.delayed_proposals+=new&(self.intent_delay[idx]>0)
        # BT recovery is immediate, and clears any stale discretionary proposal.
        force=self.latch&fresh&mask[:,7]
        self.pending[force]=7;self.pending_due[force]=self.t
        self.pending_issued[force]=self.t
        valid=(self.pending>0)&fresh&live
        valid&=mask[self.ids,self.pending]
        invalid=(self.pending>0)&fresh&~valid
        self.pending[invalid]=0;self.pending_due[invalid]=-1
        due=valid&(self.pending_due<=self.t)
        applied=np.where(due,self.pending,0);self.applied=applied.copy()
        self.applied_issued=np.where(due,self.pending_issued,-1)
        self.pending[due]=0;self.pending_due[due]=-1
        old_hp=self.hp.copy();old_out=self.outpost.copy();old_base=self.base.copy();old_home=self.home.copy()
        cached_hp=self.cached_home.copy();cached_enemy=self.cached_base.copy();old_risk=self.cached_risk.copy()
        # Parent must validate the executed proposal against the same current mask.
        old_reward,newly=super().step(applied,posture)
        arrived=(self.remaining<=0)&live
        self.control_own+=DT*arrived*np.isin(self.target,[4,5,6])
        self.control_enemy+=DT*self.requests[idx]*live*.25
        control_delta=DT*arrived*np.isin(self.target,[4,5,6])-DT*self.requests[idx]*live*.25
        # Individual missed detections preserve the old cue and expose age/validity.
        nxt=min(self.t//DT,210);received=self.age==0
        self.cached_control_own=np.where(received,self.control_own,self.cached_control_own)
        self.cached_control_enemy=np.where(received,self.control_enemy,self.cached_control_enemy)
        missing=self.cue_missing[nxt]|~received[:,None]
        self.cached_risk=np.where(missing,old_risk,self.cached_risk)
        self.cue_age=np.where(missing,self.cue_age+DT,0);self.cue_valid=~missing
        self.received_home_loss=np.where(received,np.maximum(0,cached_hp-self.cached_home),0)
        self.received_enemy_loss=np.where(received,np.maximum(0,cached_enemy-self.cached_base),0)
        self.public_home_rate=np.where(received,
            np.where(self.cached_req,.8*self.public_home_rate+.2*self.received_home_loss/DT,0),self.public_home_rate)
        reward=tempo_reward(self.config,out_delta=old_out-self.outpost,enemy_base_delta=old_base-self.base,
            own_base_delta=old_home-self.home,hp_loss=np.maximum(0,old_hp-self.hp),changed=self.last_changed,
            spin=self.spin,live=live,newly=newly,enemy_zero=self.base<=0,own_zero=self.home<=0,
            now_s=self.t,base_difference=self.home-self.base,control_difference=self.control_own-self.control_enemy,
            control_delta=control_delta)
        self.total_reward+=reward-old_reward;self.new_total_reward+=reward;self.last_new_reward=reward
        self.pending[self.done]=0;self.pending_due[self.done]=-1
        return reward,newly

    def results(self):
        value=super().results()
        value.update(base_difference=self.home-self.base,control_difference=self.control_own-self.control_enemy,
            balanced_objective=.5*((self.home-self.base)/10000+(self.control_own-self.control_enemy)/420),
            delayed_proposals=self.delayed_proposals,
            restricted_end_s=np.where((self.base<=0)&(self.home>0),self.ended,420),
            finish_by_180=((self.base<=0)&(self.home>0)&(self.ended<=180)),
            finish_by_300=((self.base<=0)&(self.home>0)&(self.ended<=300)))
        return value
