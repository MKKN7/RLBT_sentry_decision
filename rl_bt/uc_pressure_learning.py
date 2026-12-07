"""UC station-level teammate/opponent styles and a conditional MLP selector.

Entities issue task-station choices and move on ETA proxies. Effects are abstract
score/HP accounting, never aiming, projectile physics, motors or physical locks.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from rl_bt.uc_selector_benchmark import SelectorEnv,SelectorModel
from rl_bt.uc_pressure_observation import encode_pressure,STATE_DIM,CAND_DIM

STYLE_NAMES=('rush','guard','roam','support')


class StyleAgents:
    """Three teammates and four opponents, independently scheduled per identity."""
    def __init__(self,seeds,stations,settings,condition='mixed'):
        self.n=len(seeds);self.xy=np.asarray(stations['xy']);self.eta=np.asarray(stations['eta'])
        self.k=len(self.xy);self.team=np.array([0,0,0,1,1,1,1])
        self.node=np.tile([6,6,6,8,8,8,8],(self.n,1));self.goal=self.node.copy()
        self.remaining=np.zeros((self.n,7));self.total=self.remaining.copy()
        self.plan=np.zeros((211,self.n,7),int);self.noise=np.zeros((211,self.n,7,self.k),np.float32)
        self.dwell=np.zeros((self.n,7),int);self.phase=self.dwell.copy()
        self.power=np.zeros((self.n,7));self.speed=np.zeros((self.n,7));self.switches=np.zeros(self.n,int)
        self.last_style=None
        for lane,seed in enumerate(seeds):
            rng=np.random.default_rng(np.random.SeedSequence([int(seed),96401]))
            self.dwell[lane]=rng.integers(4,10,7);self.phase[lane]=rng.integers(0,4,7)
            self.power[lane]=rng.uniform(25,45,7);self.speed[lane]=rng.uniform(.8,1.25,7)
            styles=rng.integers(0,4,7);until=rng.choice(settings['style_dwell_s'],7)//2
            self.noise[:,lane]=rng.gumbel(0,.32,(211,7,self.k))
            for tick in range(211):
                change=tick>=until
                if change.any():
                    styles[change]=rng.integers(0,4,change.sum())
                    until[change]=tick+rng.choice(settings['style_dwell_s'],change.sum())//(4 if condition=='stress' else 2)
                if condition=='opponent_rush':styles[3:]=0
                if condition=='opponent_guard':styles[3:]=1
                if condition=='ally_rush':styles[:3]=0
                if condition=='ally_guard':styles[:3]=1
                self.plan[tick,lane]=styles
        # Proximity is a station-level influence kernel, not dynamic 3-D visibility.
        distance=np.linalg.norm(self.xy[:,None]-self.xy[None,:],axis=-1)
        self.kernel=np.maximum(0,1-distance/4.2)
        self.weights=np.eye(self.k)[self.node]
        self.presence=self.weights.copy()

    def advance(self,tick,enemy_outpost,own_outpost,ego_target,live):
        tick=min(tick,210);styles=self.plan[tick]
        if self.last_style is not None:self.switches+=((styles!=self.last_style)&live[:,None]).sum(1)
        self.last_style=styles.copy()
        score=self.noise[tick].copy()
        score[:,:,0]=-1e4;score[:,:,7]-=3;score[:,:,14]-=3
        for actor in range(7):
            team=self.team[actor];front=np.array([1,2,3]) if team==0 else np.array([9,10,11])
            home=6 if team==0 else 8;away=8 if team==0 else 6
            protected=enemy_outpost>0 if team==0 else own_outpost>0
            rush=styles[:,actor]==0;guard=styles[:,actor]==1
            roam=styles[:,actor]==2;support=styles[:,actor]==3
            score[:,actor,front]+=2.7*rush[:,None]*protected[:,None]
            score[:,actor,away]+=3.1*rush*~protected
            score[:,actor,home]+=3.2*guard
            defending=np.array([9,10,11]) if team==0 else np.array([1,2,3])
            score[:,actor,defending]+=1.5*guard[:,None]
            for node in [4,5,12,13]:score[:,actor,node]+=2.7*roam+1.8*support
            score[:,actor,front]+=1.5*support[:,None]*protected[:,None]
            score[:,actor,away]+=.9*support*~protected
            # A defensive opponent may react to the sentry's last accepted task.
            if team==1:
                valid=np.isin(ego_target,[1,2,3,8])
                score[np.arange(self.n),actor,np.where(valid,ego_target,8)]+=1.3*guard*valid
            score[:,actor]-=.055*self.eta[self.node[:,actor]]
            score[:,actor,front]-=3*(~protected)[:,None]
        ready=(self.remaining<=0)&live[:,None]
        due=(tick+self.phase)%self.dwell==0
        invalid=((self.team[None]==0)&np.isin(self.goal,[1,2,3])&(enemy_outpost<=0)[:,None])
        invalid|=((self.team[None]==1)&np.isin(self.goal,[9,10,11])&(own_outpost<=0)[:,None])
        choose=ready&(due|invalid|(tick==0))
        targets=score.argmax(-1);changed=choose&(targets!=self.goal)
        self.goal=np.where(choose,targets,self.goal)
        cost=self.eta[self.node,self.goal]/self.speed
        self.remaining=np.where(changed,cost,self.remaining);self.total=np.where(changed,cost,self.total)
        self.remaining=np.maximum(0,self.remaining-(0 if tick==0 else 2)*live[:,None])
        arrived=self.remaining<=0;self.node=np.where(arrived,self.goal,self.node)
        progress=np.where(arrived,1,1-self.remaining/np.maximum(self.total,1e-6))
        self.weights=(1-progress[...,None])*np.eye(self.k)[self.node]+progress[...,None]*np.eye(self.k)[self.goal]
        self.presence=np.eye(self.k)[self.node]*arrived[...,None]

    def fields(self):
        own=np.einsum('nak,kj->naj',self.weights[:,:3],self.kernel).sum(1)
        enemy=np.einsum('nak,kj->naj',self.weights[:,3:],self.kernel).sum(1)
        risk=np.clip(.03+.72*enemy[:,:9]/2.1-.16*own[:,:9]/2,0,.98)
        cover=np.clip(own[:,:9]/2,0,1)
        return risk,cover

    def station_power(self,team,nodes):
        actors=slice(0,3) if team==0 else slice(3,7)
        return (self.presence[:,actors][:,:,nodes].sum(-1)*self.power[:,actors]).sum(1)


class PressurePolicy(SelectorModel):
    def __init__(self):
        super().__init__()
        self.features.candidate=nn.Sequential(nn.Linear(CAND_DIM,32),nn.Tanh())
        self.features.global_state=nn.Sequential(nn.Linear(STATE_DIM+64,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())

    def load_previous(self,state):
        current=self.state_dict()
        for k,v in state.items():
            if current[k].shape==v.shape:current[k]=v.clone()
            elif k=='features.candidate.0.weight':
                current[k].zero_();current[k][:,:23]=v
            elif k=='features.global_state.0.weight':
                current[k].zero_();current[k][:,:32]=v[:,:32];current[k][:,STATE_DIM:]=v[:,32:]
            else:raise ValueError('Unrecognized warm-start tensor '+k)
        self.load_state_dict(current)


class PressureEnv(SelectorEnv):
    def __init__(self,seeds,travel,course,settings,*,condition='mixed',preference=.85):
        stress=condition=='stress'
        super().__init__(seeds,travel,course,settings,stress=stress)
        self.condition=condition;self.attack_preference=np.broadcast_to(np.asarray(preference,float),(self.n,)).copy()
        if ((self.attack_preference<0)|(self.attack_preference>1)).any():raise ValueError('Invalid attack preference')
        self.agents=StyleAgents(seeds,settings['stations'],settings,condition)
        self.own_outpost=np.full(self.n,1000.);self.cached_own_outpost=self.own_outpost.copy()
        self.cached_cover=np.zeros((self.n,9));self.ally_age=np.zeros((self.n,9));self.ally_valid=np.ones((self.n,9),bool)
        self.risk_trend=np.zeros((self.n,9));self.ally_missing=np.zeros((211,self.n,9),bool)
        self.risk_noise=np.zeros((211,self.n,9))
        for lane,seed in enumerate(seeds):
            rng=np.random.default_rng(np.random.SeedSequence([int(seed),96403]))
            self.ally_missing[:,lane]=rng.random((211,9))<(.2 if stress else .08)
            self.risk_noise[:,lane]=rng.normal(0,.025 if stress else .012,(211,9))
        self.ally_missing[0]=False
        self.request_until=np.full(self.n,-1);self.request_cooldown=np.zeros(self.n,int)
        self.requests[:]=False
        self.agents.advance(0,self.outpost,self.own_outpost,self.target,~self.done)
        risk,cover=self.agents.fields();self.risk[0]=risk;self.cached_risk=risk.copy();self.cached_cover=cover.copy()
        self.cached_req[:]=False
        self.forward_seconds=np.zeros(self.n);self.sentry_out_effect=np.zeros(self.n);self.sentry_base_effect=np.zeros(self.n)
        self.front_arrival=np.full(self.n,-1);self.pressure_replans=np.zeros(self.n,int)
        self.style_exposure=np.zeros((self.n,4),int)
        self.req_issued=np.zeros(self.n,int);self.own_out_at=np.full(self.n,-1)

    def observe(self):
        super().observe()
        self.raw_observation.update(attack_preference=self.attack_preference,own_outpost_hp=self.cached_own_outpost,
            ally_coverage=self.cached_cover,ally_valid=self.ally_valid,ally_age_s=self.ally_age,risk_trend=self.risk_trend)
        self.last_observation=encode_pressure(self.raw_observation,self.geometry,ttl_s=self.config['sample_ttl_s']).tensors()
        return self.last_observation

    def teacher(self):
        s,c,mask=self.observe();eta=c[:,:,9]*40;risk=c[:,:,10];cover=c[:,:,23]
        score=np.full((self.n,9),-1000.);score[:,0]=-.2
        score[:,1:4]=5-.10*eta[:,1:4]-2*risk[:,1:4]+.5*cover[:,1:4]
        score[:,7]=100;post=self.cached_out<=0
        # Explicit visible preference, never a safety/candidate override.
        preference=self.attack_preference
        score[:,8]=np.where(post,3.3+1.0*preference-.05*eta[:,8]-1.5*risk[:,8]+.3*cover[:,8],-1000)
        urgency=np.minimum(self.received_home_loss/200,2)+(self.cached_home<3000)*1.5
        score[:,5]=np.where(post&self.cached_req,2.6+.6*(1-preference)+urgency-.05*eta[:,5]-.4*risk[:,5],-1000)
        score[:,6]=np.where((self.cached_home<3500)&self.cached_req,3+urgency-.05*eta[:,6],-2)
        score[:,4]=.8+.5*(1-preference)-.04*eta[:,4]-.5*risk[:,4]
        score+=.25*(self.target[:,None]==np.arange(9))
        task=np.where(mask,score,-1e8).argmax(1)
        spin=(self.hp_drop>0)|(self.spin&((self.t-self.public_last_hit<4)|
            (self.cached_risk[self.ids,self.target]>.5)))
        return task,spin.astype(int)

    def step(self,task,posture):
        if self.last_observation is None:self.observe()
        s,c,mask=self.last_observation
        old_cached=(self.cached_hp.copy(),self.cached_out.copy(),self.cached_base.copy(),self.cached_home.copy())
        old_out=self.outpost.copy();old_base=self.base.copy();old_home=self.home.copy();old_ownout=self.own_outpost.copy()
        old_hp=self.hp.copy();old_control=self.control_own.copy();old_enemy_control=self.control_enemy.copy()
        old_risk=self.cached_risk.copy();oldreturn=self.selector_return.copy();oldutility=self.observed_utility()
        live=~self.done;was_done=self.done.copy();oldtarget=self.target.copy();previous_valid=self.age<=self.config['sample_ttl_s']
        idx=min(self.t//2,210);nxt=min(idx+1,210)
        self.agents.advance(nxt,self.outpost,self.own_outpost,self.target,live)
        risk,cover=self.agents.fields();self.risk[nxt]=risk
        red_mid=self.agents.presence[:,:3,:,].sum(1)[:,[4,5,12,13]].sum(1)
        blue_mid=self.agents.presence[:,3:,:,].sum(1)[:,[4,5,12,13]].sum(1)
        trigger=(risk[:,5]>.22)&(red_mid>.2)
        trigger|=(self.agents.station_power(1,[6])>0)&(self.own_outpost<=0)
        expired=(self.request_until>=0)&(self.t+2>=self.request_until)
        self.request_cooldown=np.where(expired,self.t+10,self.request_cooldown)
        self.request_until=np.where(expired,-1,self.request_until)
        start=trigger&(self.request_until<0)&(self.t+2>=self.request_cooldown)&live
        self.request_until[start]=self.t+18;self.req_issued+=start
        self.requests[nxt]=(self.request_until>=self.t+2)&live
        # Reuse only delayed intent, route progress and BT recovery from the frozen
        # executor. Disable its old abstract effects, then settle this course once.
        rate,home_rate,damage_rate=self.rate.copy(),self.home_rate.copy(),self.damage_rate.copy()
        self.rate[:]=0;self.home_rate[:]=0;self.damage_rate[:]=0
        try:super().step(task,posture)
        finally:self.rate=rate;self.home_rate=home_rate;self.damage_rate=damage_rate
        arrived=(self.remaining<=0)&(self.target>0)&live&(self.hp>0)
        front=np.isin(self.target,[1,2,3]);attack=(self.target==8)
        actual=self.risk[idx,self.ids,self.target]
        loss=2*damage_rate*actual*np.where(self.spin,.5,1)*np.where(arrived,1,.2)*live*(front|attack)
        self.hp=np.maximum(0,self.hp-loss);self.last_hit=np.where(loss>0,self.t,self.last_hit)
        effect=arrived&(self.hp>0)
        output=2*rate*(1-.65*actual)*np.where(self.spin,.8,1)
        ego_out=np.minimum(old_out,output*effect*front)
        ego_base=output*effect*attack*(old_out<=0)
        ally_out=2*self.agents.station_power(0,[1,2,3])*live
        opponent_out=2*self.agents.station_power(1,[9,10,11])*live
        # A completed support option supplies abstract team protection, not damage
        # attribution to an observed robot or any firing command.
        support=effect&(self.target==5)&self.requests[idx]
        opponent_out*=np.where(support,.6,1)
        self.outpost=np.maximum(0,old_out-ego_out-ally_out)
        self.own_outpost=np.maximum(0,old_ownout-opponent_out)
        ally_base=2*self.agents.station_power(0,[8])*(old_out<=0)*live
        home_loss=2*self.agents.station_power(1,[6])*(old_ownout<=0)*live
        home_loss*=np.where(effect&(self.target==6),.18,np.where(support,.55,1))
        self.base=np.maximum(0,old_base-ego_base-ally_base)
        self.home=np.maximum(0,old_home-home_loss)
        self.sentry_out_effect+=(old_out-self.outpost)*ego_out/np.maximum(ego_out+ally_out,1e-6)
        self.sentry_base_effect+=(old_base-self.base)*ego_base/np.maximum(ego_base+ally_base,1e-6)
        self.out_at[(old_out>0)&(self.outpost<=0)]=self.t
        self.own_out_at[(old_ownout>0)&(self.own_outpost<=0)]=self.t
        self.forward_seconds+=2*effect*(front|attack)
        first=effect&front&(self.front_arrival<0);self.front_arrival[first]=self.t
        self.pressure_replans+=self.last_changed&np.isin(self.target,[1,2,3,8])&(oldtarget>0)
        # Occupancy proxy is contested central presence. Guarding alone no longer
        # creates free control score. The base/control evaluation weights stay .5/.5.
        own=np.clip(red_mid/2+effect*np.isin(self.target,[4,5]),0,1)
        enemy=np.clip(blue_mid/2,0,1)
        self.control_own=old_control+2*np.maximum(0,own-.5*enemy)*live
        self.control_enemy=old_enemy_control+2*np.maximum(0,enemy-.5*own)*live
        newly=live&((self.base<=0)|(self.home<=0)|(self.t>=420))
        self.done=was_done|newly;self.ended[newly]=self.t
        self.pending[self.done]=0;self.pending_due[self.done]=-1
        receive=self.age==0
        self.cached_hp=np.where(receive,self.hp,old_cached[0])
        self.cached_out=np.where(receive,self.outpost,old_cached[1])
        self.cached_base=np.where(receive,self.base,old_cached[2])
        self.cached_home=np.where(receive,self.home,old_cached[3])
        self.cached_own_outpost=np.where(receive,self.own_outpost,self.cached_own_outpost)
        self.cached_open=np.where(receive,self.outpost<=0,self.cached_open)
        self.cached_control_own=np.where(receive,self.control_own,self.cached_control_own)
        self.cached_control_enemy=np.where(receive,self.control_enemy,self.cached_control_enemy)
        self.hp_drop=np.where(receive&previous_valid,np.maximum(0,old_cached[0]-self.hp),0)
        self.public_last_hit=np.where(self.hp_drop>0,self.t,self.public_last_hit)
        cue_receive=(~self.cue_missing[nxt])&receive[:,None]
        observed_risk=np.clip(risk+self.risk_noise[nxt],0,1)
        self.cached_risk=np.where(cue_receive,observed_risk,old_risk)
        self.risk_trend=np.where(cue_receive,self.cached_risk-old_risk,0)
        ally_receive=(~self.ally_missing[nxt])&receive[:,None]
        self.cached_cover=np.where(ally_receive,cover,self.cached_cover)
        self.ally_age=np.where(ally_receive,0,self.ally_age+2);self.ally_valid=ally_receive
        self.received_home_loss=np.where(receive,np.maximum(0,old_cached[3]-self.cached_home),0)
        self.received_enemy_loss=np.where(receive,np.maximum(0,old_cached[2]-self.cached_base),0)
        for style in range(4):self.style_exposure[:,style]+=((self.agents.last_style==style)&live[:,None]).sum(1)
        r=self.settings['reward'];won=(self.cached_base<=0)&(self.cached_home>0);lost=(self.cached_home<=0)&(self.cached_base>0)
        reward=self.observed_utility()-oldutility+r['outpost_progress']*(old_cached[1]-self.cached_out)/1000
        reward+=newly*(r['terminal']*(won.astype(float)-lost)+r['early_terminal']*won*(420-self.t)/420)
        # Style shaping uses received team progress, never mere forward dwell.
        received_progress=np.maximum(0,old_cached[1]-self.cached_out)/1000+np.maximum(0,old_cached[2]-self.cached_base)/10000
        reward+=self.settings['pressure_progress_reward']*self.attack_preference*received_progress
        reward-=self.settings['self_death_penalty']*((old_hp>0)&(self.hp<=0))
        reward-=r['switch']*self.last_changed;reward*=live
        self.selector_return=oldreturn+reward
        return reward,newly

    def results(self):
        result=super().results()
        result.update(forward_seconds=self.forward_seconds,front_arrival_s=self.front_arrival,
            forward_fraction=self.forward_seconds/np.maximum(self.ended,2),
            own_outpost_hp=self.own_outpost,sentry_outpost_progress=self.sentry_out_effect,
            sentry_base_progress=self.sentry_base_effect,pressure_replans=self.pressure_replans,
            agent_style_changes=self.agents.switches,requests_issued=self.req_issued,
            self_dead=self.hp<=0)
        return result
