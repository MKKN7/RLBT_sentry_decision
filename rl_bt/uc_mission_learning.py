"""UC mission learning proxy: task intent + simulated posture, never actuation.

This isolated course is not an official match simulator. Fixed abstract site
effects replace all aiming/firing. Only received samples reach the actor.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

NAMES=('continue','front_n','front_e','front_s','wing_bs','mid_n','guard','own_supply','base_b')
FRONT=(1,2,3)
DT=2
MAX_HP=400
STATE_DIM=25
CAND_DIM=17


class MissionPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(STATE_DIM,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.candidate=nn.Sequential(nn.Linear(CAND_DIM,32),nn.Tanh())
        self.task=nn.Sequential(nn.Linear(96,64),nn.Tanh(),nn.Linear(64,1))
        self.posture=nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,2))
        self.value=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))

    def forward(self,state,candidates,mask):
        z=self.state(state);c=self.candidate(candidates)
        logits=self.task(torch.cat((z[:,None].expand(-1,9,-1),c),-1)).squeeze(-1)
        return logits.masked_fill(~mask,-1e9),self.posture(z),self.value(z).squeeze(-1)


class MissionEnv:
    """Full 420-second proxy with BT supply latch and fresh-observation gates.

    Geometry is explicitly supplied as a decision-grid cost table. No value in
    this object is a motor, firing, aim, enemy-lock or real posture command.
    """
    def __init__(self,seeds,travel,config,*,stress=False):
        self.config=config;self.travel=np.asarray(travel,float);self.n=len(seeds)
        if (self.travel.shape!=(9,9) or np.isnan(self.travel).any() or (self.travel<0).any()
                or not 0<config['heal_enter_fraction']<config['heal_exit_fraction']<=1):
            raise ValueError('Invalid route table or recovery hysteresis')
        self.ids=np.arange(self.n);self.t=0;self.stress=stress
        p=[];missing=[];request=[];block=[];base_open=[];rates=[];home=[];damage=[]
        for seed in seeds:
            rng=np.random.default_rng(int(seed))
            # Independent latent regimes, not supplied to the actor.
            risk=rng.uniform(.2,.9,9)
            trajectory=[]
            for tick in range(211):
                if tick%int(config['risk_dwell_ticks'])==0:risk=rng.uniform(.1,1.,9)
                value=risk.copy();value[[0,5,6,7]]*=.25
                trajectory.append(value)
            p.append(trajectory)
            gaps=rng.random(211)<(.22 if stress else .10)
            start=int(rng.integers(40,160));gaps[start:start+(7 if stress else 4)]=True
            gaps[0]=False;missing.append(gaps)
            start=rng.integers(20,170,size=4)
            req=np.zeros(211,bool)
            for at in start:req[at:at+int(rng.integers(9,17))]=True
            request.append(req)
            b=np.zeros((211,9),bool)
            at=int(rng.integers(5,90));site=int(rng.integers(1,4));b[at:at+8,site]=True;block.append(b)
            base_open.append(int(rng.integers(185,215)))
            rates.append(float(rng.uniform(105,165)));home.append(float(rng.uniform(70,135)))
            damage.append(float(rng.choice(config['development_damage_hp_per_s'])))
        self.risk=np.asarray(p).transpose(1,0,2)
        self.missing=np.asarray(missing).T;self.requests=np.asarray(request).T;self.blocked=np.asarray(block).transpose(1,0,2)
        self.open_at=np.array(base_open);self.rate=np.array(rates);self.home_rate=np.array(home);self.damage_rate=np.array(damage)
        self.hp=np.full(self.n,MAX_HP,dtype=float);self.outpost=np.full(self.n,1000.)
        self.base=np.full(self.n,10000.);self.home=np.full(self.n,10000.)
        self.target=np.zeros(self.n,int);self.remaining=np.zeros(self.n);self.root=np.tile(self.travel[0],(self.n,1))
        self.initial_metric=self.root.copy();self.move_total=np.zeros(self.n)
        self.spin=np.zeros(self.n,bool);self.latch=np.zeros(self.n,bool);self.dock=np.zeros(self.n)
        self.done=np.zeros(self.n,bool);self.ended=np.full(self.n,420);self.last_hit=np.full(self.n,-100.)
        self.public_last_hit=np.full(self.n,-100.)
        self.cached_hp=self.hp.copy();self.cached_out=self.outpost.copy();self.cached_base=self.base.copy();self.cached_home=self.home.copy()
        self.cached_risk=self.risk[0].copy();self.cached_req=self.requests[0].copy();self.cached_block=self.blocked[0].copy()
        self.cached_open=np.zeros(self.n,bool);self.age=np.zeros(self.n)
        self.hp_drop=np.zeros(self.n);self.last_switch=np.full(self.n,-100.)
        self.request_service=np.zeros(self.n);self.supports=np.zeros(self.n,int)
        self.request_claimed=np.zeros(self.n,bool);self.deadline_losses=np.zeros(self.n,int)
        self.out_at=np.full(self.n,-1);self.opening=np.full(self.n,-1);self.switches=np.zeros(self.n,int)
        self.gate_errors=np.zeros(self.n,int);self.spin_hit_opportunities=np.zeros(self.n,int);self.spin_hit_correct=np.zeros(self.n,int)
        self.spin_quiet_opportunities=np.zeros(self.n,int);self.spin_quiet_correct=np.zeros(self.n,int)
        self.supply_entries=np.zeros(self.n,int);self.supply_exits=np.zeros(self.n,int);self.bad_heal=np.zeros(self.n,int)
        self.outdated_goals=np.zeros(self.n,int);self.total_reward=np.zeros(self.n)
        self.own_damage=np.zeros(self.n);self.other_damage=np.zeros(self.n)
        self.last_changed=np.zeros(self.n,bool);self.last_invalid=np.zeros(self.n,bool)
        self.last_healed=np.zeros(self.n);self.last_exited=np.zeros(self.n,bool)
        self.post_out_choices=np.zeros(self.n,int)
        self.last_observation=None

    def observe(self):
        fresh=(self.age<=self.config['sample_ttl_s'])&~self.done&(self.hp>0)
        self.latch|=fresh&(self.cached_hp<=MAX_HP*self.config['heal_enter_fraction'])&(self.cached_hp>0)
        exit=self.latch&fresh&(self.target==7)&(self.remaining<=0)&(self.dock>=2*DT)&(
            self.cached_hp>=MAX_HP*self.config['heal_exit_fraction'])
        self.supply_exits+=exit;self.latch[exit]=False
        self.last_exited=exit.copy()
        self.target[exit]=0  # retain route metric at supply; do not retain the old mission
        eta=self.root.copy();eta[:,0]=0
        mask=np.isfinite(eta)&~self.cached_block
        mask[:,0]=True;mask[:,1:4]&=(self.cached_out>0)[:,None]
        # A protected structure does not make its exterior staging point illegal.
        # The abstract site effect is separately gated in step().
        mask[:,8]&=(self.cached_out<=0)
        mask[:,5]&=self.cached_req
        supply_ok=mask[:,7].copy()
        mask[:,7]&=self.latch
        # The low-HP latch owns return/confirmed recovery. The network cannot veto it.
        mask[self.latch]=False;mask[self.latch,7]=supply_ok[self.latch]
        mask[~mask.any(1),0]=True
        mask[~fresh]=False;mask[~fresh,0]=True
        quiet=np.maximum(0,self.t-self.public_last_hit)
        state=np.column_stack((np.full(self.n,self.t/420),self.cached_hp/MAX_HP,fresh,
            self.hp_drop/MAX_HP,self.cached_out/1000,self.cached_base/10000,self.cached_home/10000,
            self.cached_open,self.cached_req,np.minimum(self.age,10)/10,
            np.minimum(quiet,10)/10,self.spin,self.remaining/40,self.latch,self.dock/10,
            self.cached_risk[self.ids,self.target],
            *[self.target==i for i in range(9)])).astype(np.float32)
        candidates=np.zeros((self.n,9,CAND_DIM),np.float32)
        candidates[:,:,:9]=np.eye(9)[None]
        candidates[:,:,9]=np.minimum(eta,100)/40
        candidates[:,:,10]=self.cached_risk
        candidates[:,:,11]=(self.target[:,None]==np.arange(9))
        candidates[:,:,12]=mask
        candidates[:,:,13]=self.rate[:,None]/165 # a fixed visible equipment capability in this proxy
        candidates[:,:,14]=np.maximum(0,1-eta/35)*self.cached_req[:,None]
        candidates[:,:,15]=np.maximum(0,1-eta/60)
        candidates[:,:,16]=np.minimum(np.maximum(0,self.t-self.last_switch),10)[:,None]/10
        state[~fresh,1:9]=0;state[~fresh,3]=0
        state[~fresh,15]=0
        candidates[~fresh,:,10]=0
        self.last_observation=(state,candidates,mask)
        return self.last_observation

    def teacher(self):
        """Strong transparent public-state warm start, not a historical action label."""
        _,c,mask=self.observe();eta=c[:,:,9]*40;risk=c[:,:,10]
        score=np.full((self.n,9),-1e5)
        score[:,0]=-3.
        score[:,1:4]=12.-.14*eta[:,1:4]-6*risk[:,1:4]
        score[:,4]=3.-.14*eta[:,4]-3*risk[:,4]
        score[:,5]=np.where(self.cached_req,13.,-1e5)-.16*eta[:,5]
        score[:,6]=np.where((self.cached_home<3000)&self.cached_req,18.,1.)-.18*eta[:,6]
        score[:,7]=30.
        wait=np.maximum(0,200-self.t-eta[:,8])
        score[:,8]=18.-.18*eta[:,8]-5*risk[:,8]-.5*wait*~self.cached_open
        score+=1.5*(self.target[:,None]==np.arange(9))
        task=np.where(mask,score,-1e8).argmax(1)
        spin=(self.hp_drop>0)|((self.spin)&((self.t-self.public_last_hit<4)|(self.cached_risk[self.ids,self.target]>.5)))
        return task,spin.astype(int)

    def step(self,task,posture):
        state,c,mask=self.last_observation if self.last_observation is not None else self.observe()
        task=np.asarray(task,int);posture=np.asarray(posture,int)
        if (task.shape!=(self.n,) or posture.shape!=(self.n,) or np.any((task<0)|(task>=9))
                or np.any((posture<0)|(posture>1))):
            raise ValueError('Invalid task/posture shape')
        if not mask[self.ids,task].all():raise ValueError('Policy selected a BT-blocked task')
        live=~self.done;fresh=state[:,2].astype(bool)
        self.spin_hit_opportunities+=live&fresh&(self.hp_drop>0)
        self.spin_hit_correct+=live&fresh&(self.hp_drop>0)&(posture==1)
        quiet=live&fresh&(self.t-self.public_last_hit>=4)&(self.cached_risk[self.ids,self.target]<.25)
        self.spin_quiet_opportunities+=quiet;self.spin_quiet_correct+=quiet&(posture==0)
        self.spin=np.where(fresh&live,posture==1,self.spin)
        # Remove invalidated front goals before accepting a new proposal.
        old_invalid=(np.isin(self.target,FRONT)&(self.cached_out<=0))|self.cached_block[self.ids,self.target]
        old_invalid|=(self.target==5)&~self.cached_req
        old_invalid|=self.latch&(self.target!=7)&(self.target!=0)
        old_invalid&=fresh&live
        self.last_invalid=old_invalid.copy()
        self.target[old_invalid]=0;self.remaining[old_invalid]=0
        choice=np.where(task==0,self.target,task)
        change=live&fresh&(choice!=self.target)
        self.gate_errors+=change&~fresh
        self.supply_entries+=change&(choice==7)
        self.switches+=change;self.last_switch[change]=self.t
        self.last_changed=change.copy()
        self.post_out_choices+=change&(self.cached_out<=0)&(choice!=7)
        self.target[change]=choice[change]
        self.remaining[change]=self.root[change,choice[change]]
        self.move_total[change]=self.remaining[change];self.initial_metric[change]=self.root[change]
        self.dock[change]=0
        first=change&np.isin(choice,FRONT)&(self.opening<0);self.opening[first]=self.t
        moving=self.remaining>0
        elapsed=np.minimum(self.remaining,DT*np.where(self.spin,.88,1.))*live*(self.hp>0)
        self.remaining=np.maximum(0,self.remaining-elapsed)
        progressed=self.move_total-self.remaining
        forward=self.travel[self.target]
        advancing=(self.target>0)&live&(self.hp>0)
        new_root=np.minimum(self.initial_metric+progressed[:,None],self.remaining[:,None]+forward)
        self.root[advancing]=new_root[advancing]
        arrived=(self.remaining<=0)&(self.target>0)
        self.root[arrived]=self.travel[self.target[arrived]]
        self.dock=np.where(arrived,self.dock+DT,0)
        idx=min(self.t//DT,210);actual_risk=self.risk[idx,self.ids,self.target]
        exposed=live&(np.isin(self.target,FRONT)|(self.target==8))
        loss=DT*self.damage_rate*actual_risk*np.where(self.spin,.50,1.)*np.where(arrived,1.,.20)*exposed
        before_hp=self.hp.copy();before_out=self.outpost.copy();before_base=self.base.copy();before_home=self.home.copy()
        self.hp=np.maximum(0,self.hp-loss);self.last_hit=np.where(loss>0,self.t+DT,self.last_hit)
        effect=live&arrived&(self.hp>0)
        rate=self.rate*(1-.65*actual_risk)*np.where(self.spin,.80,1.)*DT
        out_effect=effect&np.isin(self.target,FRONT)&(self.outpost>0)
        self.outpost=np.maximum(0,self.outpost-rate*out_effect)
        destroyed=(before_out>0)&(self.outpost<=0);self.out_at[destroyed]=self.t+DT
        open_gate=(self.t>=self.open_at)&(self.outpost<=0)
        self.base=np.maximum(0,self.base-rate*effect*(self.target==8)*open_gate)
        support=effect&(self.target==5)&self.requests[idx]
        self.request_service=np.where(support,self.request_service+DT,0)
        completed=support&(self.request_service>=6)&~self.request_claimed
        self.supports+=completed;self.request_claimed|=completed
        home_loss=DT*self.home_rate*self.requests[idx]*(self.t>=100)*live
        home_loss*=np.where((self.target==6)&effect,.15,np.where(support,.25,1.))
        self.home=np.maximum(0,self.home-home_loss)
        at_supply=effect&(self.target==7)&(self.dock>=2*DT)
        if at_supply.any():
            from rl_bt.healing import HealingEligibility,uc_passive_healing_rate,settle_healing
            for lane in np.flatnonzero(at_supply):
                heal=uc_passive_healing_rate(elapsed_s=self.t,max_hp=MAX_HP,own_base_hp_lost=10000-self.home[lane],
                    eligibility=HealingEligibility(own_supply_active=True,out_of_combat=bool(self.t-self.last_hit[lane]>=6),
                                                   allow_outpost=False))
                self.hp[lane]=settle_healing(hp=float(self.hp[lane]),max_hp=MAX_HP,raw_heal_hp=heal.hp_per_s*DT)
        healing=self.hp>before_hp
        self.last_healed=np.maximum(0,self.hp-before_hp)
        self.bad_heal+=healing&~at_supply
        self.own_damage+=(before_out-self.outpost)+(before_base-self.base)
        self.other_damage+=before_home-self.home
        self.t+=DT
        newly=live&((self.base<=0)|(self.home<=0)|(self.t>=420))
        self.ended[newly]=self.t
        reward=2*(before_out-self.outpost)/1000+6*(before_base-self.base)/10000-8*(before_home-self.home)/10000
        reward-=.35*np.maximum(0,before_hp-self.hp)/MAX_HP+.008*change+.004*self.spin*live
        reward+=.08*completed
        reward+=newly*np.where((self.base<=0)&(self.home>0),3+2*(420-self.t)/420,
                              np.where(self.home<=0,-5.,0.))
        reward*=live
        self.done|=newly;self.total_reward+=reward
        # Receive an age-bounded report. First HP after a gap re-establishes baseline.
        nextidx=min(self.t//DT,210);receive=~self.missing[nextidx]
        request_ended=self.requests[idx]&~self.requests[nextidx]
        self.deadline_losses+=live&request_ended&~self.request_claimed
        self.request_claimed[request_ended]=False;self.request_service[request_ended]=0
        previous_valid=self.age<=self.config['sample_ttl_s']
        self.hp_drop=np.where(receive&previous_valid,np.maximum(0,self.cached_hp-self.hp),0)
        self.public_last_hit=np.where(self.hp_drop>0,self.t,self.public_last_hit)
        self.cached_hp=np.where(receive,self.hp,self.cached_hp)
        self.cached_out=np.where(receive,self.outpost,self.cached_out)
        self.cached_base=np.where(receive,self.base,self.cached_base);self.cached_home=np.where(receive,self.home,self.cached_home)
        self.cached_risk=np.where(receive[:,None],self.risk[nextidx],self.cached_risk)
        self.cached_req=np.where(receive,self.requests[nextidx],self.cached_req)
        self.cached_block=np.where(receive[:,None],self.blocked[nextidx],self.cached_block)
        self.cached_open=np.where(receive,open_gate,self.cached_open)
        self.age=np.where(receive,0,self.age+DT)
        return reward,newly

    def results(self):
        return dict(return_=self.total_reward,enemy_base_zero=(self.base<=0)&(self.home>0),own_base_zero=self.home<=0,
            enemy_base_hp=self.base,own_base_hp=self.home,outpost_zero=self.outpost<=0,outpost_at=self.out_at,
            end_s=self.ended,opening_front_s=self.opening,switches=self.switches,supports=self.supports,
            supply_entries=self.supply_entries,supply_exits=self.supply_exits,bad_heal=self.bad_heal,
            final_hp=self.hp,deadline_losses=self.deadline_losses,post_out_choices=self.post_out_choices,
            simultaneous_base_zero=(self.base<=0)&(self.home<=0),
            gate_errors=self.gate_errors,spin_hit_opportunities=self.spin_hit_opportunities,spin_hit_correct=self.spin_hit_correct,
            spin_quiet_opportunities=self.spin_quiet_opportunities,spin_quiet_correct=self.spin_quiet_correct)
