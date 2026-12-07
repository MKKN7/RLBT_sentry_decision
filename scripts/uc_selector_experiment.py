"""Reproducible UC selector comparison: simulated submitted trajectories only.

All policies share received observations, BT masks, posture and route execution.
Historical data calibrates the inherited stress proxy; it supplies no actions.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rl_bt.uc_selector_benchmark import (SelectorEnv, SelectorModel, ImplicitValues,
                                        ReturnTransformer, expectile_loss, gae)
from scripts.prepare_uc_mission_course import write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root):
    meta=json.loads((root/'registration.json').read_text())
    settings=meta['settings'];course=meta['course']
    with np.load(root/'identities.npz') as f:seeds={k:f[k] for k in f.files}
    return settings,course,np.load(root/'travel.npy'),seeds


def source_files():
    return ['rl_bt/uc_selector_benchmark.py','rl_bt/uc_selector_geometry.py',
            'scripts/uc_selector_experiment.py','scripts/prepare_uc_selector_geometry.py',
            'rl_bt/uc_mission_learning.py','rl_bt/uc_tempo_learning.py','rl_bt/uc_tempo_observation.py']


def register(prepared,geometry,config,out):
    out.mkdir(parents=True,exist_ok=False)
    settings=json.loads(config.read_text());settings['geometry']=json.loads(geometry.read_text())
    with np.load(prepared/'seeds.npz') as f:old={k:f[k] for k in f.files}
    # Exclude all inherited identities and every older final identity file.
    exclude=set(np.concatenate(list(old.values())).tolist())
    old_final=Path('runs/uc_waypoint_advantage_frozen_v3_20261206')
    for p in old_final.glob('*.npz'):
        if 'seed' not in p.name:continue
        with np.load(p) as f:
            for k in f.files:
                if f[k].dtype.kind in 'iu':exclude.update(f[k].ravel().tolist())
    previous_ids=old_final/'fresh_test_ids.npy'
    if previous_ids.exists():exclude.update(np.load(previous_ids).ravel().tolist())
    for p in Path('runs').glob('uc_selector*/identities.npz'):
        with np.load(p) as f:exclude.update(f['test'].tolist())
    rng=np.random.default_rng(settings['fresh_test_seed'])
    final=[]
    while len(final)<settings['test_episodes']:
        x=int(rng.integers(1<<47,(1<<48)-1))
        if x not in exclude:final.append(x);exclude.add(x)
    np.savez_compressed(out/'identities.npz',train=old['train'],
                        dev=old['dev'][:settings['dev_episodes']],test=np.array(final,np.int64))
    np.save(out/'travel.npy',np.load(prepared/'travel.npy'))
    course=json.loads((prepared/'config.json').read_text())
    for name in source_files():
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(Path(name).read_bytes())
    write_json(out/'registration.json',dict(schema='uc_selector_comparison_registration_v1',
        settings=settings,course=course,prepared=str(prepared),registered_at=time.time(),
        sources={p:digest(p) for p in source_files()},config_sha256=digest(config),
        geometry_sha256=digest(geometry),inherited_preparation_sha256=digest(prepared/'manifest.json'),
        historical_use=json.loads((prepared/'historical_use.json').read_text()),
        identity_sha256=digest(out/'identities.npz'),
        travel_sha256=digest(out/'travel.npy'),
        identity_overlap=0,fresh_final_domain=[1<<47,(1<<48)-1],
        prior_final_results_used_for_selection=False,real_action_labels=0,tdt_training_rows=0,
        final_access='Evaluation requires frozen_selection.json; no checkpoint selection on final'))
    print(json.dumps(dict(stage='registered',out=str(out),test=len(final))),flush=True)


class Agent:
    def __init__(self,kind,model=None,*,rtg=0,context=16):
        self.kind=kind;self.model=model;self.initial_rtg=rtg;self.context=context
        self.hidden=None;self.history=[];self.budget=None

    def choose(self,obs,bt,*,sample=False):
        s,c,m=obs;n=len(s)
        if self.kind=='bt':return bt.copy(),np.zeros(n),np.zeros(n)
        if self.kind=='legacy':raise ValueError('Legacy behavior is generated at the environment boundary')
        ts,tc,tm=[torch.as_tensor(x) for x in obs]
        with torch.no_grad():
            if self.kind=='dt':
                if self.budget is None:self.budget=np.full(n,self.initial_rtg,np.float32)
                self.history.append([s.copy(),c.copy(),m.copy(),np.zeros(n,np.int64),self.budget.copy()])
                self.history=self.history[-self.context:]
                hs,hc,hm,ha,hr=[np.stack(v,1) for v in zip(*self.history)]
                timeidx=int(round(s[0,0]*210));times=np.tile(np.arange(timeidx-len(self.history)+1,timeidx+1),(n,1))
                logits=self.model(*[torch.as_tensor(x) for x in [hs,hc,hm,ha,hr,times]])[:,-1]
                values=torch.zeros(n)
            else:
                logits,values,self.hidden=self.model(ts,tc,tm,self.hidden)
            dist=torch.distributions.Categorical(logits=logits)
            action=dist.sample() if sample else logits.argmax(-1)
            result=action.numpy()
            if self.kind=='dt':self.history[-1][3]=result.copy()
            return result,dist.log_prob(action).numpy(),values.numpy()

    def reward(self,value,gamma):
        if self.kind=='dt':self.budget=((self.budget-value)/gamma).astype(np.float32)


def rollout(agent,seeds,travel,course,settings,*,stress=False,collect=False,trace=None):
    env=SelectorEnv(seeds,travel,course,settings,stress=stress)
    rows=[];events=[];proposals=[];pending_records={};open_actions=np.zeros(9,int)
    post_actions=np.zeros(9,int);counts=dict(free_frames=0,network_differences=0,network_target_changes=0,
        mask_errors=0,closed_gate_dispatch=0,arrivals=0,completed_structure=0,completed_support=0,
        withdrawn_before_arrival=0,network_frames=0,stale_live_frames=0,stream_restores=0,
        revoked_requests=0,route_block_updates=0,recovery_exits=0,resume_decisions=0)
    last_task=np.full(env.n,-1);seen_post=np.zeros(env.n,bool)
    previous_fresh=np.ones(env.n,bool);previous_request=env.cached_req.copy()
    previous_block=env.cached_block.copy();previous_exits=np.zeros(env.n,int);resuming=np.zeros(env.n,bool)
    for frame in range(210):
        obs=env.observe();teacher,spin=env.teacher();alive=~env.done;old=env.target.copy()
        oldremain=env.remaining.copy();oldout=env.outpost.copy();oldbase=env.base.copy();oldsupport=env.supports.copy()
        exited=env.supply_exits>previous_exits;previous_exits=env.supply_exits.copy();resuming|=exited
        if agent.kind=='legacy':action=env.legacy_teacher()[0];logp=np.zeros(env.n);value=np.zeros(env.n)
        else:action,logp,value=agent.choose(obs,teacher,sample=collect)
        state,c,mask=obs;free=(mask.sum(1)>1)&alive
        fresh=state[:,2].astype(bool)
        counts['stale_live_frames']+=int((~fresh&alive).sum())
        counts['stream_restores']+=int((fresh&~previous_fresh&alive).sum())
        counts['revoked_requests']+=int((previous_request&~env.cached_req&alive).sum())
        counts['route_block_updates']+=int(((env.cached_block!=previous_block).any(1)&alive).sum())
        counts['recovery_exits']+=int(exited.sum())
        resume=resuming&fresh&(action>0)&(action!=7)
        counts['resume_decisions']+=int(resume.sum());resuming&=~resume
        previous_fresh=fresh;previous_request=env.cached_req.copy();previous_block=env.cached_block.copy()
        counts['free_frames']+=int(free.sum())
        counts['network_differences']+=int((free&(action!=teacher)).sum()) if agent.kind not in ['bt','legacy'] else 0
        counts['network_frames']+=int(alive.sum()) if agent.kind not in ['bt','legacy'] else 0
        counts['mask_errors']+=int((~mask[env.ids,action]).sum())
        if frame==0:open_actions+=np.bincount(action,minlength=9)
        justpost=(state[:,4]<=0)&~seen_post&alive;seen_post|=justpost
        post_actions+=np.bincount(action[justpost],minlength=9)
        if collect:before=tuple(x.copy() for x in obs)
        r,newly=env.step(action,spin);agent.reward(r,settings['gamma'])
        counts['closed_gate_dispatch']+=int((env.last_changed&~state[:,2].astype(bool)).sum())
        is_network=agent.kind not in ['bt','legacy']
        counts['network_target_changes']+=int((env.last_changed&(env.target!=teacher)&is_network).sum())
        if collect:
            nextobs=env.observe()
            rows.append(dict(s=before[0],c=before[1],mask=before[2],a=action.copy(),r=r.copy(),
                done=env.done.copy(),alive=alive.copy(),logp=logp,value=value,
                ns=nextobs[0].copy(),nc=nextobs[1].copy(),nm=nextobs[2].copy(),
                applied=env.applied.copy(),bt=teacher.copy(),free=free.copy()))
        if trace is not None:
            for lane in np.flatnonzero(alive):
                seed=int(seeds[lane]);key=(seed,int(old[lane]))
                if env.last_invalid[lane] and key in pending_records:
                    record=pending_records.pop(key)
                    record['invalidated_s']=frame*2;record['withdrawn_before_arrival']=not record['arrived']
                    counts['withdrawn_before_arrival']+=int(not record['arrived'])
                if env.last_changed[lane]:
                    key=(seed,int(env.target[lane]))
                    record=dict(seed=seed,frame=frame,t_s=frame*2,old=int(old[lane]),
                        new=int(env.target[lane]),submitted=int(action[lane]),bt=int(teacher[lane]),
                        issued_s=int(env.applied_issued[lane]),network_diff=bool(is_network and env.target[lane]!=teacher[lane]),
                        forced_recovery=bool(env.latch[lane]),recovery_exit=bool(exited[lane]),
                        arrived=False,task_completed=False,
                        fresh=bool(state[lane,2]),mask=mask[lane].tolist(),
                        previous_remaining_s=float(oldremain[lane]))
                    events.append(record);pending_records[key]=record
                key=(seed,int(env.target[lane]));record=pending_records.get(key)
                if record is not None and env.remaining[lane]<=0:
                    if not record['arrived']:counts['arrivals']+=1;record['arrival_s']=env.t
                    record['arrived']=True
                    structure=(oldout[lane]>0>=env.outpost[lane]) or (oldbase[lane]>0>=env.base[lane])
                    support=env.supports[lane]>oldsupport[lane]
                    if structure or support:
                        record['task_completed']=True;record['completion_s']=env.t
                        counts['completed_structure']+=int(structure);counts['completed_support']+=int(support)
                if action[lane]!=last_task[lane] or newly[lane] or exited[lane]:
                    proposals.append(dict(seed=seed,frame=frame,t_s=frame*2,action=int(action[lane]),
                        previous_action=int(last_task[lane]),bt=int(teacher[lane]),fresh=bool(state[lane,2]),
                        free=bool(free[lane]),mask=mask[lane].tolist(),target=int(env.target[lane]),
                        arrived=bool(env.remaining[lane]<=0),latch=bool(state[lane,13]),
                        request=bool(state[lane,8]),outpost_observed=float(state[lane,4]),
                        recovery_exit=bool(exited[lane]),done=bool(env.done[lane])))
        last_task=action.copy()
    if trace is not None:
        trace.parent.mkdir(parents=True,exist_ok=True)
        for suffix,records in [('targets',events),('proposals',proposals)]:
            with gzip.open(str(trace)+f'_{suffix}.jsonl.gz','wt') as f:
                for record in records:f.write(json.dumps(record)+'\n')
    counts['opening_actions']=open_actions.tolist();counts['first_post_outpost_actions']=post_actions.tolist()
    return env.results(),({k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else None),counts


def collect_data(root):
    settings,course,travel,seeds=load(root);rng=np.random.default_rng(settings['seed'])
    selected=rng.choice(seeds['train'],settings['offline_episodes'],replace=False)
    chunks=[];behavior=[]
    # Four complete behavior mixtures, all using the same causal mask and posture.
    # Teacher labels used below are decisions actually submitted, not unexecuted alternatives.
    for start in range(0,len(selected),settings['dataset_batch']):
        identity=selected[start:start+settings['dataset_batch']]
        kind=['bt','legacy','old_ppo','explore'][(start//settings['dataset_batch'])%4]
        if kind=='old_ppo':
            from rl_bt.uc_tempo_learning import TempoPolicy
            model=TempoPolicy();model.load_state_dict(torch.load('runs/uc_tempo_training_v3_20261206/93011_selected.pt',weights_only=True))
        class Behavior(Agent):
            def choose(self,obs,bt,*,sample=False):
                if kind=='old_ppo':
                    s,c,m=obs
                    with torch.no_grad():logits,_,_=model(torch.as_tensor(s),torch.as_tensor(c[:,:,:19]),torch.as_tensor(m))
                    a=logits.argmax(1).numpy()
                else:a=bt.copy()
                if kind=='explore':
                    # Sparse task exploration on free decision frames, not white-noise motion.
                    for i in np.flatnonzero((obs[2].sum(1)>1)&(rng.random(len(a))<.22)):
                        a[i]=rng.choice(np.flatnonzero(obs[2][i]))
                return a,np.zeros(len(a)),np.zeros(len(a))
        agent=Agent('legacy') if kind=='legacy' else Behavior('behavior')
        _,data,_=rollout(agent,identity,travel,course,settings,stress=(start//settings['dataset_batch'])%2==1,collect=True)
        chunks.append(data);behavior.extend([kind]*len(identity))
        print(json.dumps(dict(stage='collect',episodes=start+len(identity),behavior=kind)),flush=True)
    data={k:np.concatenate([x[k] for x in chunks],axis=1) for k in chunks[0]}
    # Store time-major episodes and termination masks, preserving full context.
    data.update(seeds=selected,behavior=np.array(behavior))
    np.savez_compressed(root/'offline.npz',**data)
    write_json(root/'dataset_manifest.json',dict(episodes=len(selected),horizon=210,
        live_transitions=int(data['alive'].sum()),free_decisions=int(data['free'].sum()),
        source='synthetic executed episode trajectories; submitted and delay-applied actions separate',
        behavior_counts={k:behavior.count(k) for k in sorted(set(behavior))},
        sha256=digest(root/'offline.npz'),real_labels=0,tdt_rows=0,
        old_behavior_weight='runs/uc_tempo_training_v3_20261206/93011_selected.pt',
        old_behavior_sha256=digest('runs/uc_tempo_training_v3_20261206/93011_selected.pt'),
        training_only=bool(np.isin(selected,seeds['train']).all()),next_observation_is_causal=True))


def summarize(result):
    return {k:float(np.asarray(v,float).mean()) for k,v in result.items()}


def evaluate_dev(agent_factory,seeds,travel,course,settings):
    return {name:summarize(rollout(agent_factory(),seeds,travel,course,settings,stress=stress)[0])
            for name,stress in [('normal',False),('stress',True)]}


def selection_key(summary,bt,settings):
    legal=all(summary[k]['enemy_base_zero']-bt[k]['enemy_base_zero']>=-settings['allowed_terminal_drop']
        and summary[k]['restricted_end_s']-bt[k]['restricted_end_s']<=settings['allowed_extra_seconds']
        and summary[k]['gate_errors']==0 for k in bt)
    return (int(legal),float(np.mean([v['balanced_objective'] for v in summary.values()])))


def save_candidate(model,root,kind,seed,step,dev,bt,settings,*,rtg=None):
    path=root/'models'/f'{kind}_{seed}.pt';meta_path=path.with_suffix('.json')
    key=selection_key(dev,bt,settings)
    previous=json.loads(meta_path.read_text()) if meta_path.exists() else None
    if previous is None or tuple(previous['key'])<key:
        torch.save(model.state_dict(),path)
        write_json(meta_path,dict(kind=kind,seed=seed,step=step,key=key,dev=dev,rtg=rtg,
                                 parameters=sum(p.numel() for p in model.parameters())))
    print(json.dumps(dict(stage=kind,seed=seed,step=step,key=key,selected=previous is None or tuple(previous['key'])<key)),flush=True)


def tensor_data(raw):
    keys=['s','c','mask','a','r','done','alive','ns','nc','nm','free']
    return {k:torch.as_tensor(raw[k],dtype=torch.float32 if raw[k].dtype.kind=='f' else None) for k in keys}


def train_bc(model,data,settings,rng,batches,*,recurrent=False):
    opt=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    if not recurrent:
        flat={k:v.flatten(0,1) for k,v in data.items()};valid=torch.where(flat['free'])[0]
    for _ in range(batches):
        if recurrent:
            ids=rng.integers(0,data['s'].shape[1],settings['ppo_sequence_lanes'])
            s,c,m,a,free=[data[k][:,ids] for k in ['s','c','mask','a','free']]
        else:
            ids=valid[rng.integers(0,len(valid),settings['batch_size'])]
            s,c,m,a,free=[flat[k][ids] for k in ['s','c','mask','a','free']]
        logits,_,_=model(s,c,m)
        loss=(F.cross_entropy(logits.reshape(-1,9),a.reshape(-1),reduction='none')*free.reshape(-1)).sum()/free.sum().clamp(min=1)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    return opt


def iql_update(actor,values,target,data,idx,opt_a,opt_v,settings):
    s,c,m,a,r,done,ns,nc=[data[k][idx] for k in ['s','c','mask','a','r','done','ns','nc']]
    row=torch.arange(len(a))
    with torch.no_grad():target_q,_=target(s,c);min_q=target_q[row,a].min(-1).values
    qs,v=values(s,c)
    loss_v=expectile_loss(min_q-v,settings['iql_expectile'])
    with torch.no_grad():_,nextv=values(ns,nc);td=r+settings['gamma']*(~done)*nextv
    loss_q=(qs[row,a]-td[:,None]).square().mean()
    opt_v.zero_grad();(loss_v+loss_q).backward();nn.utils.clip_grad_norm_(values.parameters(),1);opt_v.step()
    with torch.no_grad():
        qs,v=values(s,c);adv=qs[row,a].min(-1).values-v
        weight=torch.exp(settings['iql_temperature']*adv).clamp(max=100)
        free=data['free'][idx];weight=weight*free
    logits,_,_=actor(s,c,m)
    loss_a=(F.cross_entropy(logits,a,reduction='none')*weight).sum()/weight.sum().clamp(min=1)
    opt_a.zero_grad();loss_a.backward();nn.utils.clip_grad_norm_(actor.parameters(),1);opt_a.step()
    with torch.no_grad():
        for p,q in zip(values.parameters(),target.parameters()):q.lerp_(p,settings['iql_tau'])
    return float(loss_a),float(loss_q),float(loss_v)


def dt_batch(data,rtg,rng,batch,context):
    horizon,lanes=data['a'].shape
    ids=rng.integers(0,lanes,batch);starts=[]
    for lane in ids:
        length=int(data['alive'][:,lane].sum())
        starts.append(int(rng.integers(0,max(1,length))))
    result={k:[] for k in ['s','c','mask','a','rtg','times','valid','free']}
    for lane,start in zip(ids,starts):
        length=min(context,horizon-start);valid=data['alive'][start:start+length,lane].numpy()
        for k in ['s','c','mask','a','free']:
            v=data[k][start:start+length,lane]
            padded=torch.zeros((context,*v.shape[1:]),dtype=v.dtype);padded[:length]=v
            if k=='mask':padded[length:,0]=True
            result[k].append(padded)
        result['rtg'].append(torch.as_tensor(np.pad(rtg[start:start+length,lane],(0,context-length)),dtype=torch.float32))
        result['times'].append(torch.as_tensor(np.pad(np.arange(start,start+length),(0,context-length))))
        result['valid'].append(torch.as_tensor(np.pad(valid,(0,context-length))))
    return {k:torch.stack(v) for k,v in result.items()}


def ppo_update(model,opt,batch,settings,rng):
    adv,returns=gae(batch['r'],batch['value'],batch['done'],batch['alive'],settings['gamma'],settings['gae_lambda'])
    free=batch['free'];mean=adv[free].mean();std=max(adv[free].std(),1e-6)
    adv=(adv-mean)/std
    d={k:torch.as_tensor(v) for k,v in batch.items()}
    d['adv']=torch.as_tensor(adv);d['returns']=torch.as_tensor(returns)
    if not model.recurrent:d={k:v.flatten(0,1) for k,v in d.items()}
    metrics=[]
    for _ in range(settings['ppo_epochs']):
        order=rng.permutation(batch['s'].shape[1] if model.recurrent else batch['s'].shape[0]*batch['s'].shape[1])
        size=settings['ppo_sequence_lanes'] if model.recurrent else settings['ppo_minibatch']
        stop=False
        for start in range(0,len(order),size):
            ids=order[start:start+size]
            b={k:(v[:,ids] if model.recurrent else v[ids]) for k,v in d.items()}
            logits,value,_=model(b['s'],b['c'],b['mask'])
            distribution=torch.distributions.Categorical(logits=logits)
            logp=distribution.log_prob(b['a']);ratio=(logp-b['logp']).exp()
            free=b['free'];live=b['alive'];denom=free.sum().clamp(min=1)
            policy=-(torch.minimum(ratio*b['adv'],ratio.clamp(1-settings['clip'],1+settings['clip'])*b['adv'])*free).sum()/denom
            critic=((value-b['returns']).square()*live).sum()/live.sum().clamp(min=1)
            entropy=(distribution.entropy()*free).sum()/denom
            loss=policy+.5*critic-.005*entropy
            kl=(((ratio-1)-(logp-b['logp']))*free).sum()/denom
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
            metrics.append([float(policy),float(critic),float(entropy),float(kl)])
            if kl>settings['target_kl']:stop=True;break
        if stop:break
    return np.mean(metrics,0).tolist()


def train(root):
    settings,course,travel,seeds=load(root);(root/'models').mkdir(exist_ok=False)
    with np.load(root/'offline.npz') as f:raw={k:f[k] for k in f.files}
    data=tensor_data(raw);flat={k:v.flatten(0,1) for k,v in data.items()}
    valid=torch.where(flat['alive'])[0]
    rtg=np.zeros_like(raw['r']);running=np.zeros(rtg.shape[1])
    for t in range(209,-1,-1):
        running=raw['r'][t]+settings['gamma']*running*(~raw['done'][t]);rtg[t]=running
    budgets=np.quantile(rtg[0],settings['dt_return_quantiles']).tolist()
    write_json(root/'training_return_budgets.json',dict(quantiles=settings['dt_return_quantiles'],budgets=budgets,
        source='discounted training-episode returns only; no development/test true RTG used at inference'))
    bt=evaluate_dev(lambda:Agent('bt'),seeds['dev'],travel,course,settings)
    write_json(root/'development_bt.json',bt)
    for seed in settings['model_seeds']:
        rng=np.random.default_rng(seed);torch.manual_seed(seed)
        actor=SelectorModel();train_bc(actor,data,settings,rng,settings['bc_batches'])
        dev=evaluate_dev(lambda:Agent('bc',actor),seeds['dev'],travel,course,settings)
        save_candidate(actor,root,'bc',seed,settings['bc_batches'],dev,bt,settings)
        bc=copy.deepcopy(actor.state_dict())
        if 'iql' in settings['algorithms']:
            values=ImplicitValues();target=copy.deepcopy(values)
            oa=torch.optim.Adam(actor.parameters(),lr=settings['learning_rate'])
            ov=torch.optim.Adam(values.parameters(),lr=settings['learning_rate'])
            for i in range(1,settings['iql_batches']+1):
                ids=valid[rng.integers(0,len(valid),settings['batch_size'])]
                losses=iql_update(actor,values,target,flat,ids,oa,ov,settings)
                if i%1000==0 or i==settings['iql_batches']:
                    dev=evaluate_dev(lambda:Agent('iql',actor),seeds['dev'],travel,course,settings)
                    save_candidate(actor,root,'iql',seed,i,dev,bt,settings)
            torch.save(values.state_dict(),root/'models'/f'iql_values_{seed}.pt')
        if 'dt' in settings['algorithms']:
            model=ReturnTransformer(settings['context']);opt=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=1e-4)
            for i in range(1,settings['dt_batches']+1):
                b=dt_batch(data,rtg,rng,settings['dt_batch_size'],settings['context'])
                logits=model(b['s'],b['c'],b['mask'],b['a'],b['rtg'],b['times'],b['valid'])
                free=b['free']&b['valid']
                loss=(F.cross_entropy(logits.reshape(-1,9),b['a'].reshape(-1),reduction='none')*free.reshape(-1)).sum()/free.sum().clamp(min=1)
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                if i%600==0 or i==settings['dt_batches']:
                    for budget in budgets:
                        dev=evaluate_dev(lambda:Agent('dt',model,rtg=budget,context=settings['context']),seeds['dev'],travel,course,settings)
                        save_candidate(model,root,'dt',seed,i,dev,bt,settings,rtg=budget)
        for kind in ['ppo','ppo_gru']:
            if kind not in settings['algorithms']:continue
            model=SelectorModel(recurrent=kind=='ppo_gru')
            if kind=='ppo':model.load_state_dict(bc);opt=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
            else:opt=train_bc(model,data,settings,rng,settings['gru_bc_batches'],recurrent=True)
            dev=evaluate_dev(lambda:Agent(kind,model),seeds['dev'],travel,course,settings)
            save_candidate(model,root,kind,seed,0,dev,bt,settings)
            logs=[];batches=[]
            for i in range(1,settings['ppo_rounds']+1):
                identities=rng.choice(seeds['train'],settings['ppo_lanes'],replace=False);batches.append(identities)
                _,batch,_=rollout(Agent(kind,model),identities,travel,course,settings,stress=i%4==0,collect=True)
                metrics=ppo_update(model,opt,batch,settings,rng)
                logs.append(dict(round=i,loss=metrics,return_mean=float(batch['r'].sum(0).mean())))
                if i%settings['checkpoint_every']==0 or i==settings['ppo_rounds']:
                    dev=evaluate_dev(lambda:Agent(kind,model),seeds['dev'],travel,course,settings)
                    save_candidate(model,root,kind,seed,i,dev,bt,settings)
                    write_json(root/'models'/f'{kind}_{seed}_training.json',logs)
            np.savez_compressed(root/'models'/f'{kind}_{seed}_training_identities.npz',batches=np.stack(batches))
    # Resolve algorithm choice from development only, before any final rollout.
    members=[]
    for seed in settings['model_seeds']:
        choices=[json.loads((root/'models'/f'{kind}_{seed}.json').read_text()) for kind in settings['algorithms']]
        chosen=max(choices,key=lambda x:tuple(x['key']))
        chosen['weight_sha256']=digest(root/'models'/f"{chosen['kind']}_{seed}.pt")
        members.append(chosen)
    write_json(root/'frozen_selection.json',dict(members=members,selection='development eligibility then equal objective',
        files={str(p.relative_to(root)):digest(p) for p in (root/'models').glob('*.pt')},
        dataset_sha256=digest(root/'offline.npz'),registration_sha256=digest(root/'registration.json'),
        source_sha256={p:digest(p) for p in source_files()},test_opened=False,
        admission='both final conditions: paired equal-score CI lower >0; terminal cost<=2pp; time<=10s; no gate errors; report each seed'))


def build_agent(root,kind,seed):
    meta=json.loads((root/'models'/f'{kind}_{seed}.json').read_text())
    model=ReturnTransformer(load(root)[0]['context']) if kind=='dt' else SelectorModel(kind=='ppo_gru')
    model.load_state_dict(torch.load(root/'models'/f'{kind}_{seed}.pt',weights_only=True));model.eval()
    return Agent(kind,model,rtg=meta['rtg'] or 0,context=load(root)[0]['context'])


def paired(values,reference,rng):
    d=np.asarray(values,float)-np.asarray(reference,float)
    draws=rng.integers(0,len(d),(2000,len(d)))
    return dict(delta=float(d.mean()),ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist())


def evaluate(root):
    if (root/'final').exists():raise FileExistsError('Final evaluation already started; no reselection or overwrite')
    settings,course,travel,seeds=load(root)
    frozen=json.loads((root/'frozen_selection.json').read_text())
    registration=json.loads((root/'registration.json').read_text())
    if digest(root/'registration.json')!=frozen['registration_sha256']:
        raise ValueError('Frozen registration changed')
    if digest(root/'identities.npz')!=registration['identity_sha256']:
        raise ValueError('Scenario identities changed')
    if digest(root/'travel.npy')!=registration['travel_sha256']:
        raise ValueError('Route proxy changed')
    if digest(root/'offline.npz')!=frozen['dataset_sha256']:
        raise ValueError('Offline dataset changed')
    for name,value in frozen['files'].items():
        if digest(root/name)!=value:raise ValueError('Frozen weight changed: '+name)
    for p,value in frozen['source_sha256'].items():
        if digest(p)!=value:raise ValueError('Training/evaluation source changed: '+p)
    out=root/'final';out.mkdir()
    write_json(out/'started.json',dict(frozen_selection_sha256=digest(root/'frozen_selection.json'),time=time.time()))
    rng=np.random.default_rng(95419);report={}
    keys=['balanced_objective','enemy_base_zero','restricted_end_s','base_difference','control_difference',
          'switches','deadline_losses','supports','supply_entries','supply_exits','bad_heal','gate_errors','outpost_at']
    for condition,stress in [('normal',False),('stress',True)]:
        reference,_,counts=rollout(Agent('bt'),seeds['test'],travel,course,settings,stress=stress,
                                   trace=out/f'{condition}_bt')
        np.savez_compressed(out/f'{condition}_bt.npz',**reference)
        results={};policies={}
        for kind in settings['algorithms']:
            policies[kind]=[]
            for seed in settings['model_seeds']:
                value,_,audit=rollout(build_agent(root,kind,seed),seeds['test'],travel,course,settings,stress=stress,
                    trace=out/f'{condition}_{kind}_{seed}')
                np.savez_compressed(out/f'{condition}_{kind}_{seed}.npz',**value)
                policies[kind].append(value)
                results[f'{kind}_{seed}']=dict(means=summarize(value),audit=audit,
                    paired={k:paired(value[k],reference[k],rng) for k in keys})
                print(json.dumps(dict(stage='final',condition=condition,kind=kind,seed=seed,
                                     objective=results[f'{kind}_{seed}']['paired']['balanced_objective'])),flush=True)
        aggregates={}
        for kind,values in policies.items():
            aggregates[kind]={k:paired(np.mean([v[k] for v in values],0),reference[k],rng) for k in keys}
        selected=[policies[m['kind']][settings['model_seeds'].index(m['seed'])] for m in frozen['members']]
        aggregates['development_selected']={k:paired(np.mean([v[k] for v in selected],0),reference[k],rng) for k in keys}
        report[condition]=dict(bt=summarize(reference),bt_audit=counts,policies=results,
            aggregates=aggregates,seed_aggregation='mean over training seeds per scenario, then paired scenario bootstrap; not a deployed ensemble')
    chosen=[report[k]['aggregates']['development_selected'] for k in report]
    passed=all(x['balanced_objective']['ci95'][0]>0 and x['enemy_base_zero']['delta']>=-.02
               and x['restricted_end_s']['delta']<=10 and x['gate_errors']['delta']==0 for x in chosen)
    per_seed_ok=all(report[condition]['policies'][f"{m['kind']}_{m['seed']}"]['paired']['balanced_objective']['delta']>=0
        and report[condition]['policies'][f"{m['kind']}_{m['seed']}"]['paired']['enemy_base_zero']['delta']>=-.02
        and report[condition]['policies'][f"{m['kind']}_{m['seed']}"]['paired']['restricted_end_s']['delta']<=10
        for condition in report for m in frozen['members'])
    passed=passed and per_seed_ok
    write_json(out/'summary.json',dict(conditions=report,admitted=passed,retain_bt=not passed,
        evidence_level='abstract task-execution simulation with static triangle sight; no live Nav2 or hardware',
        final_episodes_per_condition=len(seeds['test']),real_win_rate=False,
        per_seed_deployment_admission_required=True,development_selection=frozen['members']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['register','collect','train','evaluate'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prepared',type=Path,default=Path('runs/uc_tempo_course_v4_20261206'))
    p.add_argument('--geometry',type=Path,default=Path('runs/uc_selector_geometry_20261206/geometry.json'))
    p.add_argument('--config',type=Path,default=Path('configs/uc_selector_comparison_v1.json'))
    args=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if args.stage=='register':register(args.prepared,args.geometry,args.config,args.out)
    elif args.stage=='collect':collect_data(args.out)
    elif args.stage=='train':train(args.out)
    else:evaluate(args.out)


if __name__=='__main__':main()
