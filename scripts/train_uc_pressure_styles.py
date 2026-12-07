"""Register, train and freeze UC pressure/style task selectors on a new course."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_pressure_learning import PressureEnv,PressurePolicy,STYLE_NAMES
from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import Agent,digest,paired,ppo_update,train_bc,tensor_data,source_files as old_sources


def sources():
    return list(dict.fromkeys(old_sources()+['rl_bt/uc_selector_shadow.py',
        'rl_bt/uc_pressure_observation.py','rl_bt/uc_pressure_learning.py','rl_bt/uc_pressure_shadow.py','rl_bt/uc_selector_numpy.py',
        'scripts/prepare_uc_pressure_course.py','scripts/train_uc_pressure_styles.py']))


def load(root):
    r=json.loads((root/'registration.json').read_text())
    with np.load(root/'identities.npz') as f:ids={k:f[k] for k in f.files}
    return r['settings'],r['course'],np.load(root/'travel.npy'),ids


def register(prepared,config,out):
    out.mkdir(parents=True,exist_ok=False)
    settings=json.loads(config.read_text());settings['geometry']=json.loads((prepared/'geometry.json').read_text())
    with np.load(prepared/'stations.npz') as f:settings['stations']={k:f[k].tolist() for k in f.files}
    source_course=Path('runs/uc_tempo_course_v4_20261206')
    with np.load(source_course/'seeds.npz') as f:
        train=f['train'];dev=f['dev'][:settings['dev_episodes']];used=set(np.concatenate([f[k] for k in f.files]))
    for p in Path('runs').glob('uc_*/identities.npz'):
        with np.load(p) as f:
            if 'test' in f.files:used.update(f['test'].tolist())
    rng=np.random.default_rng(settings['test_seed']);test=[]
    while len(test)<settings['test_episodes']:
        seed=int(rng.integers(1<<46,(1<<47)-1))
        if seed not in used:test.append(seed);used.add(seed)
    np.savez_compressed(out/'identities.npz',train=train,dev=dev,test=np.array(test,np.int64))
    np.save(out/'travel.npy',np.load(prepared/'travel.npy'))
    for name in sources():
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(Path(name).read_bytes())
    previous=Path('runs/uc_selector_comparison_v1_20261206')
    weights=[previous/'models'/f'ppo_{seed}.pt' for seed in [95403,95407,95411]]
    write_json(out/'registration.json',dict(schema='uc_pressure_styles_registration_v1',time=time.time(),
        settings=settings,course=json.loads((prepared/'course.json').read_text()),
        geometry_preparation_sha256=digest(prepared/'manifest.json'),prepared=str(prepared),
        config_sha256=digest(config),sources={p:digest(p) for p in sources()},
        identity_sha256=digest(out/'identities.npz'),travel_sha256=digest(out/'travel.npy'),
        previous_weights={str(p):digest(p) for p in weights},previous_weight_order=[str(p) for p in weights],
        historical_use_sha256=digest(source_course/'historical_use.json'),real_action_labels=0,tdt_training_rows=0,
        style_labels_are_actor_inputs=False,own_preference_is_visible=True,
        admission='mixed/stress paired objective CI lower>0; base-terminal cost<=2pp; time<=10s; zero gate/bad-heal errors; report all style strata and training seeds',
        style_effect='same frozen network preference .85 vs .2; report behaviour, payoff and cost without reselection',
        event_probes='new test subset: front task blocked at18s, all-source gap120..140s, HP100 at200s; no parameter selection'))
    print(json.dumps(dict(stage='registered',test=len(test),out=str(out))),flush=True)


def make_agent(root,kind,seed=None):
    if kind=='bt':return Agent('bt')
    if kind=='previous':
        from rl_bt.uc_selector_benchmark import SelectorModel
        model=SelectorModel();model.load_state_dict(torch.load(Path('runs/uc_selector_comparison_v1_20261206/models')/f'ppo_{seed}.pt',weights_only=True))
        class OldAgent(Agent):
            def choose(self,obs,bt,*,sample=False):
                return super().choose((obs[0][:,:32],obs[1][:,:,:23],obs[2]),bt,sample=sample)
        return OldAgent('ppo',model)
    model=PressurePolicy();model.load_state_dict(torch.load(root/'models'/f'{seed}.pt',weights_only=True))
    return Agent('ppo',model)


def rollout(agent,seeds,travel,course,settings,*,condition='mixed',preference=.85,collect=False,trace=None,events=False,
            preference_schedule=None):
    e=PressureEnv(seeds,travel,course,settings,condition=condition,preference=preference)
    buffers=[];records=[];proposals=[];snapshots=[];active={};last_proposal=np.full(e.n,-1)
    previous_fresh=np.ones(e.n,bool);last_exits=np.zeros(e.n,int)
    counts=Counter();opening=Counter();post=Counter();seen_post=np.zeros(e.n,bool)
    for frame in range(210):
        if preference_schedule and e.t in preference_schedule:
            e.attack_preference[:]=preference_schedule[e.t]
            counts['explicit_preference_updates']+=int((~e.done).sum())
        if events:
            if e.t==18:
                exposed=np.isin(e.target,[1,2,3])&~e.done
                for lane in np.flatnonzero(exposed):
                    e.blocked[frame:frame+8,lane,e.target[lane]]=True
                    e.cached_block[lane,e.target[lane]]=True
                counts['block_exposed']+=int(exposed.sum())
            if 120<=e.t<140:e.age[:]=max(4,e.t-118)
            if e.t==140:e.age[:]=0
            if e.t==200:
                live=~e.done;e.hp[live]=100;e.cached_hp[live]=100;e.age[live]=0
                counts['health_shock_exposed']+=int(live.sum())
        obs=e.observe();bt,spin=e.teacher();s,c,m=obs
        exited=e.supply_exits>last_exits;last_exits=e.supply_exits.copy()
        live=~e.done;fresh=s[:,2].astype(bool);old=e.target.copy();oldout=e.outpost.copy();oldbase=e.base.copy();old_support=e.supports.copy()
        action,logp,value=agent.choose(obs,bt,sample=collect)
        free=(m.sum(1)>1)&live
        counts['free_frames']+=int(free.sum());counts['mask_errors']+=int((~m[e.ids,action]).sum())
        counts['same_observation_bt_differences']+=int(((action!=bt)&free).sum())
        risk_event=(np.abs(c[e.ids,e.target,26])>=.2)&fresh&live&np.isin(e.target,[1,2,3,8])
        counts['active_risk_updates']+=int(risk_event.sum())
        counts['risk_update_different_proposals']+=int((risk_event&(action>0)&(action!=e.target)&(action!=7)).sum())
        counts['restores']+=int((fresh&~previous_fresh&live).sum());counts['stale_frames']+=int((~fresh&live).sum())
        counts['recovery_exits']+=int(exited.sum())
        if events and e.t==200:counts['health_shock_recovery']+=int((live&(action==7)).sum())
        if frame==0:opening.update(action[live].tolist())
        justpost=(s[:,4]<=0)&~seen_post&live;seen_post|=justpost;post.update(action[justpost].tolist())
        r,newly=e.step(action,spin)
        counts['closed_gate_dispatch']+=int((e.last_changed&~fresh).sum())
        counts['front_to_other_front']+=int((e.last_changed&np.isin(old,[1,2,3])&np.isin(e.target,[1,2,3])).sum())
        if events and frame==9:
            counts['blocked_target_cleared']+=int((e.last_invalid&np.isin(old,[1,2,3])&(e.target!=old)).sum())
        if collect:
            buffers.append(dict(s=s.copy(),c=c.copy(),mask=m.copy(),a=action.copy(),r=r.copy(),
                done=e.done.copy(),alive=live.copy(),logp=logp,value=value,free=free.copy(),
                ns=s.copy(),nc=c.copy(),nm=m.copy(),applied=e.applied.copy(),bt=bt.copy()))
        if trace is not None:
            if isinstance(agent.model,PressurePolicy) and frame in [0,10,20,40,60,80]:
                for lane in np.flatnonzero(free)[:8]:
                    snapshots.append(dict(seed=int(seeds[lane]),t_s=frame*2,state=s[lane].tolist(),
                        candidates=c[lane].tolist(),mask=m[lane].tolist(),submitted=int(action[lane])))
            for lane in np.flatnonzero(live):
                key=int(seeds[lane]);prev=active.get(lane)
                if prev is not None and exited[lane] and prev['new']==7:
                    prev['completed']=True;prev['completion_s']=frame*2
                if e.last_changed[lane] or e.last_invalid[lane]:
                    if prev is not None:
                        prev['end_s']=e.t;prev['ended_before_arrival']=not prev['arrived']
                        prev['invalidated']=bool(e.last_invalid[lane])
                    if e.last_changed[lane]:
                        rec=dict(seed=key,frame=frame,t_s=frame*2,old=int(old[lane]),new=int(e.target[lane]),
                            proposal=int(action[lane]),bt=int(bt[lane]),issued_s=int(e.applied_issued[lane]),
                            fresh=bool(fresh[lane]),forced=bool(e.latch[lane]),arrived=False,completed=False,
                            outpost_observed=float(s[lane,4]),risk=float(c[lane,e.target[lane],10]),
                            risk_valid=bool(c[lane,e.target[lane],17]),ally_cover=float(c[lane,e.target[lane],23]),
                            actual_styles=e.agents.last_style[lane].tolist())
                        records.append(rec);active[lane]=rec
                    else:active.pop(lane,None)
                rec=active.get(lane)
                if rec is not None:
                    if e.remaining[lane]<=0 and not rec['arrived']:rec['arrived']=True;rec['arrival_s']=e.t
                    completed=(rec['new'] in [1,2,3] and oldout[lane]>0>=e.outpost[lane])
                    completed|=(rec['new']==8 and oldbase[lane]>0>=e.base[lane])
                    completed|=(rec['new']==5 and e.supports[lane]>old_support[lane])
                    completed|=(rec['new']==7 and exited[lane])
                    if completed:rec['completed']=True;rec['completion_s']=e.t
                if action[lane]!=last_proposal[lane] or e.last_changed[lane] or exited[lane] or (fresh[lane] and not previous_fresh[lane]):
                    proposals.append(dict(seed=key,frame=frame,t_s=frame*2,action=int(action[lane]),bt=int(bt[lane]),
                        target=int(e.target[lane]),mask=m[lane].tolist(),fresh=bool(fresh[lane]),
                        free=bool(free[lane]),recovery_exit=bool(exited[lane]),
                        observed_outpost=float(s[lane,4]),risk=c[lane,:,10].tolist(),
                        cue_valid=c[lane,:,17].astype(bool).tolist(),ally_cover=c[lane,:,23].tolist(),
                        style_preference=float(e.attack_preference[lane])))
        last_proposal=action.copy();previous_fresh=fresh
    counts['opening_actions']=dict(opening);counts['first_post_outpost_actions']=dict(post)
    counts['agent_style_changes']=int(e.agents.switches.sum())
    counts['style_exposure_counts']={name:int(e.style_exposure[:,i].sum()) for i,name in enumerate(STYLE_NAMES)}
    if trace is not None:
        for suffix,rows in [('targets',records),('proposals',proposals),('snapshots',snapshots)]:
            with gzip.open(str(trace)+f'_{suffix}.jsonl.gz','wt') as f:
                for row in rows:f.write(json.dumps(row)+'\n')
    data={k:np.stack([row[k] for row in buffers]) for k in buffers[0]} if buffers else None
    return e.results(),data,dict(counts)


def dev_score(agent_factory,ids,travel,course,settings):
    output={}
    for condition in settings['dev_conditions']:
        r,_,_=rollout(agent_factory(),ids,travel,course,settings,condition=condition)
        output[condition]={k:float(np.asarray(v,float).mean()) for k,v in r.items()}
    return output


def key(result,bt,settings):
    eligible=all(result[c]['enemy_base_zero']-bt[c]['enemy_base_zero']>=-settings['allowed_terminal_drop']
        and result[c]['restricted_end_s']-bt[c]['restricted_end_s']<=settings['allowed_extra_seconds']
        and result[c]['bad_heal']==result[c]['gate_errors']==0 for c in bt)
    return [int(eligible),float(np.mean([v['balanced_objective'] for v in result.values()])),
            float(np.mean([v['forward_fraction'] for v in result.values()]))]


def train(root):
    settings,course,travel,ids=load(root);(root/'models').mkdir(exist_ok=False)
    rng=np.random.default_rng(settings['seed']);chosen=rng.choice(ids['train'],settings['bc_episodes'],replace=False)
    chunks=[]
    # This dataset contains actual synthetic teacher submissions; no inferred demo
    # actions, unexecuted branches, true style IDs or TDT supervisory labels.
    for start in range(0,len(chosen),128):
        batch=chosen[start:start+128];pref=rng.choice(settings['train_preferences'],len(batch))
        _,data,_=rollout(Agent('bt'),batch,travel,course,settings,
            condition=settings['dev_conditions'][(start//128)%len(settings['dev_conditions'])],preference=pref,collect=True)
        chunks.append(data)
    data={k:np.concatenate([x[k] for x in chunks],1) for k in chunks[0]}
    # BC needs only submitted state/action rows; do not present placeholder next
    # fields as a new offline-RL transition archive.
    bcdata={k:data[k] for k in ['s','c','mask','a','alive','free']}
    np.savez_compressed(root/'bc_submissions.npz',**bcdata,seeds=chosen)
    write_json(root/'dataset_manifest.json',dict(episodes=len(chosen),live_submissions=int(data['alive'].sum()),
        free_decisions=int(data['free'].sum()),real_action_labels=0,tdt_rows=0,
        source='actual synthetic teacher task submissions; no offline transition/next-state claim',
        dataset_sha256=digest(root/'bc_submissions.npz'),training_identities_only=bool(np.isin(chosen,ids['train']).all())))
    torchdata={k:torch.as_tensor(v) for k,v in bcdata.items()}
    bt=dev_score(lambda:Agent('bt'),ids['dev'],travel,course,settings)
    write_json(root/'development_bt.json',bt)
    previous=json.loads((root/'registration.json').read_text())['previous_weight_order'];selections=[]
    for number,seed in enumerate(settings['model_seeds']):
        torch.manual_seed(seed);rng=np.random.default_rng(seed);model=PressurePolicy()
        model.load_previous(torch.load(previous[number],weights_only=True))
        opt=train_bc(model,torchdata,settings,rng,settings['bc_batches'])
        logs=[];batches=[];best=None;selected=None
        for iteration in range(settings['ppo_rounds']+1):
            if iteration:
                identities=rng.choice(ids['train'],settings['ppo_lanes'],replace=False);batches.append(identities)
                pref=rng.choice(settings['train_preferences'],len(identities))
                condition=settings['conditions'][(iteration-1)%len(settings['conditions'])]
                _,batch,_=rollout(Agent('ppo',model),identities,travel,course,settings,
                    condition=condition,preference=pref,collect=True)
                metrics=ppo_update(model,opt,batch,settings,rng)
                logs.append(dict(round=iteration,condition=condition,loss=metrics,
                    received_return=float(batch['r'].sum(0).mean()),free_frames=int(batch['free'].sum())))
            if iteration%settings['checkpoint_every']==0 or iteration==settings['ppo_rounds']:
                result=dev_score(lambda:Agent('ppo',model),ids['dev'],travel,course,settings)
                score=key(result,bt,settings)
                if best is None or tuple(score)>tuple(best):
                    best=score;selected=dict(seed=seed,round=iteration,key=score,dev=result,
                        warmstart_path=previous[number],warmstart_sha256=digest(previous[number]),
                        parameters=sum(p.numel() for p in model.parameters()))
                    torch.save(model.state_dict(),root/'models'/f'{seed}.pt')
                    write_json(root/'models'/f'{seed}.json',selected)
                write_json(root/'models'/f'{seed}_training.json',logs)
                print(json.dumps(dict(stage='train',seed=seed,round=iteration,key=score,selected_round=selected['round'])),flush=True)
        np.savez_compressed(root/'models'/f'{seed}_identities.npz',batches=np.stack(batches))
        selections.append(selected)
    write_json(root/'frozen_selection.json',dict(members=selections,selection='development only; eligibility, equal objective, then forward fraction',
        weights={str(p.relative_to(root)):digest(p) for p in (root/'models').glob('*.pt')},
        registration_sha256=digest(root/'registration.json'),identities_sha256=digest(root/'identities.npz'),
        travel_sha256=digest(root/'travel.npy'),sources={p:digest(p) for p in sources()},
        real_action_labels=0,tdt_training_rows=0,test_opened=False))


def evaluate(root):
    settings,course,travel,ids=load(root);frozen=json.loads((root/'frozen_selection.json').read_text())
    for name,value in frozen['weights'].items():
        if digest(root/name)!=value:raise ValueError('Frozen weight changed')
    for p,value in frozen['sources'].items():
        if digest(p)!=value:raise ValueError('Frozen source changed: '+p)
    for field,name in [('registration_sha256','registration.json'),('identities_sha256','identities.npz'),('travel_sha256','travel.npy')]:
        if digest(root/name)!=frozen[field]:raise ValueError('Frozen input changed')
    out=root/'final';out.mkdir(exist_ok=False)
    write_json(out/'started.json',dict(time=time.time(),frozen_sha256=digest(root/'frozen_selection.json')))
    rng=np.random.default_rng(96319);report={};endpoints=['balanced_objective','enemy_base_zero','restricted_end_s',
        'forward_fraction','sentry_base_progress','sentry_outpost_progress','switches','deadline_losses',
        'supports','self_dead','bad_heal','gate_errors','base_difference','control_difference']
    for condition in settings['conditions']:
        bt,_,btaudit=rollout(Agent('bt'),ids['test'],travel,course,settings,condition=condition,trace=out/f'{condition}_bt')
        np.savez_compressed(out/f'{condition}_bt.npz',**bt);models={};all_values=[]
        for seed in settings['model_seeds']:
            result,_,audit=rollout(make_agent(root,'new',seed),ids['test'],travel,course,settings,
                condition=condition,trace=out/f'{condition}_{seed}')
            np.savez_compressed(out/f'{condition}_{seed}.npz',**result);all_values.append(result)
            models[str(seed)]=dict(paired={k:paired(result[k],bt[k],rng) for k in endpoints},audit=audit,
                means={k:float(np.asarray(v,float).mean()) for k,v in result.items()})
            print(json.dumps(dict(stage='final',condition=condition,seed=seed,
                objective=models[str(seed)]['paired']['balanced_objective'])),flush=True)
        # Previous frozen MLP receives the same original feature columns and masks.
        old_values=[]
        for oldseed in [95403,95407,95411]:
            result,_,_=rollout(make_agent(root,'previous',oldseed),ids['test'],travel,course,settings,condition=condition)
            np.savez_compressed(out/f'{condition}_previous_{oldseed}.npz',**result);old_values.append(result)
        average={k:paired(np.mean([v[k] for v in all_values],0),bt[k],rng) for k in endpoints}
        versus_previous={k:paired(np.mean([v[k] for v in all_values],0),np.mean([v[k] for v in old_values],0),rng) for k in endpoints}
        report[condition]=dict(bt={k:float(np.asarray(v,float).mean()) for k,v in bt.items()},bt_audit=btaudit,
            models=models,paired_average=average,versus_previous=versus_previous)
    style_results={}
    for preference in [.2,.5,.85]:
        per_seed=[]
        for seed in settings['model_seeds']:
            if preference==.85:
                with np.load(out/f'mixed_{seed}.npz') as f:result={k:f[k] for k in f.files}
            else:
                result,_,_=rollout(make_agent(root,'new',seed),ids['test'],travel,course,settings,preference=preference)
                np.savez_compressed(out/f'self_style_{preference}_{seed}.npz',**result)
            per_seed.append(result)
        style_results[str(preference)]={k:float(np.mean([v[k].astype(float).mean() for v in per_seed])) for k in endpoints}
    # Runtime preference changes are a separate frozen probe, not training labels.
    style_schedule={}
    for seed in settings['model_seeds']:
        result,_,audit=rollout(make_agent(root,'new',seed),ids['test'][:128],travel,course,settings,
            preference=.85,preference_schedule={40:.2,80:.85},trace=out/f'style_schedule_{seed}')
        np.savez_compressed(out/f'style_schedule_{seed}.npz',**result);style_schedule[str(seed)]=audit
    events={}
    for seed in settings['model_seeds']:
        r,_,audit=rollout(make_agent(root,'new',seed),ids['test'][:128],travel,course,settings,
            condition='stress',events=True,trace=out/f'events_{seed}')
        np.savez_compressed(out/f'events_{seed}.npz',**r);events[str(seed)]=audit
    accepted=all(report[c]['paired_average']['balanced_objective']['ci95'][0]>0
        and report[c]['paired_average']['enemy_base_zero']['delta']>=-.02
        and report[c]['paired_average']['restricted_end_s']['delta']<=10 for c in ['mixed','stress'])
    accepted&=all(m['audit']['closed_gate_dispatch']==m['audit']['mask_errors']==0
        and m['means']['bad_heal']==0 for c in report.values() for m in c['models'].values())
    accepted&=all(m['paired']['balanced_objective']['delta']>=0 for c in ['mixed','stress'] for m in report[c]['models'].values())
    write_json(out/'summary.json',dict(conditions=report,self_style=style_results,self_style_schedule=style_schedule,event_probes=events,
        admitted=accepted,deployment='shadow_only',weights_reselected_after_final=False,
        final_identity_count=len(ids['test']),self_style_is_learned_only_if_behaviour_changes=True,
        evidence='station ETA and abstract score/HP accounting; no physical combat or Nav2 loop'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','train','evaluate'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prepared',type=Path,default=Path('runs/uc_pressure_geometry_v2_20261206'))
    p.add_argument('--config',type=Path,default=Path('configs/uc_pressure_styles_v1.json'))
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if a.stage=='register':register(a.prepared,a.config,a.out)
    elif a.stage=='train':train(a.out)
    else:evaluate(a.out)


if __name__=='__main__':main()
