"""Synthetic UC mission BC warm start followed by actual on-policy PPO.

Only training group seeds generate trajectories; dev selects checkpoints.
This entrypoint never opens the final-test seeds.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_mission_learning import MissionEnv, MissionPolicy, DT
from scripts.prepare_uc_mission_course import write_json


def tensors(obs):
    return tuple(torch.as_tensor(x) for x in obs)


def choose(model,obs,*,sample=False):
    with torch.no_grad():
        a,b,v=model(*tensors(obs));da,db=Categorical(logits=a),Categorical(logits=b)
        task=da.sample() if sample else a.argmax(-1)
        posture=db.sample() if sample else b.argmax(-1)
        active=torch.as_tensor(obs[0][:,2])
        logp=da.log_prob(task)+active*db.log_prob(posture)
    return task.numpy(),posture.numpy(),logp.numpy(),v.numpy()


def rollout(model,seeds,travel,config,*,stress=False,sample=False,collect=False,trace=0):
    env=MissionEnv(seeds,travel,config,stress=stress);rows=[];frames=[]
    differing=0;forwards=0;free=0;resume_due=np.full(env.n,-1);resume_ok=np.zeros(env.n,int)
    post_due=np.full(env.n,-1);post_ok=np.zeros(env.n,int);post_seen=np.zeros(env.n,bool)
    for tick in range(420//DT):
        obs=env.observe();baseline=env.teacher()
        if model is None:
            task,posture=baseline;logp=np.zeros(env.n);value=np.zeros(env.n)
        else:
            task,posture,logp,value=choose(model,obs,sample=sample)
            forwards+=int((obs[0][:,2]>0).sum())
            eligible=obs[2].sum(1)>1
            differing+=int(((task!=baseline[0])&eligible).sum());free+=int(eligible.sum())
        exits=env.last_exited.copy()
        # teacher() calls observe idempotently; capture exits by cumulative delta instead below.
        if tick==0:previous_exits=np.zeros(env.n,int)
        exits=env.supply_exits>previous_exits;previous_exits=env.supply_exits.copy()
        resume_due[exits]=env.t
        resolved=(resume_due>=0)&(task>0)&(task!=7)&obs[0][:,2].astype(bool)
        resume_ok+=resolved;resume_due[resolved]=-1
        newly_post=(env.cached_out<=0)&~post_seen;post_seen|=newly_post
        post_due[newly_post]=env.t
        resolved_post=(post_due>=0)&(task>0)&~np.isin(task,[1,2,3,7])&obs[0][:,2].astype(bool)
        post_ok+=resolved_post;post_due[resolved_post]=-1
        old=env.target.copy();hp=env.hp.copy();remaining=env.remaining.copy()
        reward,done=env.step(task,posture)
        if collect:rows.append((*[x.copy() for x in obs],task,posture,logp,value,reward,done,*baseline))
        if trace:
            frames.append(dict(state=obs[0][:trace].copy(),candidates=obs[1][:trace].copy(),
                mask=obs[2][:trace].copy(),task=task[:trace].copy(),posture=posture[:trace].copy(),
                shadow_bt=baseline[0][:trace].copy(),old_target=old[:trace],target=env.target[:trace].copy(),
                hp_before=hp[:trace],hp_after=env.hp[:trace].copy(),remaining_before=remaining[:trace],
                remaining_after=env.remaining[:trace].copy(),healed=env.last_healed[:trace].copy(),
                latch=env.latch[:trace].copy(),changed=env.last_changed[:trace].copy(),
                invalidated=env.last_invalid[:trace].copy(),exited=exits[:trace],done=env.done[:trace].copy(),
                outpost=env.outpost[:trace].copy(),base=env.base[:trace].copy(),home=env.home[:trace].copy()))
    result=env.results();result.update(resume_reselections=resume_ok,post_out_reselections=post_ok,
        post_out_seen=post_seen.astype(int),remaining_resume_due=(resume_due>=0).astype(int))
    info=dict(network_forward_rows=forwards,same_observation_different_bt=differing,free_choice_rows=free)
    packed={k:np.stack([row[k] for row in frames]) for k in frames[0]} if frames else {}
    return result,rows,info,packed


def bc_data(seeds,travel,config,rng):
    # Exploratory synthetic-teacher states, never historical action labels.
    used=rng.choice(seeds,512,replace=False)
    env=MissionEnv(used,travel,config)
    data=[[] for _ in range(5)]
    for _ in range(420//DT):
        obs=env.observe();task,posture=env.teacher()
        for dest,value in zip(data,(*obs,task,posture)):dest.append(value.copy())
        random_task=np.array([rng.choice(np.flatnonzero(m)) for m in obs[2]])
        executed=np.where(rng.random(env.n)<.15,random_task,task)
        executed_post=np.where(rng.random(env.n)<.1,rng.integers(0,2,env.n),posture)
        env.step(executed,executed_post)
    return tuple(torch.as_tensor(np.concatenate(x)) for x in data),used


def ppo_update(model,opt,rows,config,rng):
    s,c,m,a,p,oldlog,v,r,done=(np.stack([row[j] for row in rows]) for j in range(9))
    ta,tp=(np.stack([row[j] for row in rows]) for j in [9,10])
    settings=config['training'];adv=np.zeros_like(r);last=np.zeros(r.shape[1]);nextv=np.zeros_like(last)
    for k in reversed(range(len(rows))):
        live=1-done[k].astype(float)
        delta=r[k]+settings['gamma']*nextv*live-v[k]
        last=delta+settings['gamma']*settings['gae_lambda']*live*last
        adv[k]=last;nextv=v[k]
    ret=adv+v;adv=(adv-adv.mean())/(adv.std()+1e-8)
    arrays=[torch.as_tensor(x.reshape((-1,)+x.shape[2:])) for x in (s,c,m,a,p,oldlog,adv,ret,ta,tp)]
    total=len(arrays[0]);stats=[]
    for _ in range(settings['ppo_epochs']):
        order=rng.permutation(total)
        for start in range(0,total,settings['minibatch']):
            x,y,mask,act,post,logold,at,rt,teach_a,teach_p=[z[order[start:start+settings['minibatch']]] for z in arrays]
            al,pl,value=model(x,y,mask);da,db=Categorical(logits=al),Categorical(logits=pl)
            log=da.log_prob(act)+x[:,2]*db.log_prob(post)
            ratio=(log-logold).exp();clipped=ratio.clamp(1-settings['clip'],1+settings['clip'])
            policy=-torch.minimum(ratio*at,clipped*at).mean()
            value_loss=.5*(value-rt).square().mean()
            entropy=(da.entropy()+x[:,2]*db.entropy()).mean()
            loss=policy+.5*value_loss-settings['entropy']*entropy
            auxiliary=F.cross_entropy(al,teach_a)+(F.cross_entropy(pl,teach_p,reduction='none')*x[:,2]).mean()
            loss+=settings.get('teacher_auxiliary',0.)*auxiliary
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
            stats.append([float(policy.detach()),float(value_loss.detach()),float(entropy.detach())])
    return np.mean(stats,axis=0).tolist()


def train(prepared,out,*,rounds=None,seeds_override=None):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads((prepared/'config.json').read_text());settings=config['training']
    if rounds is not None:settings['ppo_rounds']=rounds
    travel=np.load(prepared/'travel.npy')
    with np.load(prepared/'seeds.npz') as raw:
        train_seeds=raw['train'];dev=raw['dev'][:256] # final test array is never accessed
    seeds=settings['seeds'] if seeds_override is None else seeds_override
    write_json(out/'registration.json',dict(prepared=str(prepared),config=config,seeds=seeds,
        final_test_opened=False,checkpoint_selection='dev mean return every 10 rounds including BC; selected stage recorded; final PPO retained',
        prepared_manifest_sha256=sha256(prepared/'manifest.json'),
        source_sha256={p:sha256(Path(p)) for p in ['rl_bt/uc_mission_learning.py','scripts/train_uc_mission.py']}))
    for seed in seeds:
        started=time.monotonic();rng=np.random.default_rng(seed);torch.manual_seed(seed)
        model=MissionPolicy();opt=torch.optim.Adam(model.parameters(),lr=settings['lr'])
        data,bc_seeds=bc_data(train_seeds,travel,config,rng)
        for _ in range(settings['bc_batches']):
            ids=rng.integers(0,len(data[0]),settings['bc_batch_size'])
            state,c,mask,task,posture=[x[ids] for x in data]
            a,b,_=model(state,c,mask)
            loss=F.cross_entropy(a,task)+(F.cross_entropy(b,posture,reduction='none')*state[:,2]).mean()
            opt.zero_grad();loss.backward();opt.step()
        torch.save(model.state_dict(),out/f'{seed}_bc.pt');del data
        initial=rollout(model,dev,travel,config)[0]
        best=float(initial['return_'].mean());best_round=0;torch.save(model.state_dict(),out/f'{seed}_dev_selected.pt')
        print(json.dumps(dict(seed=seed,stage='bc',dev_return=best,elapsed_s=time.monotonic()-started)),flush=True)
        log=[];used_batches=[]
        for iteration in range(settings['ppo_rounds']):
            batch=rng.choice(train_seeds,settings['lanes'],replace=False)
            used_batches.append(batch.copy())
            result,rows,_,_=rollout(model,batch,travel,config,sample=True,collect=True,
                                  stress=iteration%4==3)
            losses=ppo_update(model,opt,rows,config,rng)
            entry=dict(iteration=iteration+1,train_return=float(result['return_'].mean()),losses=losses)
            if (iteration+1)%10==0 or iteration+1==settings['ppo_rounds']:
                validation=rollout(model,dev,travel,config)[0];score=float(validation['return_'].mean())
                entry['dev_return']=score
                if score>best:
                    best=score;best_round=iteration+1;torch.save(model.state_dict(),out/f'{seed}_dev_selected.pt')
                print(json.dumps(dict(seed=seed,**entry,elapsed_s=time.monotonic()-started)),flush=True)
            log.append(entry)
            write_json(out/f'{seed}_training.json',dict(log=log,bc_generated_rows=512*210,
                ppo_environment_steps=(iteration+1)*settings['lanes']*210,best_dev_return=best,best_round=best_round))
        torch.save(model.state_dict(),out/f'{seed}_ppo_final.pt')
        np.savez_compressed(out/f'{seed}_train_scenarios.npz',bc=bc_seeds,ppo=np.stack(used_batches))
    write_json(out/'complete.json',dict(seeds=seeds,weights={p.name:sha256(p) for p in out.glob('*.pt')},
        parameter_count=sum(x.numel() for x in MissionPolicy().parameters()),final_test_opened=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--rounds',type=int);p.add_argument('--seeds',type=int,nargs='+')
    a=p.parse_args();train(a.prepared,a.out,rounds=a.rounds,seeds_override=a.seeds)
