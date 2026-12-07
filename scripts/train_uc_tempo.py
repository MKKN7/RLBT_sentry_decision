"""Train UC tempo policy with explicit equal base/control objective and BT BC."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_tempo_learning import TempoEnv,TempoPolicy
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_mission import tensors,choose,ppo_update


def rollout(policy,seeds,travel,config,*,stress=False,sample=False,collect=False,trace=False):
    e=TempoEnv(seeds,travel,config,stress=stress);rows=[];events=[]
    counts=dict(fresh_network_rows=0,network_vs_bt=0,changed_vs_bt=0,gate_errors=0,
                resume_exits=0,resume_selected=0,post_out_seen=0,post_out_selected=0)
    previous_exits=np.zeros(e.n,int);resume=np.zeros(e.n,bool);post=np.zeros(e.n,bool);seen=np.zeros(e.n,bool)
    for frame in range(210):
        obs=e.observe();teacher=e.teacher();old=e.target.copy();old_exits=e.supply_exits.copy()
        exits=e.supply_exits>previous_exits;previous_exits=e.supply_exits.copy();resume|=exits
        counts['resume_exits']+=int(exits.sum())
        just=(e.cached_out<=0)&~seen;seen|=just;post|=just
        counts['post_out_seen']+=int(just.sum())
        if isinstance(policy,str):
            task,spin=teacher if policy=='bt' else e.legacy_teacher()
            logp=np.zeros(e.n);value=np.zeros(e.n)
        else:
            task,spin,logp,value=choose(policy,obs,sample=sample)
            counts['fresh_network_rows']+=int(obs[0][:,2].sum())
            counts['network_vs_bt']+=int(((task!=teacher[0])&(obs[2].sum(1)>1)).sum())
        select=obs[0][:,2].astype(bool)&(task>0)&(task!=7)
        counts['resume_selected']+=int((resume&select).sum());resume&=~select
        selpost=select&~np.isin(task,[1,2,3])
        counts['post_out_selected']+=int((post&selpost).sum());post&=~selpost
        reward,newly=e.step(task,spin)
        counts['changed_vs_bt']+=int((e.last_changed&(task!=teacher[0])).sum())
        counts['gate_errors']+=int((e.last_changed&~obs[0][:,2].astype(bool)).sum())
        if collect:rows.append((*[x.copy() for x in obs],task,spin,logp,value,reward,newly,*teacher))
        if trace:
            for lane in np.flatnonzero(e.last_changed):
                events.append(dict(frame=frame,t_s=frame*2,scenario=int(lane),scenario_seed=int(seeds[lane]),
                    old_task=int(old[lane]),new_task=int(e.target[lane]),current_proposal=int(task[lane]),
                    executed_from_proposal_s=int(e.applied_issued[lane]),same_frame_bt=int(teacher[0][lane]),
                    forced_recovery=bool(e.latch[lane]),spin=int(spin[lane]),
                    remaining_s=float(e.remaining[lane]),state=obs[0][lane].tolist(),
                    mask=obs[2][lane].tolist(),candidates=obs[1][lane].tolist()))
    return e.results(),rows,counts,events


def selection_key(result):
    return (float(result['enemy_base_zero'].mean()),float(result['balanced_objective'].mean()),
            -float(result['restricted_end_s'].mean()))


def train(prepared,out,*,rounds=None,seeds_override=None):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((prepared/'config.json').read_text());settings=cfg['training']
    if rounds is not None:settings['ppo_rounds']=rounds
    with np.load(prepared/'seeds.npz') as raw:train=raw['train'];dev=raw['dev'][:256]
    travel=np.load(prepared/'travel.npy');seeds=seeds_override or settings['seeds']
    source=['rl_bt/uc_tempo_learning.py','rl_bt/uc_tempo_observation.py','rl_bt/uc_tempo_runtime.py',
            'rl_bt/uc_mission_learning.py','scripts/train_uc_mission.py','scripts/train_uc_tempo.py']
    write_json(out/'registration.json',dict(prepared=str(prepared),prepared_manifest_sha256=sha256(prepared/'manifest.json'),
        config=cfg,seeds=seeds,selection='dev termination, balanced normalized base/control, restricted ending time',
        sources_sha256={p:sha256(Path(p)) for p in source},previous_final_opened=False,new_final_opened=False,
        tdt_training_rows=0,teacher='new auditable Python mission BT; not Combat XML runtime'))
    for seed in seeds:
        start=time.monotonic();rng=np.random.default_rng(seed);torch.manual_seed(seed)
        model=TempoPolicy();opt=torch.optim.Adam(model.parameters(),lr=settings['lr'])
        used=rng.choice(train,512,replace=False);e=TempoEnv(used,travel,cfg)
        buffers=[[] for _ in range(5)]
        for _ in range(210):
            obs=e.observe();a,p=e.teacher()
            for buf,item in zip(buffers,(*obs,a,p)):buf.append(item.copy())
            random_a=np.array([rng.choice(np.flatnonzero(m)) for m in obs[2]])
            execute=np.where(rng.random(e.n)<.12,random_a,a)
            e.step(execute,np.where(rng.random(e.n)<.1,1-p,p))
        data=[torch.as_tensor(np.concatenate(b)) for b in buffers];del buffers,e
        for _ in range(settings['bc_batches']):
            ids=rng.integers(0,len(data[0]),settings['bc_batch_size'])
            state,c,mask,a,p=[x[ids] for x in data];al,pl,_=model(state,c,mask)
            loss=F.cross_entropy(al,a)+(F.cross_entropy(pl,p,reduction='none')*state[:,2]).mean()
            opt.zero_grad();loss.backward();opt.step()
        del data
        torch.save(model.state_dict(),out/f'{seed}_bc.pt')
        result,_,_,_=rollout(model,dev,travel,cfg);best=selection_key(result);best_round=0
        torch.save(model.state_dict(),out/f'{seed}_selected.pt')
        print(json.dumps(dict(seed=seed,stage='bc',key=best,elapsed_s=time.monotonic()-start)),flush=True)
        logs=[];batches=[]
        for iteration in range(settings['ppo_rounds']):
            batch=rng.choice(train,settings['lanes'],replace=False);batches.append(batch.copy())
            r,rows,counts,_=rollout(model,batch,travel,cfg,stress=iteration%4==3,sample=True,collect=True)
            # Scale the entire objective equally for critic conditioning only.
            scale=settings.get('ppo_reward_scale',1.)
            if scale<=0:raise ValueError('Positive PPO reward scale required')
            if scale!=1:
                rows=[(*row[:7],row[7]/scale,*row[8:]) for row in rows]
            losses=ppo_update(model,opt,rows,cfg,rng)
            item=dict(iteration=iteration+1,train_return=float(r['return_'].mean()),losses=losses,
                enemy_base_zero=float(r['enemy_base_zero'].mean()),base_difference=float(r['base_difference'].mean()),
                control_difference=float(r['control_difference'].mean()))
            if (iteration+1)%10==0 or iteration+1==settings['ppo_rounds']:
                result,_,_,_=rollout(model,dev,travel,cfg);key=selection_key(result);item['dev_key']=key
                if key>best:best=key;best_round=iteration+1;torch.save(model.state_dict(),out/f'{seed}_selected.pt')
                print(json.dumps(dict(seed=seed,**item,elapsed_s=time.monotonic()-start)),flush=True)
            logs.append(item)
            write_json(out/f'{seed}_training.json',dict(log=logs,best_round=best_round,best_dev_key=best,
                bc_generated_rows=107520,ppo_environment_steps=(iteration+1)*settings['lanes']*210))
        torch.save(model.state_dict(),out/f'{seed}_final.pt')
        np.savez_compressed(out/f'{seed}_training_scenarios.npz',bc=used,ppo=np.stack(batches))
    write_json(out/'complete.json',dict(weights={p.name:sha256(p) for p in out.glob('*.pt')},
        parameter_count=sum(p.numel() for p in TempoPolicy().parameters()),final_opened=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--rounds',type=int);p.add_argument('--seeds',type=int,nargs='+')
    a=p.parse_args();train(a.prepared,a.out,rounds=a.rounds,seeds_override=a.seeds)
