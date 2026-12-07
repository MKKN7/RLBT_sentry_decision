"""Predeclared non-contact task/source faults with frozen policies, no tuning."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_selector_benchmark import SelectorEnv
from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import Agent,build_agent,digest,load,paired


def register(root):
    if (root/'final').exists():raise ValueError('Fault scenarios must be registered before final access')
    p=root/'fault_registration.json'
    if p.exists():raise FileExistsError(p)
    write_json(p,dict(time=time.time(),source_sha256=digest(Path(__file__)),
        identities_sha256=digest(root/'identities.npz'),subset='first 128 registered fresh final identities',
        faults=dict(support_request_s=[60,80],block_base_perimeter_s=[90,112],
                    all_telemetry_blackout_s=[120,140],received_health_shock_s=200,shock_hp=100),
        admission_or_selection_uses_this=False,
        scope='synthetic non-contact task/source intervention; no attack, lock, real motion or hardware'))


def run(agent,ids,travel,course,settings,path):
    e=SelectorEnv(ids,travel,course,settings,stress=True)
    e.requests[30:40]=True;e.requests[40:46]=False
    e.blocked[45:56,:,8]=True
    e.missing[60:70]=True;e.missing[70]=False
    e.missing[[30,40,45,56]]=False
    last_fresh=np.ones(e.n,bool);last_target=e.target.copy();rows=[]
    faults=dict(request_active_at_revoke=0,request_cleared_next_tick=0,base_active_at_block=0,
        base_cleared_next_tick=0,stale_frames=0,stale_new_goals=0,restores=0,
        health_shock_exposed=0,recovery_selected_at_shock=0,recovery_exits=0,
        proposal_changes=0,masked_proposals=0)
    last_action=np.full(e.n,-1);request_affected=np.zeros(e.n,bool);base_affected=np.zeros(e.n,bool)
    previous_exit=np.zeros(e.n,int)
    for frame in range(210):
        if e.t==200:
            live=~e.done;e.hp[live]=100;e.cached_hp[live]=100;e.age[live]=0
            e.hp_drop[live]=20;e.public_last_hit[live]=200
            faults['health_shock_exposed']+=int(live.sum())
        obs=e.observe();bt,spin=e.teacher();action,_,_=agent.choose(obs,bt)
        s,c,mask=obs;live=~e.done;fresh=s[:,2].astype(bool)
        if e.t==80:
            request_affected=live&((e.target==5)|(e.pending==5))
            faults['request_active_at_revoke']+=int(request_affected.sum())
        if e.t==90:
            base_affected=live&((e.target==8)|(e.pending==8))
            faults['base_active_at_block']+=int(base_affected.sum())
        if e.t==200:faults['recovery_selected_at_shock']+=int((live&(action==7)).sum())
        faults['stale_frames']+=int((~fresh&live).sum())
        faults['restores']+=int((fresh&~last_fresh&live).sum())
        faults['proposal_changes']+=int(((action!=last_action)&live).sum())
        faults['masked_proposals']+=int((~mask[e.ids,action]).sum())
        restored=fresh&~last_fresh
        old_time=e.t;reward,_=e.step(action,spin);agent.reward(reward,settings['gamma'])
        faults['stale_new_goals']+=int((e.last_changed&~fresh).sum())
        if old_time==80:
            faults['request_cleared_next_tick']+=int((request_affected&(e.target!=5)&(e.pending!=5)).sum())
        if old_time==90:
            faults['base_cleared_next_tick']+=int((base_affected&(e.target!=8)&(e.pending!=8)).sum())
        faults['recovery_exits']+=int((e.supply_exits>previous_exit).sum());previous_exit=e.supply_exits.copy()
        keep=live&((action!=last_action)|e.last_changed|restored|(old_time in [80,90,120,140,200]))
        for lane in np.flatnonzero(keep):
            rows.append(dict(seed=int(ids[lane]),frame=frame,t_s=old_time,proposal=int(action[lane]),
                bt=int(bt[lane]),target=int(e.target[lane]),pending=int(e.pending[lane]),
                fresh=bool(fresh[lane]),mask=mask[lane].tolist(),new_goal=bool(e.last_changed[lane]),
                remaining_s=float(e.remaining[lane]),arrived=bool(e.remaining[lane]<=0),
                restored=bool(restored[lane]),recovery_latch=bool(s[lane,13]),hp_fraction=float(s[lane,1])))
        last_fresh=fresh;last_action=action.copy();last_target=e.target.copy()
    with gzip.open(str(path)+'.jsonl.gz','wt') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    result=e.results();np.savez_compressed(str(path)+'.npz',**result)
    return result,faults


def evaluate(root):
    registration=json.loads((root/'fault_registration.json').read_text())
    if digest(Path(__file__))!=registration['source_sha256']:raise ValueError('Fault source changed')
    if digest(root/'identities.npz')!=registration['identities_sha256']:raise ValueError('Fault identities changed')
    out=root/'faults';out.mkdir(exist_ok=False)
    settings,course,travel,seeds=load(root);ids=seeds['test'][:128];rng=np.random.default_rng(95437)
    reference,bt_audit=run(Agent('bt'),ids,travel,course,settings,out/'bt');report={}
    for kind in settings['algorithms']:
        for seed in settings['model_seeds']:
            result,audit=run(build_agent(root,kind,seed),ids,travel,course,settings,out/f'{kind}_{seed}')
            report[f'{kind}_{seed}']=dict(audit=audit,paired={k:paired(result[k],reference[k],rng)
                for k in ['balanced_objective','enemy_base_zero','restricted_end_s','switches','deadline_losses']})
            print(json.dumps(dict(stage='faults',kind=kind,seed=seed,audit=audit)),flush=True)
    write_json(out/'summary.json',dict(bt_audit=bt_audit,policies=report,selection_changed=False,
        identities=len(ids),interventions=registration['faults'],
        evidence='abstract executor and source faults only; cancellation/blocked metrics use exposed active/pending targets as denominator'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','evaluate'])
    p.add_argument('--trained',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    (register if a.stage=='register' else evaluate)(a.trained)
