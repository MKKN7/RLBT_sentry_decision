"""Reproduce selected frozen results and audit changed-task outcomes.

Not independent test evidence: same frozen final scenarios, no fitting.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_tempo_learning import TempoEnv,TempoPolicy
from scripts.train_uc_mission import choose
from scripts.prepare_uc_mission_course import write_json


def audit(prepared,trained,evaluated,out):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);out.mkdir(parents=True,exist_ok=False)
    registration=json.loads((trained/'registration.json').read_text());cfg=registration['config']
    frozen=json.loads((evaluated/'summary.json').read_text())
    travel=np.load(prepared/'travel.npy')
    with np.load(prepared/'seeds.npz') as raw:seeds=raw['test']
    entries={}
    for condition in ['normal','stress']:
        for model_seed in registration['seeds']:
            key=f'{condition}_{model_seed}_selected'
            assert sha256(trained/f'{model_seed}_selected.pt')==frozen['weights'][f'{model_seed}_selected.pt']
            model=TempoPolicy();model.load_state_dict(torch.load(trained/f'{model_seed}_selected.pt',weights_only=True,map_location='cpu'));model.eval()
            env=TempoEnv(seeds,travel,cfg,stress=condition=='stress');events=[];active=np.full(len(seeds),-1)
            arrived=np.zeros(len(seeds),bool)
            for frame in range(210):
                obs=env.observe();env.teacher() # same idempotent observation call sequence as evaluation
                task,spin,_,_=choose(model,obs);old=env.target.copy()
                _,newly=env.step(task,spin)
                invalid=env.last_invalid|env.last_changed
                for lane in np.flatnonzero(invalid&(active>=0)):
                    event=events[active[lane]];event['end_s']=(frame+1)*2
                    event['end_reason']='BT_invalidated' if env.last_invalid[lane] else 'reselected'
                    active[lane]=-1
                for lane in np.flatnonzero(env.last_changed):
                    active[lane]=len(events);arrived[lane]=False
                    events.append(dict(scenario=int(lane),frame=frame,t_s=frame*2,
                        old_task=int(old[lane]),new_task=int(env.target[lane]),
                        actual_proposal_s=int(env.applied_issued[lane]),forced_recovery=bool(env.latch[lane]),
                        arrival_s=None,structure_zero=False,request_completed=False,
                        supports_at_start=int(env.supports[lane]),end_s=None,end_reason=None))
                for lane in np.flatnonzero((active>=0)&~arrived&(env.remaining<=0)):
                    events[active[lane]]['arrival_s']=(frame+1)*2;arrived[lane]=True
                for lane in np.flatnonzero((active>=0)&(env.outpost<=0)&np.isin(env.target,[1,2,3])):
                    events[active[lane]]['structure_zero']=True
                for lane in np.flatnonzero((active>=0)&(env.base<=0)&(env.target==8)):
                    events[active[lane]]['structure_zero']=True
                for lane in np.flatnonzero((active>=0)&(env.target==5)):
                    event=events[active[lane]]
                    event['request_completed']|=bool(env.supports[lane]>event['supports_at_start'])
                for lane in np.flatnonzero(newly&(active>=0)):
                    event=events[active[lane]];event['end_s']=(frame+1)*2;event['end_reason']='session_ended'
                    active[lane]=-1
            expected=env.results()
            with np.load(evaluated/f'{key}_results.npz') as raw:
                for field in expected:np.testing.assert_array_equal(raw[field],expected[field],err_msg=f'{key}/{field}')
            with gzip.open(out/f'{key}_outcomes.jsonl.gz','xt',compresslevel=3) as f:
                for e in events:f.write(json.dumps(e)+'\n')
            nonforced=[e for e in events if not e['forced_recovery']]
            entries[key]=dict(changes=len(events),nonforced_changes=len(nonforced),
                nonforced_arrived=sum(e['arrival_s'] is not None for e in nonforced),
                structure_task_completed=sum(e['structure_zero'] for e in nonforced),
                support_request_completed=sum(e['request_completed'] for e in nonforced),
                all_raw_results_identical=True,sha256=sha256(out/f'{key}_outcomes.jsonl.gz'))
            print(json.dumps(dict(key=key,**entries[key])),flush=True)
    write_json(out/'summary.json',dict(entries=entries,scope='deterministic audit of same frozen final data, not new independent evaluation'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','evaluated','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();audit(a.prepared,a.trained,a.evaluated,a.out)
