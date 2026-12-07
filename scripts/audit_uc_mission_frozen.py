"""Deterministically reproduce frozen results and save every selected-network change.

Additional replay is an audit of the same final evaluation, not a new test or
independent replication. No training, model selection, or parameter changes.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_mission_learning import MissionPolicy
from scripts.train_uc_mission import rollout,tensors
from scripts.prepare_uc_mission_course import write_json


def audit(prepared,trained,run,out):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    registered=json.loads((run/'summary.json').read_text())
    for name,digest in registered['weights'].items():
        assert sha256(trained/name)==digest
    config=json.loads((prepared/'config.json').read_text());travel=np.load(prepared/'travel.npy')
    with np.load(prepared/'seeds.npz') as raw:seeds=raw['test']
    entries={}
    for condition in ['normal','stress']:
        for seed in json.loads((trained/'registration.json').read_text())['seeds']:
            key=f'{condition}_{seed}_dev_selected'
            model=MissionPolicy();model.load_state_dict(torch.load(trained/f'{seed}_dev_selected.pt',weights_only=True,map_location='cpu'))
            model.eval()
            result,_,info,trace=rollout(model,seeds,travel,config,stress=condition=='stress',trace=len(seeds))
            with np.load(run/f'{key}_results.npz') as raw:
                assert set(raw.files)==set(result)
                for name in result:np.testing.assert_array_equal(raw[name],result[name],err_msg=f'{key}/{name}')
            frame,lane=np.nonzero(trace['changed']);reached=np.full(len(frame),-1);hold_end=np.zeros(len(frame),int)
            objective=np.zeros(len(frame),bool)
            for i,(f,l) in enumerate(zip(frame,lane)):
                task=trace['target'][f,l];later=np.flatnonzero(trace['target'][f:,l]!=task)
                end=f+later[0] if len(later) else 210;hold_end[i]=end*2
                arrivals=np.flatnonzero(trace['remaining_after'][f:end,l]<=0)
                if len(arrivals):reached[i]=(f+arrivals[0]+1)*2
                if task in [1,2,3]:objective[i]=(trace['outpost'][f:end,l]<=0).any()
                if task==8:objective[i]=(trace['base'][f:end,l]<=0).any()
            sparse={name:value[frame,lane] for name,value in trace.items()}
            with torch.no_grad():
                logits,posture,_=model(*tensors((sparse['state'],sparse['candidates'],sparse['mask'])))
            sparse.update(frame=frame,scenario_index=lane,scenario_seed=seeds[lane],t_s=frame*2,
                arrived_at_s=reached,hold_end_s=hold_end,structure_zero_while_holding=objective,
                logits=logits.numpy(),posture_logits=posture.numpy())
            assert np.array_equal(sparse['task'],sparse['logits'].argmax(-1))
            np.savez_compressed(out/f'{key}_changes.npz',**sparse)
            ef,el=np.nonzero(trace['exited']);next_frame=np.full(len(ef),-1);next_task=np.full(len(ef),-1)
            for i,(f,l) in enumerate(zip(ef,el)):
                valid=(trace['task'][f:,l]>0)&(trace['task'][f:,l]!=7)&trace['state'][f:,l,2].astype(bool)
                found=np.flatnonzero(valid)
                if len(found):
                    at=f+found[0];next_frame[i]=at;next_task[i]=trace['task'][at,l]
            obsolete=(next_frame>=0)&np.isin(next_task,[1,2,3])
            valid=np.flatnonzero(obsolete)
            obsolete[valid]&=trace['state'][next_frame[valid],el[valid],4]<=0
            np.savez_compressed(out/f'{key}_recovery.npz',frame=ef,t_s=ef*2,scenario_index=el,scenario_seed=seeds[el],
                observed_hp=trace['state'][ef,el,1]*400,next_frame=next_frame,next_task=next_task,
                obsolete_front_after_zero=obsolete)
            nonforced=~sparse['state'][:,13].astype(bool)
            entries[key]=dict(all_result_arrays_identical=True,changes=len(frame),
                nonforced_changes=int(nonforced.sum()),
                nonforced_different_bt=int((nonforced&(sparse['task']!=sparse['shadow_bt'])).sum()),
                nonforced_arrived=int((nonforced&(reached>=0)).sum()),
                recovery_exits=len(ef),reselected=int((next_frame>=0).sum()),
                obsolete_front_after_zero=int(obsolete.sum()),
                change_file_sha256=sha256(out/f'{key}_changes.npz'),
                recovery_file_sha256=sha256(out/f'{key}_recovery.npz'))
            print(json.dumps(dict(key=key,**entries[key])),flush=True)
            del trace,sparse
    write_json(out/'summary.json',dict(entries=entries,all_results_identical=True,
        evaluation_summary_sha256=sha256(run/'summary.json'),weights=registered['weights'],
        source_sha256=sha256(Path(__file__)),scope='all changed frames and recovery exits for the same frozen final test; not independent replication'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','run','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();audit(a.prepared,a.trained,a.run,a.out)
