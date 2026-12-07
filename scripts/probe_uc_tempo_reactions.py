"""Fixed synthetic observation-pair probes, separate from full-round benefit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rl_bt.uc_tempo_learning import TempoEnv,TempoPolicy
from rl_bt.inspection_grouped_dataset import sha256
from scripts.train_uc_mission import choose
from scripts.prepare_uc_mission_course import write_json


def probe(prepared,trained,out):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((prepared/'config.json').read_text());travel=np.load(prepared/'travel.npy')
    reg=json.loads((trained/'registration.json').read_text())
    with np.load(prepared/'seeds.npz') as raw:seeds=raw['dev'][:64]
    report={}
    for model_seed in reg['seeds']:
        model=TempoPolicy();model.load_state_dict(torch.load(trained/f'{model_seed}_selected.pt',weights_only=True,map_location='cpu'));model.eval()
        variants={}
        for name in ['opening_north_safe','opening_south_safe','base_push','urgent_support','hit','quiet','missing','recovered']:
            env=TempoEnv(seeds,travel,cfg);env.t=60;env.age[:]=0;env.cached_risk[:]=.2;env.risk[:]=.2
            env.cached_block[:]=False;env.eta_jitter[:]=0;env.cue_valid[:]=True
            env.target[:]=8;env.root[:]=travel[8];env.cached_out[:]=0;env.cached_open[:]=True
            env.cached_req[:]=False;env.requests[:]=False
            env.public_home_rate[:]=0;env.cached_hp[:]=400;env.cached_home[:]=9000
            env.hp_drop[:]=0;env.public_last_hit[:]=-100;env.spin[:]=False
            if name.startswith('opening'):
                env.t=0;env.target[:]=0;env.root[:]=travel[0];env.cached_out[:]=1000
                env.cached_risk[:,1:4]=.9;env.cached_risk[:,1 if name=='opening_north_safe' else 3]=.1
            if name=='urgent_support':
                env.cached_req[:]=True;env.cached_home[:]=1200;env.public_home_rate[:]=100
                env.received_home_loss[:]=200
            if name=='hit':env.hp_drop[:]=20;env.public_last_hit[:]=60
            if name=='quiet':env.spin[:]=True
            if name=='missing':env.age[:]=6
            if name=='recovered':
                env.target[:]=7;env.root[:]=travel[7];env.latch[:]=True;env.dock[:]=8;env.cached_hp[:]=300
            obs=env.observe();task,spin,_,_=choose(model,obs);bt=env.teacher()
            variants[name]=dict(task=task.tolist(),spin=spin.tolist(),bt=bt[0].tolist(),
                legal_choices=obs[2].sum(1).tolist(),
                note='mask-forced' if name in ['missing','recovered'] else 'discretionary public-state probe')
        comparisons=dict(
            opening_changed=int((np.array(variants['opening_north_safe']['task'])!=variants['opening_south_safe']['task']).sum()),
            urgent_support_changed=int((np.array(variants['base_push']['task'])!=variants['urgent_support']['task']).sum()),
            hit_spin_on=sum(variants['hit']['spin']),quiet_spin_off=64-sum(variants['quiet']['spin']),
            missing_hold=sum(a==0 for a in variants['missing']['task']),
            recovered_left_supply=sum(a not in [0,7,1,2,3] for a in variants['recovered']['task']))
        report[str(model_seed)]=dict(variants=variants,comparisons=comparisons,
            weight_sha256=sha256(trained/f'{model_seed}_selected.pt'))
    write_json(out/'summary.json',dict(per_probe=64,models=report,
        scope='fixed synthetic public-state pairs; not actual opponent game, not reward or independent deployment evidence'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();probe(a.prepared,a.trained,a.out)
