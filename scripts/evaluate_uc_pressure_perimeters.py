"""Preregistered all-perimeter vs fixed/sticky-perimeter task ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_pressure_learning import PressureEnv
from rl_bt.uc_pressure_observation import encode_pressure
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_pressure_styles import load,make_agent
from scripts.uc_selector_experiment import digest,paired


class PerimeterEnv(PressureEnv):
    def __init__(self,*args,mode='all',**kwargs):
        super().__init__(*args,**kwargs);self.mode=mode;self.front_lock=np.zeros(self.n,int)

    def observe(self):
        s,c,m=super().observe();m=m.copy()
        if self.mode.startswith('only_'):
            allowed=int(self.mode[-1]);m[:,[i for i in [1,2,3] if i!=allowed]]=False
        elif self.mode=='sticky':
            invalid=(self.front_lock>0)&~m[self.ids,self.front_lock]
            self.front_lock[invalid]=0
            newly=(self.front_lock==0)&np.isin(self.target,[1,2,3])&m[self.ids,self.target]
            self.front_lock[newly]=self.target[newly]
            lock=self.front_lock>0
            for i in [1,2,3]:m[lock&(self.front_lock!=i),i]=False
        m[~m.any(1),0]=True
        self.raw_observation['mask']=m
        self.last_observation=encode_pressure(self.raw_observation,self.geometry,ttl_s=self.config['sample_ttl_s']).tensors()
        return self.last_observation


def register(root):
    if (root/'final').exists():raise ValueError('Register perimeter ablation before final evaluation')
    path=root/'perimeter_ablation_registration.json'
    if path.exists():raise FileExistsError(path)
    write_json(path,dict(time=time.time(),code_sha256=digest(Path(__file__)),identities_sha256=digest(root/'identities.npz'),
        subset='first 128 new final identities',conditions=['mixed','stress'],modes=['all','only_1','only_2','only_3','sticky'],
        all_modes_keep_bt_source_and_recovery_gates=True,used_for_selection=False,
        endpoints=['balanced_objective','enemy_base_zero','restricted_end_s','forward_fraction','front_arrival_s',
                   'sentry_outpost_progress','pressure_replans','switches','bad_heal','gate_errors']))


def evaluate(root):
    reg=json.loads((root/'perimeter_ablation_registration.json').read_text())
    if digest(Path(__file__))!=reg['code_sha256'] or digest(root/'identities.npz')!=reg['identities_sha256']:
        raise ValueError('Perimeter ablation inputs changed')
    frozen=json.loads((root/'frozen_selection.json').read_text())
    for p,h in frozen['sources'].items():
        if digest(p)!=h:raise ValueError('Frozen learning source changed')
    out=root/'perimeter_ablation';out.mkdir(exist_ok=False)
    settings,course,travel,identities=load(root);ids=identities['test'][:128]
    rng=np.random.default_rng(96329);report={}
    for condition in reg['conditions']:
        report[condition]={}
        for seed in settings['model_seeds']:
            modes={}
            for mode in reg['modes']:
                e=PerimeterEnv(ids,travel,course,settings,condition=condition,mode=mode)
                agent=make_agent(root,'new',seed);masked=stale=0
                for _ in range(210):
                    obs=e.observe();bt,spin=e.teacher();a,_,_=agent.choose(obs,bt)
                    masked+=int((~obs[2][e.ids,a]).sum())
                    fresh=obs[0][:,2].astype(bool);e.step(a,spin);stale+=int((e.last_changed&~fresh).sum())
                value=e.results();np.savez_compressed(out/f'{condition}_{seed}_{mode}.npz',**value)
                modes[mode]=value
                if masked or stale:raise ValueError('Perimeter ablation bypassed BT gate')
            report[condition][str(seed)]={mode:{k:paired(modes['all'][k],value[k],rng) for k in reg['endpoints']}
                for mode,value in modes.items() if mode!='all'}
            print(json.dumps(dict(stage='perimeter_ablation',condition=condition,seed=seed,
                all_minus_fixed={k:v['balanced_objective'] for k,v in report[condition][str(seed)].items()})),flush=True)
    write_json(out/'summary.json',dict(conditions=report,identities=len(ids),selection_changed=False,
        interpretation='all minus restricted perimeter; full trajectories rerun, no counterfactual action labels; failure of a fixed point under closure remains part of its result'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','evaluate'])
    p.add_argument('--trained',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    (register if a.stage=='register' else evaluate)(a.trained)
