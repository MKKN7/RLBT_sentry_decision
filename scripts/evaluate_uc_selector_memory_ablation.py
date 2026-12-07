"""Frozen history ablation; never changes checkpoint or deployment selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import Agent,build_agent,digest,load,paired,rollout


class WithoutHistory(Agent):
    def choose(self,obs,bt,*,sample=False):
        if self.kind=='dt':self.history=[]
        else:self.hidden=None
        return super().choose(obs,bt,sample=sample)


def register(root):
    if (root/'final').exists():raise ValueError('History ablation must be registered before final access')
    path=root/'history_ablation_registration.json'
    if path.exists():raise FileExistsError(path)
    write_json(path,dict(registered_at=time.time(),identity_sha256=digest(root/'identities.npz'),
        algorithms=['dt','ppo_gru'],perturbation='reset hidden/history before each decision; keep DT causal return budget and absolute time',
        selection_uses_ablation=False,model_source='development-selected weights of every training seed',
        code_sha256=digest(Path(__file__)),inference_mode='greedy, shared BT posture, masks and execution',
        endpoints=['balanced_objective','enemy_base_zero','restricted_end_s','switches','deadline_losses']))


def evaluate(root):
    out=root/'history_ablation';out.mkdir(exist_ok=False)
    registration=json.loads((root/'history_ablation_registration.json').read_text())
    if digest(Path(__file__))!=registration['code_sha256']:raise ValueError('Ablation code changed')
    if digest(root/'identities.npz')!=registration['identity_sha256']:raise ValueError('Ablation identities changed')
    settings,course,travel,seeds=load(root);rng=np.random.default_rng(95431);report={}
    for condition,stress in [('normal',False),('stress',True)]:
        report[condition]={}
        for kind in registration['algorithms']:
            for seed in settings['model_seeds']:
                agent=build_agent(root,kind,seed)
                ablated=WithoutHistory(kind,agent.model,rtg=agent.initial_rtg,context=agent.context)
                value,_,counts=rollout(ablated,seeds['test'],travel,course,settings,stress=stress)
                np.savez_compressed(out/f'{condition}_{kind}_{seed}.npz',**value)
                with np.load(root/'final'/f'{condition}_{kind}_{seed}.npz') as f:normal={k:f[k] for k in f.files}
                report[condition][f'{kind}_{seed}']=dict(history_on_minus_reset={k:paired(normal[k],value[k],rng)
                    for k in registration['endpoints']},ablated_audit=counts)
                print(json.dumps(dict(condition=condition,kind=kind,seed=seed,
                    history_gain=report[condition][f'{kind}_{seed}']['history_on_minus_reset']['balanced_objective'])),flush=True)
    write_json(out/'summary.json',dict(conditions=report,selection_changed=False,
        interpretation='History removal changes the input distribution. A benefit shows use of memory in this proxy, not causal superiority to all BTs.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','evaluate'])
    p.add_argument('--trained',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    (register if a.stage=='register' else evaluate)(a.trained)
