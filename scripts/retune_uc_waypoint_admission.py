"""Reconsider admission after an explicit user preference change, dev data only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_waypoint_advantage import WaypointAdvantage
from scripts.evaluate_uc_waypoint_advantage import rollout,summary
from scripts.prepare_uc_mission_course import write_json


def retune(trained,admission_path,out):
    out.mkdir(parents=True,exist_ok=False)
    training=json.loads((trained/'registration.json').read_text())
    config=training['config']
    admission=json.loads(admission_path.read_text())
    config['objective_constraints']['time_tolerance']=admission['predicted_time_tolerance']
    prepared=Path(training['prepared'])
    with np.load(prepared/'seeds.npz') as raw:ids=raw['dev'][:config['development_scenarios']]
    travel=np.load(prepared/'travel.npy')
    models=[]
    for seed in config['model_seeds']:
        model=WaypointAdvantage(3)
        model.load_state_dict(torch.load(trained/f'{seed}.pt',map_location='cpu',weights_only=True))
        models.append(model.eval())
    write_json(out/'registration.json',dict(admission=admission,admission_sha256=sha256(admission_path),
        config=config,course=training['course'],prepared=str(prepared),trained=str(trained),
        weights={p.name:sha256(p) for p in trained.glob('*.pt')},
        sources_sha256={p:sha256(Path(p)) for p in ['rl_bt/uc_waypoint_advantage.py',
            'scripts/evaluate_uc_waypoint_advantage.py','scripts/retune_uc_waypoint_admission.py']},
        previous_final_outcomes_opened=False,new_training_rows=0,
        note='terminal tiers are development alternatives; no user choice inferred from elapsed time'))
    baseline={c:rollout(None,ids,travel,training['course'],config,stress=c=='stress')[0]
              for c in ['normal','stress']}
    choices=[]
    for margin in config['development_margin_grid']+[1e6]:
        for disagreement in (config['development_disagreement_grid'] if margin<1e6 else [0]):
            results={c:rollout(models,ids,travel,training['course'],config,stress=c=='stress',
                              margin=margin,disagreement=disagreement)[0] for c in baseline}
            item=dict(margin=margin,disagreement=disagreement,
                      results={c:summary(r) for c,r in results.items()})
            item['key']=[float(np.mean([r['balanced_objective'].mean() for r in results.values()])),
                         float(np.mean([r['enemy_base_zero'].mean() for r in results.values()])),
                         -float(np.mean([r['restricted_end_s'].mean() for r in results.values()]))]
            choices.append(item)
            print(json.dumps(dict(margin=margin,disagreement=disagreement,key=item['key'])),flush=True)
    selections={}
    for drop in admission['terminal_drop_diagnostic_tiers']:
        eligible=[x for x in choices if all(
            r['enemy_base_zero']>=float(baseline[c]['enemy_base_zero'].mean())-drop-1e-12
            and r['restricted_end_s']<=float(baseline[c]['restricted_end_s'].mean())
                                         +admission['allowed_extra_restricted_end_seconds']
            for c,r in x['results'].items())]
        selections[str(drop)]=max(eligible,key=lambda x:x['key'])
    write_json(out/'development_selection.json',dict(baseline={c:summary(r) for c,r in baseline.items()},
        candidates=choices,selections=selections,new_training_rows=0,final_outcomes_opened=False,
        terminal_tolerance_choice_pending=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trained',type=Path,required=True)
    p.add_argument('--admission',type=Path,default=Path('configs/uc_waypoint_admission_v1.json'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1);retune(a.trained,a.admission,a.out)
