"""Frozen paired final evaluation: new UC RNG scenarios and same observations."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_tempo_learning import TempoPolicy
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_tempo import rollout
from scripts.evaluate_uc_mission import paired


def summary(result):return {k:float(v.mean()) for k,v in result.items()}


def evaluate(prepared,trained,out,*,fold='test',limit=None):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);out.mkdir(parents=True,exist_ok=False)
    registration=json.loads((trained/'registration.json').read_text())
    for name,digest in registration['sources_sha256'].items():
        if sha256(Path(name))!=digest:raise ValueError(f'Training source changed {name}')
    prep=json.loads((prepared/'manifest.json').read_text())
    for name,digest in prep['outputs_sha256'].items():
        if sha256(prepared/name)!=digest:raise ValueError(f'Prepared input changed {name}')
    weights={p.name:sha256(p) for p in trained.glob('*.pt')}
    acceptance_path=Path('configs/uc_tempo_acceptance_v1.json')
    write_json(out/'registration.json',dict(fold=fold,limit=limit,weights=weights,
        prior_final_scenarios_reused=False,source_sha256=sha256(Path(__file__)),
        acceptance=json.loads(acceptance_path.read_text()),acceptance_sha256=sha256(acceptance_path),
        primary_metrics=['normalized base/control balanced objective','enemy-base termination fraction',
                         'base HP difference','control difference','restricted ending time'],
        acceptance_description='positive balanced and termination paired CI; no per-seed balanced regression; zero gate errors',
        independent_metric_tradeoffs_reported=True,
        selected_rounds={str(seed):json.loads((trained/f'{seed}_training.json').read_text())['best_round']
                         for seed in registration['seeds']}))
    cfg=registration['config'];travel=np.load(prepared/'travel.npy')
    with np.load(prepared/'seeds.npz') as raw:seeds=raw[fold]
    if limit is not None:seeds=seeds[:limit]
    report={};gates={}
    for condition in ['normal','stress']:
        stress=condition=='stress';bases={};report[condition]={}
        for baseline in ['bt','legacy_bt']:
            result,_,counts,events=rollout(baseline,seeds,travel,cfg,stress=stress,trace=baseline=='bt')
            bases[baseline]=result;report[condition][baseline]=dict(summary=summary(result),counts=counts)
            np.savez_compressed(out/f'{condition}_{baseline}_results.npz',**result)
            if events:
                with gzip.open(out/f'{condition}_{baseline}_changes.jsonl.gz','xt',compresslevel=3) as f:
                    for e in events:f.write(json.dumps(e)+'\n')
        final=[]
        for stage in ['bc','final','selected']:
            values=[];details={};all_counts={}
            for seed in registration['seeds']:
                model=TempoPolicy();model.load_state_dict(torch.load(trained/f'{seed}_{stage}.pt',map_location='cpu',weights_only=True));model.eval()
                result,_,counts,events=rollout(model,seeds,travel,cfg,stress=stress,trace=stage=='selected')
                values.append(result);details[str(seed)]=dict(summary=summary(result),paired_balanced=
                    paired(result['balanced_objective']-bases['bt']['balanced_objective']))
                all_counts[str(seed)]=counts
                np.savez_compressed(out/f'{condition}_{seed}_{stage}_results.npz',**result)
                if events:
                    # Include network logits on actual decision-frame observations.
                    with gzip.open(out/f'{condition}_{seed}_{stage}_changes.jsonl.gz','xt',compresslevel=3) as f:
                        for start in range(0,len(events),2048):
                            batch=events[start:start+2048]
                            with torch.no_grad():
                                logits,spin,_=model(torch.tensor([e['state'] for e in batch]),
                                    torch.tensor([e['candidates'] for e in batch]),torch.tensor([e['mask'] for e in batch]))
                            for i,e in enumerate(batch):
                                e.update(logits=logits[i].tolist(),posture_logits=spin[i].tolist())
                                assert int(logits[i].argmax())==e['current_proposal']
                                f.write(json.dumps(e)+'\n')
                print(json.dumps(dict(condition=condition,seed=seed,stage=stage,
                    termination=float(result['enemy_base_zero'].mean()),balanced=float(result['balanced_objective'].mean()))),flush=True)
            mean={k:np.mean([r[k] for r in values],axis=0) for k in values[0]}
            metrics={key:paired(mean[key]-bases['bt'][key]) for key in
                ['balanced_objective','base_difference','control_difference','enemy_base_zero','own_base_zero','restricted_end_s']}
            report[condition][stage]=dict(summary=summary(mean),paired_vs_bt=metrics,seeds=details,counts=all_counts)
            if stage=='selected':
                gates[condition]=dict(balanced_ci=metrics['balanced_objective']['ci95'][0]>0,
                    termination_ci=metrics['enemy_base_zero']['ci95'][0]>0,
                    each_seed_nonnegative=all(d['paired_balanced']['mean']>=0 for d in details.values()),
                    zero_gate_errors=bool(all(c['gate_errors']==0 for c in all_counts.values()) and mean['bad_heal'].sum()==0))
    assert weights=={p.name:sha256(p) for p in trained.glob('*.pt')}
    write_json(out/'summary.json',dict(schema='uc_tempo_frozen_v1',fold=fold,scenarios=len(seeds),
        report=report,acceptance=gates,proxy_gate_passed=all(all(g.values()) for g in gates.values()),
        weights_unchanged=True,weights=weights,retain_BT=True,
        evidence='abstract site effects, static UC graph; no ROS/Nav2 or real combat',
        uncertainty='paired bootstrap over fresh scenario RNG IDs, three model seeds averaged; same map and proxy; not independent map or real games',
        event_logs_sha256={p.name:sha256(p) for p in out.glob('*.jsonl.gz')}))


def finalize_saved(prepared,trained,out):
    """Recover reporting after all frozen rollouts were saved; never rerun or fit."""
    if (out/'summary.json').exists():raise ValueError('Frozen summary already exists')
    registration=json.loads((trained/'registration.json').read_text())
    original=json.loads((out/'registration.json').read_text());weights=original['weights']
    assert weights=={p.name:sha256(p) for p in trained.glob('*.pt')}
    def load(name):
        with np.load(out/f'{name}_results.npz') as raw:return {k:raw[k] for k in raw}
    report={};gates={}
    for condition in ['normal','stress']:
        bases={name:load(f'{condition}_{name}') for name in ['bt','legacy_bt']}
        report[condition]={name:dict(summary=summary(r),counts=dict(not_retained_after_finalization_error=True))
                           for name,r in bases.items()}
        for stage in ['bc','final','selected']:
            values=[];details={}
            for seed in registration['seeds']:
                value=load(f'{condition}_{seed}_{stage}');values.append(value)
                details[str(seed)]=dict(summary=summary(value),paired_balanced=
                    paired(value['balanced_objective']-bases['bt']['balanced_objective']))
            mean={k:np.mean([r[k] for r in values],axis=0) for k in values[0]}
            metrics={key:paired(mean[key]-bases['bt'][key]) for key in
                ['balanced_objective','base_difference','control_difference','enemy_base_zero','own_base_zero','restricted_end_s']}
            legacy={key:paired(mean[key]-bases['legacy_bt'][key]) for key in metrics}
            report[condition][stage]=dict(summary=summary(mean),paired_vs_bt=metrics,paired_vs_legacy_bt=legacy,
                seeds=details,counts=dict(not_retained_after_finalization_error=True))
            if stage=='selected':
                gates[condition]=dict(balanced_ci=metrics['balanced_objective']['ci95'][0]>0,
                    termination_ci=metrics['enemy_base_zero']['ci95'][0]>0,
                    each_seed_nonnegative=all(d['paired_balanced']['mean']>=0 for d in details.values()),
                    zero_gate_errors=all(not r['gate_errors'].any() and not r['bad_heal'].any() for r in values))
    write_json(out/'summary.json',dict(schema='uc_tempo_frozen_v1',fold=original['fold'],
        scenarios=len(next(iter(bases.values()))['return_']),report=report,acceptance=gates,
        proxy_gate_passed=all(all(g.values()) for g in gates.values()),weights=weights,weights_unchanged=True,retain_BT=True,
        evidence='abstract site effects, static UC graph; no ROS/Nav2 or real combat',
        uncertainty='paired bootstrap over fresh scenario RNG IDs, three model seeds averaged; same map and proxy',
        finalization_recovered_from_saved_results=True,
        counts_not_saved_before_error='per-frame counters unavailable here; changed events and result metrics retained; audited separately',
        raw_results_sha256={p.name:sha256(p) for p in out.glob('*_results.npz')},
        event_logs_sha256={p.name:sha256(p) for p in out.glob('*.jsonl.gz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--fold',choices=['dev','test'],default='test');p.add_argument('--limit',type=int)
    p.add_argument('--finalize-saved',action='store_true')
    a=p.parse_args()
    if a.finalize_saved:finalize_saved(a.prepared,a.trained,a.out)
    else:evaluate(a.prepared,a.trained,a.out,fold=a.fold,limit=a.limit)
