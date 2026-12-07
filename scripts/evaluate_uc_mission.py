"""Once-only frozen paired evaluation for the UC synthetic mission course."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_mission_learning import MissionPolicy
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_mission import rollout, tensors


def paired(delta):
    delta=np.asarray(delta,float);rng=np.random.default_rng(190501)
    means=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(2000)])
    return dict(mean=float(delta.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),n=len(delta))


def mean_summary(result):
    out={k:float(v.mean()) for k,v in result.items()}
    for name,good,all_ in [('hit_spin','spin_hit_correct','spin_hit_opportunities'),
                           ('quiet_off','spin_quiet_correct','spin_quiet_opportunities'),
                           ('recovery_reselect','resume_reselections','supply_exits'),
                           ('post_out_reselect','post_out_reselections','post_out_seen')]:
        out[name]=float(result[good].sum()/max(1,result[all_].sum()))
        out[name+'_denominator']=int(result[all_].sum())
    out['opening_front_fraction']=float(((result['opening_front_s']>=0)&(result['opening_front_s']<=2)).mean())
    return out


def evaluate(prepared,trained,out,*,fold='test',limit=None):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads((prepared/'config.json').read_text());registration=json.loads((trained/'registration.json').read_text())
    for file,digest in registration['source_sha256'].items():
        if sha256(Path(file))!=digest:raise ValueError(f'Training source changed: {file}')
    for name,digest in json.loads((prepared/'manifest.json').read_text())['output_sha256'].items():
        if sha256(prepared/name)!=digest:raise ValueError(f'Prepared input changed: {name}')
    weight_hashes={p.name:sha256(p) for p in trained.glob('*.pt')}
    write_json(out/'registration.json',dict(fold=fold,limit=limit,config=config,training_registration_sha256=sha256(trained/'registration.json'),
        evaluator_source_sha256=sha256(Path(__file__)),
        additional_primary_gates=['enemy-base terminal paired CI lower > 0',
            'enemy-base remaining HP paired CI upper < 0','own-base remaining HP mean must not decrease'],
        weights=weight_hashes,selection='all three fixed seeds; BC, final PPO and independently dev-selected checkpoints; no final-test choice'))
    with np.load(prepared/'seeds.npz') as raw:seeds=raw[fold]
    if limit is not None:seeds=seeds[:limit]
    travel=np.load(prepared/'travel.npy');results={};report={};counts={}
    for condition in ['normal','stress']:
        stress=condition=='stress'
        baseline,_,info,trace=rollout(None,seeds,travel,config,stress=stress,trace=32)
        np.savez_compressed(out/f'{condition}_bt_results.npz',**baseline)
        np.savez_compressed(out/f'{condition}_bt_trace.npz',seeds=seeds[:32],**trace)
        results[condition]={};report[condition]={'bt':mean_summary(baseline)};counts[condition]={}
        for stage in ['bc','ppo_final','dev_selected']:
            values=[];details={};total_counts={};stage_results=[]
            for seed in registration['seeds']:
                model=MissionPolicy();model.load_state_dict(torch.load(trained/f'{seed}_{stage}.pt',map_location='cpu',weights_only=True));model.eval()
                result,_,info,trace=rollout(model,seeds,travel,config,stress=stress,trace=32)
                info['fresh_network_rows']=info.pop('network_forward_rows')
                info['network_forward_rows']=len(seeds)*210
                info['network_forward_calls']=210
                info['extra_trace_export_forward_rows']=len(trace['task'])*trace['task'].shape[1]
                # Export actual logits for replay; this is additional audited forward inference.
                shape=trace['state'].shape
                with torch.no_grad():
                    logits,posture_logits,_=model(*tensors((trace['state'].reshape(-1,shape[-1]),
                        trace['candidates'].reshape(-1,9,trace['candidates'].shape[-1]),trace['mask'].reshape(-1,9))))
                trace['logits']=logits.numpy().reshape(*shape[:2],9)
                trace['posture_logits']=posture_logits.numpy().reshape(*shape[:2],2)
                assert np.array_equal(trace['task'],trace['logits'].argmax(-1))
                np.savez_compressed(out/f'{condition}_{seed}_{stage}_trace.npz',seeds=seeds[:32],**trace)
                np.savez_compressed(out/f'{condition}_{seed}_{stage}_results.npz',**result)
                details[str(seed)]=dict(summary=mean_summary(result),paired_return=paired(result['return_']-baseline['return_']))
                total_counts[str(seed)]=info;values.append(result['return_']-baseline['return_']);stage_results.append(result)
                print(json.dumps(dict(condition=condition,stage=stage,seed=seed,delta=float(values[-1].mean()))),flush=True)
            mean_result={k:np.mean([r[k] for r in stage_results],axis=0) for k in baseline}
            report[condition][stage]=dict(paired_return=paired(np.mean(values,axis=0)),seeds=details,
                summary=mean_summary(mean_result),
                paired_base_hp_loss=paired(mean_result['own_base_hp']-baseline['own_base_hp']),
                paired_enemy_base_hp=paired(mean_result['enemy_base_hp']-baseline['enemy_base_hp']),
                paired_terminal_fraction=paired(mean_result['enemy_base_zero']-baseline['enemy_base_zero']))
            counts[condition][stage]=total_counts;results[condition][stage]=stage_results
        report[condition]['ppo_minus_bc_return']=paired(np.mean([
            p['return_']-b['return_'] for p,b in zip(results[condition]['ppo_final'],results[condition]['bc'])],axis=0))
        report[condition]['selected_minus_bc_return']=paired(np.mean([
            p['return_']-b['return_'] for p,b in zip(results[condition]['dev_selected'],results[condition]['bc'])],axis=0))
    gates={};minimum=config['acceptance']
    for condition in report:
        r=report[condition]['dev_selected'];s=r['summary']
        gates[condition]=dict(return_ci=r['paired_return']['ci95'][0]>0,
            enemy_base_terminal_ci=r['paired_terminal_fraction']['ci95'][0]>0,
            enemy_base_hp_ci=r['paired_enemy_base_hp']['ci95'][1]<0,
            own_base_not_worse=r['paired_base_hp_loss']['mean']>=0,
            all_seed_returns=all(v['paired_return']['mean']>=0 for v in r['seeds'].values()),
            zero_errors=s['bad_heal']==0 and s['gate_errors']==0,
            opening=s['opening_front_fraction']>=minimum['opening_front_fraction_min'],
            post_out=s['post_out_reselect']>=minimum['post_outpost_reselection_fraction_min'],
            hit_spin=s['hit_spin']>=minimum['observed_hit_spin_fraction_min'],
            quiet_off=s['quiet_off']>=minimum['quiet_spin_off_fraction_min'],
            recovery_reselect=s['recovery_reselect']>=minimum['recovery_exit_reselection_fraction_min'],
            all_selected_have_ppo_updates=all(json.loads((trained/f'{seed}_training.json').read_text())['best_round']>0
                                             for seed in registration['seeds']))
    passed=all(all(v.values()) for v in gates.values())
    current={p.name:sha256(p) for p in trained.glob('*.pt')}
    assert current==weight_hashes
    write_json(out/'summary.json',dict(schema='uc_mission_frozen_v1',fold=fold,scenarios_per_condition=len(seeds),
        report=report,network_counts=counts,acceptance=gates,all_course_gates_passed=passed,
        decision='retain_BT; no deployment' if not passed else 'proxy gates only; retain BT pending navigation and independent validation',
        weights_unchanged=True,weights=weight_hashes,
        evidence='synthetic task effects and CAD grid route-time proxy; no real Nav2/MPPI or combat validation',
        pairing='same exogenous scenario and receipt stream; endogenous HP/location differ after actions; shadow BT also evaluated on each identical network observation',
        uncertainty='paired bootstrap over layout identities after averaging model seeds; conditional on fixed UC map/proxy, no multiple-comparison correction',
        trace_files_sha256={p.name:sha256(p) for p in out.glob('*trace.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--trained',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--fold',choices=['dev','test'],default='test')
    p.add_argument('--limit',type=int);a=p.parse_args();evaluate(a.prepared,a.trained,a.out,fold=a.fold,limit=a.limit)
