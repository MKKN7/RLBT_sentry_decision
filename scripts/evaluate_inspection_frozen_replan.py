"""Frozen neural inference and paired dynamic replanning; no new training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.inspection_dispatch_recovery import confirm_recovery
from rl_bt.inspection_frozen_replan import Perturbations, simulate
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_referee_replay import make_clock
from rl_bt.inspection_round_batch import Course
from rl_bt.match_timeline import ROUND_PROFILES
from scripts.audit_dataset_integrity import historical, synthetic
from scripts.evaluate_inspection_dispatch_recovery import ARCHIVE, checked, opened, read_archive
from scripts.evaluate_inspection_random_link import replay_fixture, SEEDS, CLUSTERS
from scripts.report_inspection_round_batch import write
from scripts.train_inspection_round_ppo import paired
from scripts.train_inspection_tie_ppo import ROOT


CONDITIONS=('healthy','withdrawal','route_unreachable','observation_missing','link_loss_recovery','combined')
POLICIES=('three_step','trained_89301','trained_89303','trained_89309')
SPEED=.45
EXTRA_SOURCES=('rl_bt/inspection_frozen_replan.py','scripts/evaluate_inspection_frozen_replan.py',
    'rl_bt/navigation_contract.py','rl_bt/contracts.py','rl_bt/inspection_dispatch_recovery.py',
    'scripts/evaluate_inspection_random_link.py','scripts/evaluate_inspection_dispatch_recovery.py',
    'scripts/audit_dataset_integrity.py','rl_bt/inspection_grouped_dataset.py')


def update_status(out,payload):
    """Status is mutable progress; immutable evidence still uses exclusive write."""
    temp=out/'status.json.tmp'
    temp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    temp.replace(out/'status.json')


def fixture(scene, course, condition, groups, link_seeds):
    """Public events fixed by layout and old link seeds, independently of policy."""
    if condition not in CONDITIONS:raise ValueError('Unknown condition')
    profile=ROUND_PROFILES[scene]
    times=np.arange(0,profile.duration_ms+1,profile.decision_period_ms)
    n,k=course.tasks.shape
    gate=np.broadcast_to(opened(make_clock(scene,'healthy')[0])[:,None],(len(times),n)).copy()
    if condition in ('link_loss_recovery','combined'):
        for ids,seed in zip(groups,link_seeds,strict=True):
            raw,_,_=replay_fixture(scene,int(seed),'compound')
            gate[:,ids]=opened(tuple(confirm_recovery(raw,required_samples=2)))[:,None]
    if condition in ('observation_missing','combined'):
        # Entire candidate observation expires; two distinct synthetic packets restore admission.
        for wave in (3,6):
            start=course.release_ms[:,wave*3:wave*3+3].min(1)+1000
            gate&=~((times[:,None]>=start[None]+1250)&(times[:,None]<start[None]+9000))
    withdrawal=np.full((n,k),-1,np.int64)
    if condition in ('withdrawal','combined'):
        for wave in (0,4):
            s=slice(wave*3,wave*3+3)
            withdrawal[:,s]=course.release_ms[:,s].min(1)[:,None]+1000
    site=course.tasks[:,6].copy()
    start=np.full(n,profile.duration_ms+1,np.int64)
    end=start.copy()
    if condition in ('route_unreachable','combined'):
        start=course.release_ms[:,6:9].min(1)+1000
        end=start+12000
    gate[-1]=False
    return Perturbations(gate,withdrawal,site,start,end)


def weight_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def metrics(row,p,period):
    dispatch=row['dispatches'];infer=row['inferences'];commands=row['navigation_commands']
    replacements=[r for r in dispatch if r['cause'] in
        ('task_withdrawn','route_unreachable','observation_or_link_recovery') and r['previous_job']>=0]
    sends=[r for r in commands if r['kind']=='send_goal']
    closed=sum(not p.gate[r['at_ms']//period,r['lane']] for r in sends)
    completed=sum(r['outcome']=='completed' for r in replacements)
    neural_replacements=[r for r in replacements if r['neural']]
    return dict(layouts=len(row['points']),mean_points=float(row['points'].mean()),
        mean_completed=float(row['completed'].mean()),mean_switches=float(row['switches'].mean()),
        mean_disruption_switches=float(row['disruption_switches'].mean()),
        mean_deadline_loss=float(row['deadline_loss'].mean()),
        dispatches=len(dispatch),network_inference_frames=len(infer),network_differs_from_BT=sum(r['changed_from_bt'] for r in infer),
        changed_task_frames=sum(r['changed'] for r in dispatch),
        interruption_cancels=sum(r['outcome'] in ('task_withdrawn','route_unreachable') for r in dispatch),
        replacement_dispatches=len(replacements),replacement_completed=completed,
        neural_replacement_dispatches=len(neural_replacements),
        neural_replacement_completed=sum(r['outcome']=='completed' for r in neural_replacements),
        mean_interrupted_transit_ms=float(row['interrupted_transit_ms'].mean()),
        erroneous_send_while_gate_closed=int(closed),synthetic_navigation_sends=len(sends),
        ignored_stale_success_checks=sum(r['kind']=='synthetic_cancel_terminal' for r in commands))


def save_trace(folder,row,model,global_ids):
    folder.mkdir(parents=True,exist_ok=False)
    dispatch=row['dispatches']
    for r in dispatch:r['layout_index']=int(global_ids[r['lane']])
    for r in row['navigation_commands']:r['layout_index']=int(global_ids[r['lane']])
    for name,records in (('dispatches',dispatch),('navigation',row['navigation_commands'])):
        with (folder/f'{name}.jsonl').open('x') as handle:
            for r in records:handle.write(json.dumps(r,allow_nan=False)+'\n')
    infer=row['inferences']
    k=row['finished_at'].shape[1]
    x=np.stack([r['inputs'] for r in infer]) if infer else np.empty((0,k,9),np.float32)
    mask=np.stack([r['mask'] for r in infer]) if infer else np.empty((0,k),bool)
    logits=np.stack([r['logits'] for r in infer]) if infer else np.empty((0,k),np.float32)
    actions=np.array([r['action'] for r in infer],np.int64)
    replay_errors=0;max_error=0.
    if model is not None:
        with torch.inference_mode():
            for start in range(0,len(infer),256):
                out,_=model(torch.from_numpy(x[start:start+256]),torch.from_numpy(mask[start:start+256]))
                values=out.numpy();valid=mask[start:start+256]
                max_error=max(max_error,float(np.max(np.abs(values[valid]-logits[start:start+256][valid]))))
                replay_errors+=int(np.sum(values.argmax(1)!=actions[start:start+256]))
        if max_error>2e-6:raise AssertionError('Frozen inference replay changed logits')
    outcome=np.array([dispatch[r['dispatch_index']]['outcome'] for r in infer],dtype='U32')
    np.savez_compressed(folder/'trace.npz',layout_indices=global_ids,points=row['points'],
        completed=row['completed'],finished_at=row['finished_at'],switches=row['switches'],
        disruption_switches=row['disruption_switches'],deadline_loss=row['deadline_loss'],
        interrupted_transit_ms=row['interrupted_transit_ms'],inputs=x,action_mask=mask,logits=logits,
        action=actions,bt_action=np.array([r['bt_action'] for r in infer],np.int64),
        inference_at_ms=np.array([r['at_ms'] for r in infer],np.int64),
        inference_layout_index=np.array([global_ids[r['lane']] for r in infer],np.int64),
        inference_reason=np.array([r['reason'] for r in infer],dtype='U32'),outcome=outcome)
    return dict(trace_sha256=sha256(folder/'trace.npz'),
        dispatch_sha256=sha256(folder/'dispatches.jsonl'),navigation_sha256=sha256(folder/'navigation.jsonl'),
        replay_argmax_mismatches=replay_errors,replay_max_logit_error=max_error)


def compare(rows,groups,seed):
    # Fixed model seeds averaged within the paired layout, then cluster means.
    def contrast(field):
        delta=np.mean([r[field] for r in rows[1:]],axis=0)-rows[0][field]
        return paired(np.array([delta[g].mean() for g in groups]),np.random.default_rng(seed))
    result={name:contrast(name) for name in ('points','completed','switches','disruption_switches','deadline_loss')}
    result['individual_models_points']={label:paired(np.array([(r['points']-rows[0]['points'])[g].mean()
        for g in groups]),np.random.default_rng(seed)) for label,r in zip(POLICIES[1:],rows[1:],strict=True)}
    return result


def evaluate_scene(scene,archive,out,spec,frozen,hashes,models):
    profile=ROUND_PROFILES[scene]
    for file,expected in ((f'{scene}_routes.npz',spec['maps'][scene]['archive_sha256']),
                          (f'{scene}_test.npz',frozen['evaluation'][scene]['trace_sha256'])):
        hashes[file]=checked(archive/file,expected)
    with np.load(archive/f'{scene}_routes.npz',allow_pickle=False) as data:
        stations=data['stations_xy_m'];distance=data['distance_m']
    for record in spec['maps'][scene]['input_files'].values():
        checked(ROOT/record['path'],record['sha256'])
    with np.load(archive/f'{scene}_test.npz',allow_pickle=False) as data:
        case=data['cases'].tolist().index('0.45/healthy')
        course=Course(*(data[k] for k in ('origin','tasks','release_ms','deadline_ms','task_reward')),data['travel_ms'][case])
        expected_points=data['reward'][case,[data['methods'].tolist().index(p) for p in POLICIES]]
    rng=np.random.default_rng(SEEDS[scene])
    groups=rng.permutation(len(course.origin)).reshape(CLUSTERS,-1)
    link_seeds=rng.integers(1,1_000_000_000,CLUSTERS)
    fixtures={condition:fixture(scene,course,condition,groups,link_seeds) for condition in CONDITIONS}
    np.savez_compressed(out/f'{scene}_fixtures.npz',groups=groups,link_seeds=link_seeds,
        origin=course.origin,tasks=course.tasks,release_ms=course.release_ms,deadline_ms=course.deadline_ms,
        reward=course.reward,travel_ms=course.travel_ms,stations_xy_m=stations,
        **{f'{condition}_{key}':getattr(fixtures[condition],key)
           for condition in CONDITIONS for key in Perturbations.__dataclass_fields__})
    results={}
    for condition in CONDITIONS:
        p=fixtures[condition]
        rows=[];stats={}
        for i,(label,model) in enumerate([('three_step',None),*models.items()]):
            row=simulate(profile,course,p,scene=scene,map_record=spec['maps'][scene],stations=stations,model=model)
            stat=metrics(row,p,profile.decision_period_ms)
            proof=save_trace(out/f'{scene}_{condition}_{label}',row,model,np.arange(len(course.origin)))
            stat.update(proof)
            if stat['erroneous_send_while_gate_closed']:raise AssertionError('Dispatch crossed BT gate')
            if condition=='healthy':
                np.testing.assert_array_equal(row['points'],expected_points[i])
            rows.append(row);stats[label]=stat
            print(json.dumps(dict(scene=scene,condition=condition,policy=label,**stat)),flush=True)
        results[condition]=dict(policies=stats,paired=compare(rows,groups,SEEDS[scene]),
            meanpoints=np.stack([r['points'] for r in rows]).mean(1).tolist())
    return dict(layouts=len(course.origin),map_hash=spec['maps'][scene]['map_hash'],
        static_unreachable_pairs=spec['maps'][scene]['unreachable_ordered_pairs'],
        link_clusters=CLUSTERS,fixture_sha256=sha256(out/f'{scene}_fixtures.npz'),conditions=results)


def run(out,archive,profiles=('uc',)):
    profiles=tuple(profiles)
    if not profiles or len(profiles)!=len(set(profiles)) or any(s not in ROUND_PROFILES for s in profiles):
        raise ValueError('Choose unique supported profiles; default is UC only')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    spec,frozen,hashes,models=read_archive(archive)
    before={name:weight_hash(model) for name,model in models.items()}
    sources={p:sha256(ROOT/p) for p in set(spec['source_sha256'])|set(EXTRA_SOURCES)}
    # Validate both legacy datasets without reassigning a single group or label.
    dataset=historical(ROOT/'runs/uc_map_and_dataset_audit_20261205/rmuc_2026_region_dataset.sqlite',
                       ROOT/'runs/uc_map_and_dataset_audit_20261205/sentry_splits.json')
    grouped=synthetic(ROOT/'runs/inspection_grouped_dataset_20261123')
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(schema='inspection_frozen_dynamic_replan_v1',conditions=CONDITIONS,policies=POLICIES,profiles_evaluated=profiles,
        scope='Frozen neural inference + offline navigation contract + static route-time proxy; no real Nav2, contact or hardware',
        action_boundary='BT cancellation and admission; network only ranks multiple top-scoring BT ties',
        new_training_samples=0,new_optimizer_updates=0,heldout_used_for_tuning=False,
        source_sha256=sources,archive_sha256=hashes,archive=str(archive),
        historical_integrity=dataset,grouped_layout_integrity=grouped,archived_training=frozen['training'],
        perturbation_contract=dict(unknown_gate='blocks new sends; committed work continues',
            cancellation='wait one 500ms tick for synthetic terminal receipt',
            partial_route='preserve traversed-prefix cost; blocked forward leg disallowed',
            stop_evidence='no physical stop or navigation tracking claimed'),
        nominal_speed_mps=SPEED,comparison_unit='12 paired link clusters per map; three fixed model seeds averaged',
        primary='points paired delta; stable benefit requires positive CI in every evaluated profile and disruption condition',
        weight_hash_before=before)
    write(out/'manifest.json',manifest)
    for p,digest in sources.items():
        dest=out/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/p).read_bytes())
        if sha256(dest)!=digest:raise ValueError('Source changed during snapshot')
    started=time.monotonic()
    try:
        update_status(out,dict(status='running'))
        scenes={scene:evaluate_scene(scene,archive,out,spec,frozen,hashes,models) for scene in profiles}
        after={name:weight_hash(model) for name,model in models.items()}
        if before!=after or any(p.grad is not None for m in models.values() for p in m.parameters()):
            raise AssertionError('Frozen model changed or accumulated gradients')
        for p,digest in hashes.items():
            if sha256(archive/p)!=digest:raise ValueError('Frozen archive changed')
        if any(sha256(ROOT/p)!=digest or sha256(out/'source'/p)!=digest for p,digest in sources.items()):
            raise ValueError('Implementation changed during evaluation')
        stable=all(v['paired']['points']['ci95'][0]>0 for s in scenes.values()
                   for k,v in s['conditions'].items() if k!='healthy')
        summary=dict(**manifest,status='complete',profiles=scenes,weight_hash_after=after,
            sources_and_weights_unchanged=True,stable_benefit=bool(stable),retain_BT=not stable,
            wall_s=time.monotonic()-started)
        write(out/'summary.json',summary);update_status(out,dict(status='complete',stable_benefit=bool(stable)))
        return summary
    except BaseException as error:
        update_status(out,dict(status='error',error=repr(error)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=ARCHIVE)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--profiles',nargs='+',choices=tuple(ROUND_PROFILES),default=['uc'])
    args=parser.parse_args();run(args.out.resolve(),args.archive.resolve(),args.profiles)
