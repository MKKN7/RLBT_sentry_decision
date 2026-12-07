"""Development selection and preregistered fresh paired option evaluation."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_tempo_learning import TempoEnv
from rl_bt.uc_waypoint_advantage import AdvantageController, WaypointAdvantage, predict_advantage
from scripts.evaluate_uc_mission import paired
from scripts.prepare_uc_mission_course import write_json


def summary(result):
    return {k:float(v.mean()) for k,v in result.items()}


def rollout(models, seeds, travel, course, settings, *, stress=False, margin=0., disagreement=0., trace=False):
    env = TempoEnv(seeds, travel, course, stress=stress)
    controller = AdvantageController(len(seeds), settings, margin=margin, disagreement=disagreement)
    counts = dict(network_rows=0, reconsiderations=0, accepted_options=0,
                  changed_from_rl=0, illegal_dispatch=0, recovered_then_selected=0)
    events, goals, history = [], [], {}
    active = np.full(env.n, -1)
    exits = np.zeros(env.n, int)
    resume = np.zeros(env.n, bool)
    for frame in range(210):
        obs = env.observe()
        bt, spin = env.legacy_teacher()
        old = env.target.copy()
        old_out = env.outpost.copy()
        old_support = env.supports.copy()
        if models:
            mean, std, components, component_std = predict_advantage(models, obs, bt,
                target_scale=settings['target_scale'],objective_constraints=settings.get('objective_constraints'),
                return_components=True)
            action, info = controller.select(obs, bt, mean, std)
            counts['network_rows'] += int((obs[0][:, 2] > .5).sum())
        else:
            action = bt.copy()
            mean = std = np.zeros((env.n, 9))
            info = dict(owner=np.full(env.n,'BT'), considered=np.zeros(env.n,bool),
                        predicted_gain=np.zeros(env.n), urgent=np.zeros(env.n,bool))
        counts['reconsiderations'] += int(info['considered'].sum())
        counts['accepted_options'] += int((info['owner']=='RL').sum())
        resume |= env.supply_exits > exits
        exits = env.supply_exits.copy()
        resumed = resume & (action > 0) & (action != 7) & (obs[0][:,2] > .5)
        counts['recovered_then_selected'] += int(resumed.sum())
        resume &= ~resumed
        history[frame] = dict(owner=info['owner'].copy(), gain=info['predicted_gain'].copy())
        if trace:
            for lane in np.flatnonzero(info['considered'] & (action != bt)):
                events.append(dict(kind='network_proposal',frame=frame,time_s=env.t,
                    scenario=int(lane),scenario_seed=int(seeds[lane]),bt_candidate=int(bt[lane]),
                    proposed_candidate=int(action[lane]),state=obs[0][lane].tolist(),
                    mask=obs[2][lane].tolist(),candidates=obs[1][lane].tolist(),
                    estimated_advantage=mean[lane].tolist(),member_disagreement=std[lane].tolist(),
                    return_components=components[lane].tolist(),component_disagreement=component_std[lane].tolist(),
                    predicted_gain=float(info['predicted_gain'][lane]),owner=str(info['owner'][lane])))
        _, newly = env.step(action, spin)
        for lane in np.flatnonzero((env.last_changed|env.last_invalid)&(active>=0)):
            goals[active[lane]].update(end_s=env.t,
                end_reason='invalidated' if env.last_invalid[lane] else 'reselected')
            active[lane] = -1
        for lane in np.flatnonzero(env.last_changed):
            issued = int(env.applied_issued[lane])
            source = history.get(issued//2, history[frame])
            owner = 'BT_recovery' if env.latch[lane] else str(source['owner'][lane])
            counts['changed_from_rl'] += owner.startswith('RL')
            illegal = not bool(obs[2][lane, env.target[lane]]) or not bool(obs[0][lane,2])
            counts['illegal_dispatch'] += int(illegal)
            active[lane] = len(goals)
            goals.append(dict(frame=frame,time_s=frame*2,scenario=int(lane),
                scenario_seed=int(seeds[lane]),old_goal=int(old[lane]),new_goal=int(env.target[lane]),
                proposal_time_s=issued,owner=owner,arrival_s=None,end_s=None,end_reason=None,
                structure_completed=False,support_completed=False))
        for lane in np.flatnonzero((active>=0)&(env.remaining<=0)):
            if goals[active[lane]]['arrival_s'] is None:
                goals[active[lane]]['arrival_s'] = env.t
        completed_out = (old_out>0)&(env.outpost<=0)
        for lane in np.flatnonzero((active>=0)&(completed_out|(env.base<=0)|(env.supports>old_support))):
            goals[active[lane]]['structure_completed'] |= bool(completed_out[lane] or env.base[lane]<=0)
            goals[active[lane]]['support_completed'] |= bool(env.supports[lane]>old_support[lane])
        for lane in np.flatnonzero(newly&(active>=0)):
            goals[active[lane]].update(end_s=env.t,end_reason='episode_ended')
            active[lane] = -1
    assert counts['illegal_dispatch']==0
    return env.results(), counts, events, goals


def select_development(models, seeds, travel, course, settings, out):
    baseline = {name:rollout(None,seeds,travel,course,settings,stress=name=='stress')[0]
                for name in ['normal','stress']}
    choices = []
    grid = [(m,d) for m in settings['development_margin_grid']
             for d in settings['development_disagreement_grid']]
    grid.append((1e6,0.))
    for margin, disagreement in grid:
        results = {name:rollout(models,seeds,travel,course,settings,stress=name=='stress',
                               margin=margin,disagreement=disagreement)[0]
                   for name in baseline}
        item = dict(margin=margin,disagreement=disagreement,
                    results={name:summary(value) for name,value in results.items()})
        safe = all(value['enemy_base_zero'].mean()>=baseline[name]['enemy_base_zero'].mean()
                   and value['restricted_end_s'].mean()<=baseline[name]['restricted_end_s'].mean()+1e-6
                   for name,value in results.items())
        key = [np.mean([r['balanced_objective'].mean() for r in results.values()]),
               np.mean([r['enemy_base_zero'].mean() for r in results.values()]),
               -np.mean([r['restricted_end_s'].mean() for r in results.values()])]
        item.update(eligible=bool(safe),key=[float(x) for x in key])
        choices.append(item)
        print(json.dumps(dict(stage='dev',margin=margin,disagreement=disagreement,
                              eligible=bool(safe),key=item['key'])),flush=True)
    selected = max((x for x in choices if x['eligible']),key=lambda x:x['key'])
    write_json(out/'development_selection.json',dict(
        baseline={name:summary(r) for name,r in baseline.items()},
        candidates=choices,selected=selected,selection=settings['selection'],
        constraints='no mean terminal or restricted-time regression in either dev condition',
        final_opened=False))
    return {k:selected[k] for k in ['margin','disagreement']}


def register(prepared, config_path, out):
    out.mkdir(parents=True,exist_ok=False)
    settings = json.loads(config_path.read_text())
    rng = np.random.default_rng(settings['fresh_test_seed'])
    fresh = rng.choice(np.arange(1,settings['fresh_test_scenarios']*100,dtype=np.int64),
                       settings['fresh_test_scenarios'],replace=False) + (1<<48)
    # Prior test identities are checked only for disjointness; no outcomes are read.
    with np.load(prepared/'seeds.npz') as prior:
        for key in prior.files:
            assert not np.intersect1d(fresh,prior[key]).size
    np.save(out/'fresh_test_ids.npy',fresh)
    write_json(out/'registration.json',dict(config=settings,config_sha256=sha256(config_path),
        prepared=str(prepared),scenario_ids_sha256=sha256(out/'fresh_test_ids.npy'),
        split='fresh RNG identities on existing fixed UC proxy and route table, not new physical maps',
        prior_final_identities_checked_only=True,prior_final_outcomes_opened=False,
        acceptance=settings['acceptance'],conditions=['normal','stress'],
        baseline='unchanged legacy BT, identical posture owner',
        sources_sha256={p:sha256(Path(p)) for p in ['rl_bt/uc_waypoint_advantage.py',
            'scripts/train_uc_waypoint_advantage.py','scripts/evaluate_uc_waypoint_advantage.py']}))


def evaluate(trained,out):
    if (out/'summary.json').exists():
        raise ValueError('Frozen evaluation already completed; no test retuning')
    frozen = json.loads((out/'registration.json').read_text())
    registration = json.loads((trained/'registration.json').read_text())
    for p,digest in registration['sources_sha256'].items():
        if sha256(Path(p))!=digest:raise ValueError(f'Training source changed: {p}')
    for p,digest in frozen['sources_sha256'].items():
        if sha256(Path(p))!=digest:raise ValueError(f'Preregistered source changed: {p}')
    if sha256(out/'fresh_test_ids.npy')!=frozen['scenario_ids_sha256']:
        raise ValueError('Test identity hash changed')
    settings = registration['config']
    selection = json.loads((trained/'complete.json').read_text())['selection']
    development=json.loads((trained/'development_selection.json').read_text())
    baseline_key=np.mean([r['balanced_objective'] for r in development['baseline'].values()])
    if selection['margin']>=1e6 or development['selected']['key'][0]<=baseline_key+1e-9:
        raise ValueError('No development gain; do not open a fresh final for an identical or worse policy')
    write_json(out/'frozen_policy.json',dict(selection=selection,
        training_complete_sha256=sha256(trained/'complete.json'),
        weights={p.name:sha256(p) for p in trained.glob('*.pt')}))
    models = []
    for seed in settings['model_seeds']:
        model = WaypointAdvantage(settings.get('output_components',1))
        model.load_state_dict(torch.load(trained/f'{seed}.pt',map_location='cpu',weights_only=True))
        models.append(model.eval())
    ids = np.load(out/'fresh_test_ids.npy')
    prepared = Path(registration['prepared'])
    travel = np.load(prepared/'travel.npy')
    report = {}
    for name in ['normal','stress']:
        results = {}
        for kind,policies in [('bt',None),('hybrid',models)]:
            result,counts,events,goals = rollout(policies,ids,travel,registration['course'],settings,
                stress=name=='stress',trace=True,**selection)
            np.savez_compressed(out/f'{name}_{kind}.npz',**result)
            for label,records in [('decisions',events),('goals',goals)]:
                with gzip.open(out/f'{name}_{kind}_{label}.jsonl.gz','xt') as f:
                    for record in records:f.write(json.dumps(record)+'\n')
            results[kind]=result
            report.setdefault(name,{})[kind]=dict(summary=summary(result),counts=counts,
                arrived_goals=sum(g['arrival_s'] is not None for g in goals),
                completed_structure_goals=sum(g['structure_completed'] for g in goals),
                completed_support_goals=sum(g['support_completed'] for g in goals))
            print(json.dumps(dict(condition=name,mode=kind,balanced=float(result['balanced_objective'].mean()),
                                  terminal=float(result['enemy_base_zero'].mean()))),flush=True)
        deltas = {k:paired(results['hybrid'][k].astype(float)-results['bt'][k].astype(float))
                  for k in ['balanced_objective','base_difference','control_difference',
                            'enemy_base_zero','own_base_hp','restricted_end_s','switches','deadline_losses']}
        accepted = (deltas['balanced_objective']['ci95'][0]>0 and deltas['enemy_base_zero']['mean']>=0
                    and deltas['restricted_end_s']['mean']<=0
                    and report[name]['hybrid']['counts']['illegal_dispatch']==0)
        report[name].update(paired=deltas,acceptance_passed=bool(accepted))
    write_json(out/'summary.json',dict(report=report,acceptance_passed=all(x['acceptance_passed'] for x in report.values()),
        selection=selection,scope='same fixed synthetic UC proxy; no Nav2, NUC, or real match claim',
        new_training=False,final_retuning=False))
    lines=['# UC BT互补选点：冻结配对结果','',
           '|条件|模式|等权分|敌基地终结率|限制终结秒|切换/局|截止期损失/局|',
           '|---|---|---:|---:|---:|---:|---:|']
    for name,item in report.items():
        for mode in ['bt','hybrid']:
            r=item[mode]['summary']
            lines.append(f"|{name}|{mode}|{r['balanced_objective']:.5f}|{r['enemy_base_zero']:.2%}|"
                         f"{r['restricted_end_s']:.2f}|{r['switches']:.2f}|{r['deadline_losses']:.2f}|")
        p=item['paired']['balanced_objective']
        lines+=['',f"{name} 等权分配对差 {p['mean']:+.6f}，95% CI {p['ci95']}；验收 {item['acceptance_passed']}。",'']
    lines+=['本结果仅为同一固定地图代理的新RNG场景验证。门禁、回补、姿态和执行恢复由BT承担；'
            '网络仅估计相对BT的短选点选项收益。反事实训练标签来自仿真，不是历史真实动作。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--register-only',action='store_true')
    p.add_argument('--prepared',type=Path)
    p.add_argument('--config',type=Path,default=Path('configs/uc_waypoint_advantage_v1.json'))
    p.add_argument('--trained',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if a.register_only:register(a.prepared,a.config,a.out)
    else:evaluate(a.trained,a.out)
