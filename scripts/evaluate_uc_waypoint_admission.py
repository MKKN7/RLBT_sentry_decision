"""Freeze development-selected composition under the user's explicit tolerances."""
from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_waypoint_advantage import WaypointAdvantage
from scripts.evaluate_uc_waypoint_advantage import rollout,summary
from scripts.evaluate_uc_mission import paired
from scripts.prepare_uc_mission_course import write_json
from scripts.verify_uc_waypoint_advantage import verify


def accepted(deltas,illegal,*,max_terminal_drop,max_extra_seconds):
    return (deltas['balanced_objective']['ci95'][0]>0
            and deltas['enemy_base_zero']['mean']>=-max_terminal_drop
            and deltas['restricted_end_s']['mean']<=max_extra_seconds
            and illegal==0)


def evaluate(trained,development,frozen,*,max_terminal_drop,max_extra_seconds):
    if (frozen/'admission_frozen_policy.json').exists():
        raise ValueError('Policy already frozen or evaluated; no final reselection')
    verify(trained,frozen,frozen/'input_verification.json')
    reg=json.loads((trained/'registration.json').read_text())
    revised_reg=json.loads((development/'registration.json').read_text())
    revised=json.loads((development/'development_selection.json').read_text())
    original=json.loads((trained/'development_selection.json').read_text())
    for name,digest in revised_reg['sources_sha256'].items():
        if sha256(Path(name))!=digest:raise ValueError(f'Development source changed: {name}')
    if revised_reg['weights']!=json.loads((trained/'complete.json').read_text())['weights']:
        raise ValueError('Development weights differ')
    for condition in original['baseline']:
        for metric,value in original['baseline'][condition].items():
            if not np.isclose(value,revised['baseline'][condition][metric],atol=1e-10,rtol=0):
                raise ValueError('Original/revised development baselines differ')
    candidates=[]
    for label,items,config in [('original_gate',original['candidates'],reg['config']),
                               ('revised_time_gate',revised['candidates'],revised_reg['config'])]:
        for value in items:
            row=copy.deepcopy(value)
            row.update(family=label,config=copy.deepcopy(config))
            candidates.append(row)
    eligible=[x for x in candidates if all(
        value['enemy_base_zero']>=original['baseline'][condition]['enemy_base_zero']-max_terminal_drop-1e-12
        and value['restricted_end_s']<=original['baseline'][condition]['restricted_end_s']+max_extra_seconds
        for condition,value in x['results'].items())]
    chosen=max(eligible,key=lambda x:x['key'])
    base_score=np.mean([r['balanced_objective'] for r in original['baseline'].values()])
    if chosen['key'][0]<=base_score+1e-9:
        raise ValueError('No development gain within user tolerances; final stays unopened')
    selection={k:chosen[k] for k in ['margin','disagreement']}
    freeze=dict(user_preference='equal base/control first; accepts 1-2 percentage point terminal cost and around ten seconds',
        max_terminal_drop=max_terminal_drop,max_extra_seconds=max_extra_seconds,
        family=chosen['family'],config=chosen['config'],selection=selection,
        development_results=chosen['results'],selection_key=chosen['key'],
        candidate_families=['cached original development grid','new predicted-time tolerance development grid'],
        no_new_training=True,prior_final_outcomes_opened=False,
        original_development_sha256=sha256(trained/'development_selection.json'),
        revised_development_sha256=sha256(development/'development_selection.json'),
        weights=json.loads((trained/'complete.json').read_text())['weights'],
        evaluator_sha256=sha256(Path(__file__)))
    # Written before loading/rolling out the held-out IDs; no post-final choice.
    write_json(frozen/'admission_frozen_policy.json',freeze)
    cfg=chosen['config'];models=[]
    for seed in cfg['model_seeds']:
        model=WaypointAdvantage(3)
        model.load_state_dict(torch.load(trained/f'{seed}.pt',map_location='cpu',weights_only=True))
        models.append(model.eval())
    ids=np.load(frozen/'fresh_test_ids.npy')
    travel=np.load(Path(reg['prepared'])/'travel.npy')
    report={}
    for condition in ['normal','stress']:
        arrays={}
        for mode,policies in [('bt',None),('hybrid',models)]:
            result,counts,events,goals=rollout(policies,ids,travel,reg['course'],cfg,
                stress=condition=='stress',trace=True,**selection)
            arrays[mode]=result
            np.savez_compressed(frozen/f'admission_{condition}_{mode}.npz',**result)
            for label,records in [('decisions',events),('goals',goals)]:
                with gzip.open(frozen/f'admission_{condition}_{mode}_{label}.jsonl.gz','xt') as f:
                    for record in records:f.write(json.dumps(record)+'\n')
            rl=[g for g in goals if g['owner'].startswith('RL')]
            report.setdefault(condition,{})[mode]=dict(summary=summary(result),counts=counts,
                rl_goals=len(rl),rl_arrived=sum(g['arrival_s'] is not None for g in rl),
                rl_structure_completed=sum(g['structure_completed'] for g in rl),
                rl_support_completed=sum(g['support_completed'] for g in rl),
                rl_cancelled_before_arrival=sum(g['arrival_s'] is None and
                    g['end_reason'] in ['reselected','invalidated'] for g in rl))
            print(json.dumps(dict(condition=condition,mode=mode,
                balanced=float(result['balanced_objective'].mean()),
                terminal=float(result['enemy_base_zero'].mean()))),flush=True)
        deltas={key:paired(arrays['hybrid'][key].astype(float)-arrays['bt'][key].astype(float))
                for key in ['balanced_objective','base_difference','control_difference','enemy_base_zero',
                            'own_base_hp','restricted_end_s','switches','deadline_losses']}
        passed=accepted(deltas,report[condition]['hybrid']['counts']['illegal_dispatch'],
                        max_terminal_drop=max_terminal_drop,max_extra_seconds=max_extra_seconds)
        report[condition].update(paired=deltas,acceptance_passed=bool(passed))
    write_json(frozen/'admission_summary.json',dict(report=report,
        acceptance_passed=all(x['acceptance_passed'] for x in report.values()),
        max_terminal_drop=max_terminal_drop,max_extra_seconds=max_extra_seconds,
        frozen_policy_sha256=sha256(frozen/'admission_frozen_policy.json'),
        final_retuning=False,scope='fixed UC synthetic proxy; new RNG identities; not real match or Nav2'))
    lines=['# UC互补选点：按用户明确代价上限的冻结配对结果','',
        '控制度与基地血量差等权；允许终结率均值下降最多2个百分点、限制终结时间均值增加最多10秒。'
        '这些上限在新验证执行前按用户明确回复登记。所有权重保持不变，未按验证结果选模型或阈值。','',
        '|条件|模式|等权分|基地HP差|控制度差|敌基地终结|限制终结秒|切换/局|截止期损失/局|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    notes=[]
    for condition,item in report.items():
        for mode in ['bt','hybrid']:
            r=item[mode]['summary']
            lines.append(f"|{condition}|{mode}|{r['balanced_objective']:.5f}|{r['base_difference']:.1f}|"
                f"{r['control_difference']:.2f}|{r['enemy_base_zero']:.2%}|{r['restricted_end_s']:.2f}|"
                f"{r['switches']:.2f}|{r['deadline_losses']:.2f}|")
        q=item['paired']['balanced_objective'];n=item['hybrid']
        notes.append(f"{condition} 等权差 {q['mean']:+.6f}，95% CI {q['ci95']}；通过={item['acceptance_passed']}。"
            f"网络目标{n['rl_goals']}、到点{n['rl_arrived']}、结构任务完成{n['rl_structure_completed']}、"
            f"支援完成{n['rl_support_completed']}、到点前撤销{n['rl_cancelled_before_arrival']}。")
    lines+=['',*notes,'','这是同一固定UC代理的1024个新RNG身份，每种条件逐局配对。不能据此声称真实对局、'
        '完整官方规则、Combat XML、Nav2／MPPI或实车达标。小陀螺、回补、合法性、执行恢复仍由BT负责。'
        '门禁关闭时没有可派发意图；实际来源绑定未验证。']
    (frozen/'admission_report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['trained','development','frozen']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--max-terminal-drop',type=float,required=True)
    p.add_argument('--max-extra-seconds',type=float,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    evaluate(a.trained,a.development,a.frozen,max_terminal_drop=a.max_terminal_drop,max_extra_seconds=a.max_extra_seconds)
