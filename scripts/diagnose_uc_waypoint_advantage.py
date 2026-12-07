"""Trace the best development score even when admission failed; never a final test."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_waypoint_advantage import WaypointAdvantage
from scripts.evaluate_uc_waypoint_advantage import rollout, summary
from scripts.evaluate_uc_mission import paired
from scripts.prepare_uc_mission_course import write_json


def diagnose(trained,out):
    out.mkdir(parents=True,exist_ok=False)
    reg=json.loads((trained/'registration.json').read_text())
    dev=json.loads((trained/'development_selection.json').read_text())
    cfg=reg['config'];prepared=Path(reg['prepared'])
    candidate=max((x for x in dev['candidates'] if x['margin']<1e6),key=lambda x:x['key'])
    selection={k:candidate[k] for k in ['margin','disagreement']}
    with np.load(prepared/'seeds.npz') as raw:ids=raw['dev'][:cfg['development_scenarios']]
    models=[]
    for seed in cfg['model_seeds']:
        model=WaypointAdvantage(cfg.get('output_components',1))
        model.load_state_dict(torch.load(trained/f'{seed}.pt',map_location='cpu',weights_only=True))
        models.append(model.eval())
    travel=np.load(prepared/'travel.npy')
    write_json(out/'registration.json',dict(scope='post-selection development diagnosis only',
        no_final_rollouts=True,candidate=selection,development_id_count=len(ids),
        candidate_admission_passed=candidate['eligible'],
        trained_complete_sha256=sha256(trained/'complete.json'),
        evaluator_sha256=sha256(Path(__file__)),
        weights={p.name:sha256(p) for p in trained.glob('*.pt')}))
    report={}
    for name in ['normal','stress']:
        arrays={}
        for mode,policies in [('bt',None),('diagnostic_network',models)]:
            result,counts,events,goals=rollout(policies,ids,travel,reg['course'],cfg,
                                            stress=name=='stress',trace=True,**selection)
            arrays[mode]=result
            np.savez_compressed(out/f'{name}_{mode}.npz',**result)
            for label,records in [('decisions',events),('goals',goals)]:
                with gzip.open(out/f'{name}_{mode}_{label}.jsonl.gz','xt') as f:
                    for record in records:f.write(json.dumps(record)+'\n')
            got=summary(result)
            expected=dev['baseline'][name] if policies is None else candidate['results'][name]
            for key,value in got.items():
                if not np.isclose(value,expected[key],atol=1e-10,rtol=0):
                    raise ValueError(f'Development replay differs: {name}/{mode}/{key}')
            rl_goals=[g for g in goals if g['owner'].startswith('RL')]
            report.setdefault(name,{})[mode]=dict(summary=got,counts=counts,
                rl_goals=len(rl_goals),rl_arrived=sum(g['arrival_s'] is not None for g in rl_goals),
                rl_structure_completed=sum(g['structure_completed'] for g in rl_goals),
                rl_support_completed=sum(g['support_completed'] for g in rl_goals),
                rl_cancelled=sum(g['end_reason'] in ['reselected','invalidated'] for g in rl_goals))
        report[name]['paired_descriptive_only']={k:paired(arrays['diagnostic_network'][k].astype(float)
                                                          -arrays['bt'][k].astype(float))
            for k in ['balanced_objective','base_difference','control_difference','enemy_base_zero',
                      'restricted_end_s','switches','deadline_losses']}
    write_json(out/'summary.json',dict(report=report,candidate=selection,
        admitted=False,scope='development only; same identities already used for selection',
        repeat_is_not_independent_validation=True,final_outcomes_opened=False,
        policy='keep BT; learned changes improve some metrics but violate declared ending constraints'))
    lines=['# UC选点网络：未通过准入的开发诊断','',
        '这是已参与选择的开发集复算，区间仅供描述；不是新留出验证。网络、BT使用同一外部接收流和候选规则，'
        '动作后内生位置与HP会分叉，同帧影子BT则读取同一观测。','',
        '|条件|模式|等权分|基地HP差|控制度差|敌基地终结|限制终结秒|切换/局|截止期损失/局|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,item in report.items():
        for mode in ['bt','diagnostic_network']:
            r=item[mode]['summary']
            lines.append(f"|{name}|{mode}|{r['balanced_objective']:.5f}|{r['base_difference']:.1f}|"
                f"{r['control_difference']:.2f}|{r['enemy_base_zero']:.2%}|{r['restricted_end_s']:.2f}|"
                f"{r['switches']:.2f}|{r['deadline_losses']:.2f}|")
        q=item['diagnostic_network']
        lines+=['',f"{name}：网络实际新目标{q['rl_goals']}，到点{q['rl_arrived']}，"
            f"结构任务完成{q['rl_structure_completed']}，支援完成{q['rl_support_completed']}，"
            f"被改选／失效取消{q['rl_cancelled']}；门禁错误派发{q['counts']['illegal_dispatch']}。",'']
    lines+=['保持BT。网络实测推理与开发指标改善不能代替独立收益验证，更不能代表Nav2到点、实际攻击或实车效果。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trained',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1);diagnose(a.trained,a.out)
