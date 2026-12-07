"""Development-only BT/RL complementarity ablation, no training or final test."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from rl_bt.uc_hybrid_waypoint import HybridWaypointSelector
from rl_bt.uc_tempo_learning import TempoEnv,TempoPolicy
from rl_bt.inspection_grouped_dataset import sha256
from scripts.train_uc_mission import tensors
from scripts.prepare_uc_mission_course import write_json
from scripts.evaluate_uc_mission import paired


def simulate(kind,model,seeds,travel,cfg,hybrid_cfg,stress):
    e=TempoEnv(seeds,travel,cfg,stress=stress)
    selectors=[HybridWaypointSelector(hybrid_cfg) for _ in seeds]
    decisions=[];goals=[];active=np.full(e.n,-1);source_history={};network_calls=0
    counter=dict(rl_reconsiderations=0,bt_execution_holds=0,bt_overrides=0,network_diff_bt=0,
                 accepted_goals=0,illegal_dispatch=0,completed_navigation_tasks=0,nonforced_rl_goals=0)
    for frame in range(210):
        obs=e.observe();bt=e.legacy_teacher();fallback,posture=bt
        if model is not None:
            with torch.inference_mode():logits,_,_=model(*tensors(obs))
            logits=logits.numpy();network=logits.argmax(1);network_calls+=1
        task=fallback.copy();meta=[]
        if kind=='network_waypoints':task=network;meta=[dict(owner='RL',reason='every_tick') for _ in seeds]
        elif kind=='hybrid':
            for lane,selector in enumerate(selectors):
                decision=selector.select(obs[0][lane],obs[1][lane],obs[2][lane],
                    bt_candidate=int(fallback[lane]),network_logits=logits[lane])
                task[lane]=decision.candidate_id;meta.append(asdict(decision))
                counter['rl_reconsiderations']+=decision.owner=='RL'
                counter['bt_execution_holds']+=decision.owner=='BT_execution'
                counter['bt_overrides']+=decision.owner=='BT'
                if decision.reconsidered:
                    decisions.append(dict(frame=frame,t_s=frame*2,scenario=lane,proposal=int(task[lane]),
                        same_observation_bt=int(fallback[lane]),**meta[-1],
                        state=obs[0][lane].tolist(),mask=obs[2][lane].tolist(),logits=logits[lane].tolist()))
        else:meta=[dict(owner='BT',reason='legacy_reference') for _ in seeds]
        counter['network_diff_bt']+=int(((task!=fallback)&(obs[2].sum(1)>1)).sum())
        source_history[frame]=meta
        old=e.target.copy();_,newly=e.step(task,posture)
        invalid=e.last_changed|e.last_invalid
        for lane in np.flatnonzero(invalid&(active>=0)):
            goals[active[lane]].update(end_s=e.t,end_reason='invalidated' if e.last_invalid[lane] else 'reselected')
            active[lane]=-1
        for lane in np.flatnonzero(e.last_changed):
            issued=int(e.applied_issued[lane]);source=source_history.get(issued//2,meta)[lane]
            forced=bool(e.latch[lane]);owner='BT_recovery' if forced else source['owner']
            goal=dict(frame=frame,t_s=frame*2,scenario=int(lane),old_goal=int(old[lane]),new_goal=int(e.target[lane]),
                actual_proposal_s=issued,owner=owner,forced=forced,arrival_s=None,end_s=None,end_reason=None)
            active[lane]=len(goals);goals.append(goal)
            counter['accepted_goals']+=1;counter['nonforced_rl_goals']+=owner=='RL'
            counter['illegal_dispatch']+=not bool(obs[2][lane,e.target[lane]]) or not bool(obs[0][lane,2])
        for lane in np.flatnonzero((active>=0)&(e.remaining<=0)):
            if goals[active[lane]]['arrival_s'] is None:
                goals[active[lane]]['arrival_s']=e.t;counter['completed_navigation_tasks']+=1
        for lane in np.flatnonzero(newly&(active>=0)):
            goals[active[lane]].update(end_s=e.t,end_reason='session_ended');active[lane]=-1
    counter['network_forward_calls']=network_calls
    return e.results(),counter,decisions,goals


def evaluate(prepared,trained,out,limit=256):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((prepared/'config.json').read_text());travel=np.load(prepared/'travel.npy')
    config_path=Path('configs/uc_hybrid_waypoint_v1.json');hybrid_cfg=json.loads(config_path.read_text())
    reg=json.loads((trained/'registration.json').read_text())
    weights={f'{seed}_selected.pt':sha256(trained/f'{seed}_selected.pt') for seed in reg['seeds']}
    with np.load(prepared/'seeds.npz') as raw:seeds=raw['dev'][:limit]
    write_json(out/'registration.json',dict(scope='development diagnostics only',limit=limit,
        old_final_opened=False,new_final_opened=False,tdt_opened=False,new_training_samples=0,
        config=hybrid_cfg,config_sha256=sha256(config_path),frozen_weights=weights,
        source_sha256={p:sha256(Path(p)) for p in ['rl_bt/uc_hybrid_waypoint.py','scripts/evaluate_uc_hybrid_waypoint.py']},
        isolation='all three arms use legacy BT posture; compare waypoint selection/cadence only'))
    report={}
    for condition in ['normal','stress']:
        stress=condition=='stress';base,counts,_,goals=simulate('bt',None,seeds,travel,cfg,hybrid_cfg,stress)
        np.savez_compressed(out/f'{condition}_bt.npz',**base)
        report[condition]=dict(bt={k:float(v.mean()) for k,v in base.items()})
        for kind in ['network_waypoints','hybrid']:
            values=[];entries={}
            for seed in reg['seeds']:
                model=TempoPolicy();model.load_state_dict(torch.load(trained/f'{seed}_selected.pt',map_location='cpu',weights_only=True));model.eval()
                result,counts,decisions,goals=simulate(kind,model,seeds,travel,cfg,hybrid_cfg,stress)
                assert counts['illegal_dispatch']==0
                np.savez_compressed(out/f'{condition}_{seed}_{kind}.npz',**result)
                for label,events in [('decisions',decisions),('goals',goals)]:
                    with gzip.open(out/f'{condition}_{seed}_{kind}_{label}.jsonl.gz','xt') as f:
                        for event in events:f.write(json.dumps(event)+'\n')
                entries[str(seed)]=dict(counts=counts,summary={k:float(v.mean()) for k,v in result.items()})
                values.append(result)
                print(json.dumps(dict(condition=condition,kind=kind,seed=seed,
                    switches=float(result['switches'].mean()),balanced=float(result['balanced_objective'].mean()))),flush=True)
            mean={k:np.mean([v[k] for v in values],0) for k in values[0]}
            report[condition][kind]=dict(summary={k:float(v.mean()) for k,v in mean.items()},seeds=entries,
                paired_vs_bt={k:paired(mean[k]-base[k]) for k in
                    ['balanced_objective','enemy_base_zero','restricted_end_s','switches','deadline_losses']})
    assert weights=={p:sha256(trained/p) for p in weights}
    write_json(out/'summary.json',dict(report=report,development_only=True,new_training_samples=0,
        weights_unchanged=True,physical_dispatch_enabled=False,
        note='complementary decision cadence under same BT safety and posture; no final-set admission conclusion'))
    lines=['# BT/RL互补：选点职责与开发对照','',
        'BT负责合法性、低血回补、任务执行与回退，RL只负责下一合法点的排序。'
        '融合选择器在启动、任务完成／失效、前哨变化、队友请求变化、回补退出、风险变化及周期检查时重新考虑目标，'
        '执行承诺期间不随机切换BT/RL。模拟姿态由BT负责，以隔离选点贡献。','',
        '此次仅使用开发身份，三个既有冻结模型；新增训练0，原最终集、新最终集和TDT均未打开。'
        '这是对融合接口的开发诊断，不能代替新留出验证。','',
        '| 条件 | 模式 | 终结率 | 等权分 | 切换/局 | 截止期损失/局 | 限制终结秒 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for condition,items in report.items():
        for kind in ['bt','network_waypoints','hybrid']:
            s=items[kind] if kind=='bt' else items[kind]['summary']
            lines.append(f"| {condition} | {kind} | {s['enemy_base_zero']:.2%} | {s['balanced_objective']:.4f} | "
                f"{s['switches']:.2f} | {s['deadline_losses']:.2f} | {s['restricted_end_s']:.2f} |")
    lines+=['','保留全部逐种子指标与配对区间，不按本开发结果自动扩权。'
        '门禁错误派发0；合法性是BT贡献，不能记作网络学会规则。'
        '到点／改选日志与任务结束原因独立记录；路线仍是离线时间代理，不是Nav2或实车。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=256);a=p.parse_args();evaluate(a.prepared,a.trained,a.out,a.limit)
