"""Export frozen pressure MLPs and audit geometry, styles and actual task events."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_selector_numpy import NumpySelector
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_pressure_styles import load,make_agent,sources
from scripts.uc_selector_experiment import digest


def rows(path):
    with gzip.open(path,'rt') as f:return [json.loads(x) for x in f]


def export(root):
    settings,_,_,_=load(root);out=root/'numpy_export';out.mkdir(exist_ok=False);report={}
    rng=np.random.default_rng(96323)
    for seed in settings['model_seeds']:
        model=make_agent(root,'new',seed).model
        weights={k:v.numpy() for k,v in model.state_dict().items()}
        path=out/f'{seed}.npz';np.savez_compressed(path,**weights);numpy=NumpySelector(weights)
        differences=[];latencies=[];argmax=0
        for i in range(120):
            s=rng.normal(0,.5,(1,34)).astype(np.float32);c=rng.normal(0,.5,(1,9,27)).astype(np.float32)
            m=rng.random((1,9))>.3;m[:,0]=True
            with torch.no_grad():logits,value,_=model(torch.as_tensor(s),torch.as_tensor(c),torch.as_tensor(m))
            start=time.perf_counter();l,v,_=numpy.forward(s,c,m);elapsed=(time.perf_counter()-start)*1000
            if i>=20:latencies.append(elapsed)
            differences.extend([float(np.abs(logits.numpy()[m]-l[m]).max()),float(np.abs(value.numpy()-v).max())])
            argmax+=int((logits.argmax(-1).numpy()!=l.argmax(-1)).sum())
        report[str(seed)]=dict(max_abs_error=max(differences),argmax_disagreements=argmax,
            p95_ms=float(np.quantile(latencies,.95)),export_sha256=digest(path),
            weight_sha256=digest(root/'models'/f'{seed}.pt'),parameters=sum(p.numel() for p in model.parameters()))
    passed=all(x['max_abs_error']<1e-4 and x['argmax_disagreements']==0 for x in report.values())
    write_json(out/'verification.json',dict(passed=passed,models=report,
        inference_source_sha256=digest('rl_bt/uc_selector_numpy.py'),
        measurement='workstation CPU batch1 NumPy forward only; not NUC/ROS/Nav2',deployment='shadow_only'))
    if not passed:raise ValueError('Pressure NumPy export parity failed')


def probability(logits,actions):
    x=logits-logits.max(1,keepdims=True);p=np.exp(x);p/=p.sum(1,keepdims=True)
    return p[np.arange(len(p)),actions]


def sensitivity(root,seed,condition):
    path=root/'final'/f'{condition}_{seed}_snapshots.jsonl.gz';samples=rows(path)
    if not samples:return dict(samples=0)
    with np.load(root/'numpy_export'/f'{seed}.npz') as f:model=NumpySelector({k:f[k] for k in f.files})
    s=np.array([v['state'] for v in samples],np.float32)
    c=np.array([v['candidates'] for v in samples],np.float32);m=np.array([v['mask'] for v in samples],bool)
    low=s.copy();high=s.copy();low[:,32]=.2;high[:,32]=.85
    l,_,_=model.forward(low,c,m);h,_,_=model.forward(high,c,m)
    changed=l.argmax(1)!=h.argmax(1)
    baseline,_,_=model.forward(s,c,m);chosen=baseline.argmax(1)
    eligible=np.isin(chosen,[1,2,3,8]);current=s[:,16:25].argmax(1)
    risk_data={}
    for tag,risk in [('low',.05),('high',.95)]:
        sc=s.copy();cc=c.copy();idx=np.arange(len(s))
        cc[idx,chosen,10]=risk;cc[idx,chosen,17]=1;cc[idx,chosen,18]=0
        cc[idx,chosen,26]=np.clip(risk-c[idx,chosen,10],-1,1)
        sc[current==chosen,15]=risk
        v,_,_=model.forward(sc,cc,m);risk_data[tag]=(v,v.argmax(1))
    low_prob=probability(risk_data['low'][0],chosen);high_prob=probability(risk_data['high'][0],chosen)
    return dict(samples=len(samples),style_changed_actions=int(changed.sum()),
        style_changed_fraction=float(changed.mean()),
        low_style_action_histogram=dict(Counter(map(int,l.argmax(1)))),
        high_style_action_histogram=dict(Counter(map(int,h.argmax(1)))),
        pressure_choice_probe_samples=int(eligible.sum()),
        higher_risk_lowered_probability=int(((high_prob<low_prob-1e-5)&eligible).sum()),
        risk_caused_different_action=int(((risk_data['high'][1]!=risk_data['low'][1])&eligible).sum()),
        interpretation='counterfactual feature sensitivity at frozen received observations, not executed actions, reward evidence or labels')


def trace_audit(path):
    r=rows(path);goals=Counter();arrivals=Counter();completions=Counter();withdrawals=Counter()
    different=Counter();valid_risk=0;silent=0;arrival_with_high_risk=0
    for x in r:
        key=str(x['new']);goals[key]+=1
        if x['new']!=x['bt'] and not x['forced']:different[key]+=1
        arrivals[key]+=int(x['arrived'])
        # The raw completion marker can denote a teammate finishing the structure
        # while an option is in transit. Require arrival by completion time here.
        finished=x['completed'] and x['arrived'] and x.get('arrival_s',1e9)<=x.get('completion_s',-1)
        completions[key]+=int(finished)
        withdrawals[key]+=int(x.get('ended_before_arrival',False))
        valid_risk+=int(x['risk_valid']);silent+=int(not x['fresh'])
        arrival_with_high_risk+=int(x['arrived'] and x['risk']>.8)
    return dict(goals=dict(goals),arrivals=dict(arrivals),arrived_completions=dict(completions),
        ended_before_arrival=dict(withdrawals),different_from_same_frame_bt=dict(different),
        closed_gate_new_goals=silent,fresh_risk_on_issue=valid_risk,
        arrival_records_with_issue_risk_above_point8=arrival_with_high_risk,
        completion_definition='structure zero, support receipt or heal exit after recorded arrival; not merely to-point or causal physical attack attribution')


def report(root):
    settings,_,_,_=load(root);final=json.loads((root/'final/summary.json').read_text())
    frozen=json.loads((root/'frozen_selection.json').read_text());registration=json.loads((root/'registration.json').read_text())
    export_check=json.loads((root/'numpy_export/verification.json').read_text())
    audit={};sensitive={}
    for condition in settings['conditions']:
        audit[condition]={str(seed):trace_audit(root/'final'/f'{condition}_{seed}_targets.jsonl.gz') for seed in settings['model_seeds']}
    for condition in ['mixed','stress']:
        sensitive[condition]={str(seed):sensitivity(root,seed,condition) for seed in settings['model_seeds']}
    checks=dict(frozen_sources_unchanged=all(digest(p)==v for p,v in frozen['sources'].items()),
        frozen_weights_unchanged=all(digest(root/p)==v for p,v in frozen['weights'].items()),
        identity_hash_unchanged=digest(root/'identities.npz')==registration['identity_sha256'],
        no_closed_gate_goals=all(x['closed_gate_new_goals']==0 for v in audit.values() for x in v.values()),
        no_violated_masks=all(x['audit']['mask_errors']==0 for c in final['conditions'].values() for x in c['models'].values()),
        no_bad_healing=all(x['means']['bad_heal']==0 for c in final['conditions'].values() for x in c['models'].values()),
        no_real_or_tdt_action_labels=registration['real_action_labels']==registration['tdt_training_rows']==0,
        numpy_parity=export_check['passed'])
    write_json(root/'delivery_audit.json',dict(checks=checks,trace_audit=audit,sensitivity=sensitive,
        report_source_sha256=digest(Path(__file__)),raw_completion_requires_arrival_filter=True,
        counterfactual_sensitivity_used_for_training=False))
    ds=json.loads((root/'dataset_manifest.json').read_text());g=settings['geometry']
    lines=['# UC 前压倾向、外围落点与双方 AI 风格','',
        '本轮是新的站点/ETA任务代理课程，旧冻结实验、权重和成绩未覆盖。双方7个机器人有独立任务调度、目标、ETA移动进度、停留时间和中途风格变化；不是7个独立学习的神经网络，也不是接触/弹道仿真。','',
        '## 已落实','',
        '- 自身：显式前压偏好0.2/0.5/0.85，默认0.85；在BT合法候选中用MLP选择。低血回补、门禁和姿态规则仍由BT负责。',
        '- 队友/对手：每实体分别随机rush、guard、roam、support，风格停留36/52/76秒；压力组切换更快。风格改变任务目标和占位进度，进而改变接收风险、覆盖、结构进度及中央占位代理分。',
        '- 训练/部署观测：34维状态、9×27维候选；增加己方前哨、明确自身偏好、带有效位/年龄的队友覆盖及接收风险变化。真实AI风格ID不进入actor；全部未来计划和实体真值只用于模拟和诊断。',
        '- 对称结构：双方前哨均被结算，己方前哨未归零时己基地保护。中央控制分来自争夺占位，单纯守家不再刷控制代理分。不是完整官方裁判规则。','',
        '## 外围几何','',
        '项目内原始UC STL保持不变。新base_b=(22.7,7.1)，替换旧点(22.3,7.5)；front_n向x正向移10cm至(19.65,12.52)，因为原点向x负向偏8cm时4个朝向碰坡沿。','',
        f"四点共{g['sampled_ray_count']}条高度/视线采样；4点×5个落点偏移×12朝向=240组近似包络检查全部通过。重算全部72条ego静态路线，新基地外围距结构中心约{g['points'][-1]['horizontal_distance_m']:.3f}米。",'',
        '所有包络检查采用局部地面切平面假设、近似仿真包络、10mm地面间隙及35mm支撑容差；这不是持续扫掠、动态接触、实车落点或Nav2/MPPI证据。视线起点/目标高度和2.1–3.6m近距带仍为工程假设，未从历史录像标定有效射程。额外AI站点的移动是平面距离/ETA代理，未认证实体过阶或兑矿。','',
        '## 训练与数据','',
        f"从上一轮三份冻结PPO MLP扩展输入暖启动；新增特征初始权重为零，测试验证旧输入映射函数保持。重新采集{ds['episodes']}条训练身份轨迹、{ds['live_submissions']}条未终局提交、{ds['free_decisions']}个自由决策；BC只学习实际提交的合成教师任务，没有离线IQL/DT next-state档案声明。",'',
        f"三个种子{settings['model_seeds']}，各{settings['bc_batches']}批BC，随后{settings['ppo_rounds']}×{settings['ppo_lanes']}×210={settings['ppo_rounds']*settings['ppo_lanes']*210:,}个PPO时间步（含强制帧/终局填充）；分别屏蔽自由动作与存活价值损失。历史94队HP幅度校准仅继承旧课程；历史真实动作标签0条、TDT训练0条。",'',
        '主奖励仍为接收观测的等权基地/控制度潜势增量，额外0.04前哨进度、±0.3终局、至多0.05提前结束、0.0005换点成本。前压风格额外乘0.12×偏好×收到的队伍结构进度，死亡扣0.08；没有奖励只在前沿停留。风格奖励改变训练取舍，最终验收仍看等权分与代价。','',
        '## 新留出对照','',
        f"训练前登记{final['final_identity_count']}个新RNG身份，排除既有训练/开发/最终身份。每场复用同一外生风格/噪声配置；动作分歧后自身轨迹及响应不同。旧PPO、当前BT和新MLP使用同候选、接收观测接口与执行代理。三种子逐场平均后bootstrap；这是实验统计，不是部署集成。",'',
        '| 条件 | 新网络−BT等权分 [95% CI] | 新−旧PPO等权分 | 敌基地摧毁率差pp | 限制结束时间差s | 前压时间占比差 |',
        '|---|---:|---:|---:|---:|---:|']
    for condition,c in final['conditions'].items():
        a=c['paired_average'];v=a['balanced_objective'];lo,hi=v['ci95']
        lines.append(f"| {condition} | {v['delta']:+.5f} [{lo:+.5f},{hi:+.5f}] | {c['versus_previous']['balanced_objective']['delta']:+.5f} | {a['enemy_base_zero']['delta']*100:+.2f} | {a['restricted_end_s']['delta']:+.2f} | {a['forward_fraction']['delta']:+.3f} |")
    lines+=['','敌基地摧毁率是420秒内敌基地归零且己基地仍存活，非比赛胜率；未摧毁时限制结束时间统一记420秒。前压时间指到达前哨/基地外围且机器人仍可执行的时长占比，不是奖励项。','',
        '冻结轮次：'+', '.join(f"{m['seed']}→{m['round']}" for m in frozen['members'])+'。', '',
        f"登记主门槛：{'通过' if final['admitted'] else '未通过，保留BT'}。主门槛为mixed/stress等权分CI下限>0、摧毁率代价≤2pp、时间代价≤10s，各种子主组均值不回退，全部条件无非法派发/错误回血。其他风格分层完整报告，不因主门槛通过就声称覆盖一切对手。全部权重仍为影子用途。",'',
        '## 实时改选与完成','',
        '| mixed成员 | 前哨外围目标/到点/完成 | 基地外围目标/到点/完成 | 前哨内换点 | 风险更新/改提议 |',
        '|---|---:|---:|---:|---:|']
    for seed in settings['model_seeds']:
        a=audit['mixed'][str(seed)];m=final['conditions']['mixed']['models'][str(seed)]['audit']
        count=lambda names,key:sum(a[key].get(str(i),0) for i in names)
        front='/'.join(str(count([1,2,3],key)) for key in ['goals','arrivals','arrived_completions'])
        base='/'.join(str(count([8],key)) for key in ['goals','arrivals','arrived_completions'])
        lines.append(f"| {seed} | {front} | {base} | {m.get('front_to_other_front',0)} | {m.get('active_risk_updates',0)}/{m.get('risk_update_different_proposals',0)} |")
    lines+=['','完成按记录到达时间不晚于完成时间筛选；原始标记也可能是队友在自身在途时完成结构，不能全部算本机任务成功。到点、在途结束和结构/支援/回补完成分别统计。模型自身结构进度另用结算模型的份额记账，不是历史掉血归因。','',
        '## 自身风格与观测敏感性','',
        '| 偏好 | 等权分 | 前压占比 | 敌基地摧毁率 | 限制结束时间s |','|---|---:|---:|---:|---:|']
    for preference,v in final['self_style'].items():
        lines.append(f"| {preference} | {v['balanced_objective']:.5f} | {v['forward_fraction']:.3f} | {100*v['enemy_base_zero']:.2f}% | {v['restricted_end_s']:.2f} |")
    lines+=['','同一冻结权重在相同测试身份下改变偏好；另测40秒降至0.2、80秒恢复0.85的运行时输入变化。不能仅因接入旋钮就宣称风格已学会。', '',
        '| 同观测快照 | 偏好变化导致改选/样本 | 升高候选风险后降低选择概率/前压样本 | 风险导致改选 |',
        '|---|---:|---:|---:|']
    for condition,models in sensitive.items():
        for seed,a in models.items():
            lines.append(f"| {condition}/{seed} | {a.get('style_changed_actions',0)}/{a['samples']} | {a.get('higher_risk_lowered_probability',0)}/{a.get('pressure_choice_probe_samples',0)} | {a.get('risk_caused_different_action',0)} |")
    lines+=['','这些是冻结接收观测上的特征扰动，未执行动作、收益或真实监督标签均不能由此产生；只有前面的实际执行对照可以评价收益。风格敏感性与风险敏感性为诊断，不参与模型选择。','',
        '## 故障、部署与限制','',
        '| 成员 | 路线关闭清除/暴露 | 低血回补/暴露 | 断流错误新目标 |',
        '|---|---:|---:|---:|']
    for seed,a in final['event_probes'].items():
        lines.append(f"| {seed} | {a.get('blocked_target_cleared',0)}/{a.get('block_exposed',0)} | {a.get('health_shock_recovery',0)}/{a.get('health_shock_exposed',0)} | {a.get('closed_gate_dispatch',0)} |")
    lines+=['','回补、来源门禁和失效目标清除属于BT。随机化已落实到7个任务调度实体，但尚无实机检测漏检分布、独立对手学习、完整裁判/经济、重装兑矿或可跨阶实体接触验证。自瞄、开火、热控、锁定和实际小陀螺不属于此实验。','',
        '三份新权重已导出纯NumPy；verification.json记录参数、误差和工作站时延。新的PressureShadow仍无派发权，增加队友覆盖来源、己方前哨和明确偏好绑定，缺失时不给可用建议；不等于已接真实ROS/NUC。','',
        '## 复现','',
        '```bash',"export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''",
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.prepare_uc_pressure_course --out runs/uc_pressure_geometry_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_pressure_styles register --prepared runs/uc_pressure_geometry_NEW --out runs/uc_pressure_styles_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_pressure_styles train --out runs/uc_pressure_styles_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_pressure_styles evaluate --out runs/uc_pressure_styles_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.report_uc_pressure_styles --trained runs/uc_pressure_styles_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m pytest -q tests/test_uc_pressure_styles.py',
        '```','',
        '所有输出需使用新目录，最终评估拒绝覆盖。全部源码、数据、旧权重来源和新权重有哈希。审计：'+json.dumps(checks,ensure_ascii=False)+'。']
    ablation_path=root/'perimeter_ablation/summary.json'
    if ablation_path.exists():
        ablation=json.loads(ablation_path.read_text());insert=lines.index('## 自身风格与观测敏感性')
        section=['## 外围点执行消融','',
            '训练前登记前128个新最终身份。对同一冻结网络重跑完整轨迹，分别只保留前哨点1/2/3，或到点后锁住当前前哨点直至失效；回补与来源门禁保持。下表为允许全部外围点减去受限方案的等权分差。单个区间跨零时不能说该外围策略更好。','',
            '| 条件/种子 | 全部−固定1 | 全部−固定2 | 全部−固定3 | 全部−锁点 |','|---|---:|---:|---:|---:|']
        for condition,models in ablation['conditions'].items():
            for seed,modes in models.items():
                entries=[]
                for mode in ['only_1','only_2','only_3','sticky']:
                    v=modes[mode]['balanced_objective'];lo,hi=v['ci95']
                    entries.append(f"{v['delta']:+.4f} [{lo:+.4f},{hi:+.4f}]")
                section.append(f"| {condition}/{seed} | "+' | '.join(entries)+' |')
        lines[insert:insert]=section+['','固定点关闭时的等待计入代价，不靠事后删除失败局提高表现；只有全部点胜过固定/锁点才支持该组需要实时选点。','']
    insert=lines.index('/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_pressure_styles evaluate --out runs/uc_pressure_styles_NEW')
    lines.insert(insert,'/home/kellen/anaconda3/envs/robot/bin/python -m scripts.evaluate_uc_pressure_perimeters register --trained runs/uc_pressure_styles_NEW')
    insert=lines.index('/home/kellen/anaconda3/envs/robot/bin/python -m scripts.report_uc_pressure_styles --trained runs/uc_pressure_styles_NEW')
    lines.insert(insert,'/home/kellen/anaconda3/envs/robot/bin/python -m scripts.evaluate_uc_pressure_perimeters evaluate --trained runs/uc_pressure_styles_NEW')
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    if not all(checks.values()):raise ValueError('Pressure delivery audit failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trained',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    if not (a.trained/'numpy_export').exists():export(a.trained)
    report(a.trained)
