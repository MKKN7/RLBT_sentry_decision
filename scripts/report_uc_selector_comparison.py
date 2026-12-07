"""Audit frozen comparison outcomes and write an evidence-bounded report."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import digest,load,source_files


def read_trace(path):
    with gzip.open(path,'rt') as f:return [json.loads(x) for x in f]


def trace_audit(root,condition,kind,seed):
    base=root/'final'/f'{condition}_{kind}_{seed}'
    targets=read_trace(str(base)+'_targets.jsonl.gz')
    proposals=read_trace(str(base)+'_proposals.jsonl.gz')
    exits={}
    for x in proposals:
        if x['recovery_exit']:exits.setdefault(x['seed'],[]).append(x['t_s'])
    # Recovery completion is linked to the next confirmed exit, not just arrival.
    for x in targets:
        if x['new']==7:
            exit_times=[t for t in exits.get(x['seed'],[]) if t>x['t_s']]
            if exit_times:
                x['task_completed']=True;x['completion_s']=min(exit_times)
    network=[x for x in targets if x['network_diff']]
    types=Counter(str(x['new']) for x in network)
    changed=[x for x in proposals if x['free'] and x['action']!=x['bt']]
    return dict(actual_target_changes=len(targets),different_from_same_observation_bt=len(network),
        network_different_target_histogram=dict(types),
        network_different_arrivals=sum(x['arrived'] for x in network),
        network_different_task_completions=sum(x['task_completed'] for x in network),
        network_different_withdrawn_before_arrival=sum(x.get('withdrawn_before_arrival',False) for x in network),
        network_changed_proposals=len(changed),example_changed_proposals=changed[:8],
        closed_gate_new_goals=sum(not x['fresh'] for x in targets),
        confirmed_recovery_exits=sum(map(len,exits.values())),
        evidence='actual abstract executor targets; completion means structure zero, six-second support, or confirmed heal exit; arrival separate')


def report(root):
    settings,course,travel,seeds=load(root)
    final=json.loads((root/'final/summary.json').read_text())
    frozen=json.loads((root/'frozen_selection.json').read_text())
    dataset=json.loads((root/'dataset_manifest.json').read_text())
    numpy=json.loads((root/'numpy_export/verification.json').read_text())
    memory=json.loads((root/'history_ablation/summary.json').read_text())
    faults=json.loads((root/'faults/summary.json').read_text())
    envelope=json.loads((root/'evaluation_envelope.json').read_text())
    audits={condition:{f'{kind}_{seed}':trace_audit(root,condition,kind,seed)
            for kind in settings['algorithms'] for seed in settings['model_seeds']}
            for condition in final['conditions']}
    checks=dict(train_dev_test_disjoint=all(not set(seeds[a])&set(seeds[b]) for a,b in
        [('train','dev'),('train','test'),('dev','test')]),
        dataset_hash_matches=digest(root/'offline.npz')==dataset['sha256']==frozen['dataset_sha256'],
        no_historical_action_labels=dataset['real_labels']==dataset['tdt_rows']==0,
        all_new_goals_fresh=all(v['closed_gate_new_goals']==0 for c in audits.values() for v in c.values()),
        no_illegal_choices=all(v['audit']['mask_errors']==0 for c in final['conditions'].values() for v in c['policies'].values()),
        no_bad_healing=all(v['means']['bad_heal']==0 for c in final['conditions'].values() for v in c['policies'].values()),
        numpy_parity=numpy['passed'],
        frozen_sources_match=all(digest(k)==v for k,v in frozen['source_sha256'].items()),
        all_metadata_still_frozen=all(digest(root/k)==v for k,v in envelope['files'].items()),
        evaluation_sources_match=all(digest(k)==v for k,v in envelope['sources'].items()))
    checks['fault_gate_integrity']=all(x['audit']['stale_new_goals']==0 and x['audit']['masked_proposals']==0
        for x in faults['policies'].values())
    write_json(root/'delivery_audit.json',dict(checks=checks,trace_audits=audits,
        source_sha256={p:digest(p) for p in source_files()+['rl_bt/uc_selector_numpy.py',
            'rl_bt/uc_selector_shadow.py','scripts/export_uc_selector_numpy.py',
            'scripts/evaluate_uc_selector_memory_ablation.py','scripts/run_uc_selector_final.py',
            'scripts/evaluate_uc_selector_faults.py',
            'scripts/report_uc_selector_comparison.py']},
        weight_sources=frozen['files'],dataset=dataset))
    lines=['# UC：三维外围候选与 PPO / IQL / DT 冻结对照','',
        '本轮只做UC任务选点。所有算法和Python BT参考使用同一外部随机场景、接收观测接口、候选门禁、固定姿态规则及路线执行代理。策略分歧后自身轨迹和HP自然不同；每个网络帧另记该实际观测下的BT建议。不是Combat XML实际运行、Nav2闭环或实车比赛。','',
        '## 数据与训练','',
        f"离线数据：{dataset['episodes']}个训练身份，{dataset['live_transitions']}条未终局转移，{dataset['free_decisions']}个自由决策；BT、旧BT、旧冻结PPO、合法探索各256条完整轨迹。动作是仿真中实际提交的任务意图，另存延迟后应用动作。没有把未执行的BT建议当动作标签。",'',
        'BC / IQL / DT共用这份轨迹；PPO从BC暖启动，GRU PPO以完整210帧序列学习记忆。IQL使用双Q、expectile V、V(next) bootstrap与AWR，不对未记录动作取max。DT使用因果RTG/state/action；部署预算仅由训练回报分位数和开发选择确定，随后减去已收到奖励，不读取测试真实未来回报。','',
        f"每算法保留三个训练种子 {settings['model_seeds']}。每种PPO实际采集 {settings['ppo_rounds']*settings['ppo_lanes']*210:,} 个时间步/种子（包含强制与终局填充）；自由动作actor损失与存活价值损失分别屏蔽。训练中不持续追加教师惩罚。",'',
        '奖励主要为接收到的等权基地/控制度潜势增量：0.5×(己基地HP−敌基地HP)/10000 + 0.5×(己控制度−敌控制度)/420；另加0.04前哨进度、±0.3终局、至多0.05提前终结及0.0005换点成本。最终选模型看开发集等权分和代价门槛，不看训练reward。','',
        '历史613局/96队只继承既有训练压力校准；TDT18局保持独立，真实动作监督0条。旧2026历史位置未配准本2027图，不能倒推某次掉血由某站位射手造成。此次没有从TDT或赛果生成任务标签。','',
        '## 三维候选','',
        '读取项目内 assets/navigation_reference/uc_original/field.stl，379082个三角面；SHA256 93ff0118af176f388c171b239acfdcac72c17cbe0b523350d5d916d3236fe10b。使用双面三角形线段求交，保留凹结构和竖面，不用单个凸包封闭孔洞。没有重复变换坐标。','',
        '| 外围点 | 距结构中心 m | 支撑高度 m | 选定高度视线通过率 |','|---|---:|---:|---:|']
    for p in settings['geometry']['points']:
        lines.append(f"| {p['name']} | {p['horizontal_distance_m']:.3f} | {p['support_z_m']:.3f} | {p['selected_height_clear_fraction']:.0%} |")
    lines+=['','每点5个源高度×6个目标高度×3个横向偏移，共720条采样。源高度0.22m高于支撑面、前哨目标世界z=0.85m、基地z=0.65m、目标自体排除半径0.62m，均为明确工程假设；高度扫描通过不等于实际枪口、装甲高度、弹道或命中率。近距带2.1–3.6m没有经验标定，不宣称射程上限。当前四点所有采样都清晰，未增加真实动态遮挡实体。','',
        '几何特征追加至23维候选；BT先过滤不合格视线候选。开局“前哨压力”任务家族由BT给定，网络在外围点中选择；这一开局战术本身不是网络自主发现。低血≤30%回己方指定基地补给点、确认回血至≥70%再放行仍由BT负责。受击小陀螺和安静退出是所有算法共用的固定代理规则，不是此选点网络学得的控制。','',
        '另做了48组静态包络采样：世界竖直盒24组通过；假设底盘贴合局部拟合地面后，前哨三个点的36组朝向均通过，基地外围base_b的12组仍与坡沿相交。包络本身也是近似，不据此断言实车必然碰撞；但base_b不能获得实车可用认证。该诊断没有回写本轮冻结训练候选。详见同级几何目录footprint_audit.json；视线通过不能代替底盘净空或路径验证。','',
        '## 新留出结果','',
        f"训练前登记{len(seeds['test'])}个未见RNG身份，普通/压力逐局配对；排除旧最终集及冒烟身份。所有算法和种子完整报告。下表先对每个场景平均三训练种子的差值，再按场景bootstrap；这不是一个已部署的三模型集成。",'',
        '| 条件 | 算法 | 等权分差 [95% CI] | 敌基地摧毁率差 pp | 限制结束时间差 s |','|---|---|---:|---:|---:|']
    for condition,c in final['conditions'].items():
        for kind,d in c['aggregates'].items():
            o=d['balanced_objective'];lo,hi=o['ci95']
            lines.append(f"| {condition} | {kind} | {o['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}] | {100*d['enemy_base_zero']['delta']:+.2f} | {d['restricted_end_s']['delta']:+.2f} |")
    lines+=['','敌基地摧毁率定义：420秒内敌基地归零且己基地仍存活；不是官方赛事胜率。限制结束时间未摧毁统一记420秒，避免只挑成功局计算。', '',
        '冻结选择：'+', '.join(f"{x['seed']}→{x['kind']}@{x['step']}" for x in frozen['members'])+'。','',
        f"整体准入：{'通过离线门槛，仍需部署验收' if final['admitted'] else '未通过，保留BT，全部新权重仅影子使用'}。门槛要求普通与压力等权分CI下限>0、敌基地摧毁率代价≤2pp、时间代价≤10s、无错误门禁派发，并要求各选择种子无等权分均值回退且满足代价。",'',
        '## 真实改选与完成','',
        '| 条件/冻结成员 | 与同观测BT不同的新目标 | 到点 | 完成结构/支援/回补 | 目标分布 |','|---|---:|---:|---:|---|']
    for condition in audits:
        for m in frozen['members']:
            key=f"{m['kind']}_{m['seed']}";a=audits[condition][key]
            lines.append(f"| {condition}/{key} | {a['different_from_same_observation_bt']} | {a['network_different_arrivals']} | {a['network_different_task_completions']} | {a['network_different_target_histogram']} |")
    lines+=['','目标ID：1/2/3前哨外围，4侧翼，5队友支援，6守点，7基地补给，8敌基地外围。逐次提议/实际目标均写入final/*_proposals.jsonl.gz和*_targets.jsonl.gz，包含帧、BT建议、门禁、延迟来源、到达、完成和到点前撤销。summary.json另含切换次数、截止期损失、掉流恢复、回补及第一开局/前哨后动作。不能将到点计作任务完成。','',
        '## 部署与未验证项','',
        '全部15份选择权重已导出纯NumPy，MLP、GRU、因果DT均有Torch对照；numpy_export/verification.json记录误差、argmax差异和工作站batch1时延。不是NUC整链路测试。新增NumPy影子适配器复用公开缓存编码与几何特征，核对来源绑定、候选版本和时间戳，拒绝重复/逆序时刻；GRU/DT要求2秒tick，DT必须提供上一步因果接收奖励。缺来源、坐标或语义绑定时不输出可用建议；无论绑定如何，此适配器都没有派发权。原有19维Tempo接口不能直接加载新23维权重。','',
        '路线仍为既有0.4m圆盘静态决策栅格的ETA执行代理；此次没有启动PointLIO/Nav2/MPPI或真实MuJoCo接触。候选遮挡是原图三维静态证据，与导航闭环和实车证据分别报告。随机风险/请求/漏检/断流/执行延迟仍是抽象环境，不是独立对手实体博弈；未证明实车速推、真实支援、三维动态交战或比赛胜率。','',
        '未接攻击、瞄准、锁定、速度或实车小陀螺接口。IQL/DT为本地独立离散实现；借鉴SentryWeave的NumPy部署与数据划分思路，没有装载其连续位移权重。参考：', '',
        '- [SentryWeave 固定版本](https://github.com/yelle233/SentryWeave/tree/820ab0716d780ffa923aa35ccd21dee98e671970)',
        '- [IQL 官方实现](https://github.com/ikostrikov/implicit_q_learning)',
        '- [Decision Transformer 官方实现](https://github.com/kzl/decision-transformer)', '',
        '## 复现','',
        '在仓库根目录，所有输出使用新目录，逐阶段运行；evaluate会核对冻结源码、权重、数据与身份哈希，拒绝重复最终评估。','',
        '```bash',
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''",
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.prepare_uc_selector_geometry --out runs/uc_selector_geometry_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.uc_selector_experiment register --geometry runs/uc_selector_geometry_NEW/geometry.json --out runs/uc_selector_comparison_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.uc_selector_experiment collect --out runs/uc_selector_comparison_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.uc_selector_experiment train --out runs/uc_selector_comparison_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.evaluate_uc_selector_memory_ablation register --trained runs/uc_selector_comparison_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.evaluate_uc_selector_faults register --trained runs/uc_selector_comparison_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.run_uc_selector_final --trained runs/uc_selector_comparison_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m pytest -q tests/test_uc_selector_comparison.py tests/test_uc_selector_numpy.py',
        '```','',
        '审计：'+json.dumps(checks,ensure_ascii=False)+'。全部原始结果留在本目录，未据最终结果重选模型。']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    insert=lines.index('## 部署与未验证项')
    memory_lines=['## 冻结记忆消融','',
        '训练前登记比较保留历史与每帧清空历史的冻结权重。DT保留同一因果回报预算和绝对时刻。下表为历史开启减去清空后的等权分差；未用于模型选择。区间跨零不能证明记忆收益。','',
        '| 条件 | 模型 | 历史收益 [95% CI] |','|---|---|---:|']
    for condition,models in memory['conditions'].items():
        for model,value in models.items():
            d=value['history_on_minus_reset']['balanced_objective'];lo,hi=d['ci95']
            memory_lines.append(f"| {condition} | {model} | {d['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    lines[insert:insert]=memory_lines+['']
    insert=lines.index('## 部署与未验证项')
    fault_lines=['## 预登记事件故障','',
        '取前128个新身份，固定60–80秒支援请求后撤销、90–112秒基地外围路线不可用、120–140秒整包断流及200秒100HP的人工健康冲击。未用于调参；逐帧事件另存faults/*.jsonl.gz。撤销/不可达只按事件时实际受影响的在途或待执行目标统计，未暴露事件不能算成功。','',
        '| 冻结成员 | 支援撤销后清除/受影响 | 路线关闭后清除/受影响 | 断流错误派发 | 低血回补选择/冲击局 |','|---|---:|---:|---:|---:|']
    for m in frozen['members']:
        key=f"{m['kind']}_{m['seed']}";a=faults['policies'][key]['audit']
        fault_lines.append(f"| {key} | {a['request_cleared_next_tick']}/{a['request_active_at_revoke']} | {a['base_cleared_next_tick']}/{a['base_active_at_block']} | {a['stale_new_goals']} | {a['recovery_selected_at_shock']}/{a['health_shock_exposed']} |")
    lines[insert:insert]=fault_lines+['','上述合法性恢复主要是BT职责，不能把清除已失效目标算成网络独立学得的规则。恢复后的合法候选评分仍由冻结网络推理。','']
    insert=lines.index('## 三维候选')
    budget_lines=['| 算法 | 推理模型参数 | 每种子预算 |','|---|---:|---|']
    budgets=dict(bc=f"BC {settings['bc_batches']}批×{settings['batch_size']}",
        iql=f"BC暖启动＋IQL {settings['iql_batches']}批×{settings['batch_size']}",
        dt=f"{settings['dt_batches']}批×{settings['dt_batch_size']}条×{settings['context']}帧",
        ppo=f"BC暖启动＋{settings['ppo_rounds']}轮×{settings['ppo_lanes']}局×210帧",
        ppo_gru=f"GRU BC {settings['gru_bc_batches']}批＋{settings['ppo_rounds']}轮×{settings['ppo_lanes']}局×210帧")
    for kind in settings['algorithms']:
        meta=json.loads((root/'models'/f"{kind}_{settings['model_seeds'][0]}.json").read_text())
        budget_lines.append(f"| {kind} | {meta['parameters']} | {budgets[kind]} |")
    lines[insert:insert]=budget_lines+['','PPO每轮最多3个epoch，触及KL门槛提前停止；这是固定预算比较，不是算法理论上限或收敛证明。IQL训练时另有双Q/V，推理只导出actor。','']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    if not all(checks.values()):raise ValueError('Delivery audit failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trained',type=Path,required=True)
    report(p.parse_args().trained)
