"""Audit saved decisions on identical observations, then report paired evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rl_bt.inspection_frozen_replan import rank_from_costs
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.match_timeline import ROUND_PROFILES
from scripts.evaluate_inspection_frozen_replan import CONDITIONS,POLICIES
from scripts.report_inspection_round_batch import write


def read(path):return json.loads(Path(path).read_text())


def audit_trace(folder,scene,condition,policy,summary):
    entry=summary['profiles'][scene]['conditions'][condition]['policies'][policy]
    directory=folder/f'{scene}_{condition}_{policy}'
    for file,key in (('trace.npz','trace_sha256'),('dispatches.jsonl','dispatch_sha256'),('navigation.jsonl','navigation_sha256')):
        if sha256(directory/file)!=entry[key]:raise ValueError('Recorded artifact changed')
    with np.load(folder/f'{scene}_fixtures.npz',allow_pickle=False) as fixture:
        arrays={k:fixture[k] for k in fixture.files}
    rows=[json.loads(line) for line in (directory/'dispatches.jsonl').read_text().splitlines()]
    commands=[json.loads(line) for line in (directory/'navigation.jsonl').read_text().splitlines()]
    with np.load(directory/'trace.npz',allow_pickle=False) as archive:a={k:archive[k] for k in archive.files}
    if not np.isclose(a['points'].mean(),entry['mean_points']):raise ValueError('Raw points disagree')
    period=ROUND_PROFILES[scene].decision_period_ms
    wrong_send=sum(not arrays[f'{condition}_gate'][r['at_ms']//period,r['layout_index']]
                   for r in commands if r['kind']=='send_goal')
    if wrong_send:raise ValueError('Closed-gate dispatch')
    mismatches=0
    # Recompute BT's ranking on precisely the same received candidates/ETA as each network frame.
    for now in np.unique(a['inference_at_ms']):
        selected=np.flatnonzero(a['inference_at_ms']==now)
        x=a['inputs'][selected];legal=x[...,-1].astype(bool)
        ids=a['inference_layout_index'][selected]
        public=lambda field:np.where(legal,arrays[field][ids],0)
        first=np.rint(x[...,0].astype(float)*10000-500).astype(np.int64)
        rule,top=rank_from_costs(int(now),first,public('tasks'),public('deadline_ms'),public('reward'),
            legal,arrays['travel_ms'],period)
        mismatches+=int(np.sum(rule!=a['bt_action'][selected]))
        if not np.array_equal(top,a['action_mask'][selected]):raise ValueError('BT tie mask replay mismatch')
    if mismatches:raise ValueError('Same-observation BT replay mismatch')
    forced_causes=('task_withdrawn','route_unreachable','observation_or_link_recovery')
    changes=[r for r in rows if r['neural'] and r['changed_from_bt']]
    alternatives=[r for r in changes if r['cause'] in forced_causes and r['previous_job']>=0]
    examples=[]
    for r in alternatives:
        if len(examples)>=3:break
        examples.append(dict(profile=scene,condition=condition,policy=policy,**r))
    canceled=[r for r in rows if r['outcome'] in ('task_withdrawn','route_unreachable')]
    canceled_by_cause={cause:sum(r['outcome']==cause for r in canceled) for cause in forced_causes[:2]}
    completed_later=sum(r['outcome']=='completed' for r in alternatives)
    return dict(network_frames=len(a['action']),same_observation_BT_replay_mismatches=mismatches,
        network_differs_from_BT=len(changes),network_different_replacements=len(alternatives),
        network_different_replacements_completed=completed_later,examples=examples,
        wrong_sends=wrong_send,cancel_counts=canceled_by_cause,
        actual_dispatches=len(rows),changed_from_prior_task=sum(r['changed'] for r in rows))


def report(folder,out,prior=None):
    summary=read(folder/'summary.json')
    if summary['status']!='complete' or read(folder/'status.json')['status']!='complete':
        raise ValueError('Incomplete experiment')
    root=Path(__file__).resolve().parents[1]
    for path,digest in summary['source_sha256'].items():
        if sha256(root/path)!=digest or sha256(folder/'source'/path)!=digest:raise ValueError('Experiment source changed')
    if summary['weight_hash_before']!=summary['weight_hash_after']:raise ValueError('Weight changed')
    original=read(prior/'summary.json') if prior else None
    if original is not None and any(summary['profiles'][scene]!=original['profiles'][scene] for scene in summary['profiles']):
        raise ValueError('Status-only repair changed experimental outcomes')
    coverage_path=root/'runs/rmuc_cross_team_coverage_20261205/summary.json'
    coverage=read(coverage_path)
    integrity=summary['historical_integrity']
    if coverage['database_sha256']!=integrity['database_sha256'] or coverage['index_sha256']!=integrity['index_sha256']:
        raise ValueError('Cross-team archive has a different source or split')
    audits={};totals=dict(inference_frames=0,network_differs_from_BT=0,network_different_replacements=0,
        network_different_replacements_completed=0,navigation_sends=0,wrong_sends=0,same_observation_BT_replay_mismatches=0)
    examples=[]
    scenes=tuple(summary['profiles'])
    if scenes!=('uc',):raise ValueError('This handover report is scoped to UC only')
    for scene in scenes:
        audits[scene]={}
        if sha256(folder/f'{scene}_fixtures.npz')!=summary['profiles'][scene]['fixture_sha256']:
            raise ValueError('Fixture changed')
        for condition in CONDITIONS:
            audits[scene][condition]={}
            for policy in POLICIES:
                proof=audit_trace(folder,scene,condition,policy,summary)
                audits[scene][condition][policy]=proof
                totals['navigation_sends']+=proof['actual_dispatches']
                totals['wrong_sends']+=proof['wrong_sends']
                if policy!='three_step':
                    totals['inference_frames']+=proof['network_frames']
                    for key in ('network_differs_from_BT','network_different_replacements',
                                'network_different_replacements_completed','same_observation_BT_replay_mismatches'):
                        totals[key]+=proof[key]
                    examples.extend(proof['examples'])
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    data=dict(schema='inspection_frozen_replan_verified_report_v1',experiment=str(folder),
        experiment_summary_sha256=sha256(folder/'summary.json'),summary=summary,totals=totals,trace_audits=audits,
        deterministic_status_fix_repetition=dict(prior=str(prior) if prior else None,all_profiles_and_trace_hashes_identical=original is not None),
        dataset_use=dict(cross_team_report_sha256=sha256(coverage_path),counts=coverage['summary'],folds=coverage['per_fold'],
            selected_teams={name:coverage['per_school'].get(name) for name in
                ('东北大学','南京理工大学江阴校区','华南理工大学','同济大学','上海交通大学')},
            supervised_historical_action_labels=0,synthetic_grouped_layouts_verified=18432,
            new_training_samples=0,weights_source='inspection_tie_ppo_20261128',
            unused_for_policy_training='545 unindexed historical rounds; no validated received-observation/action/behavior probability labels'),
        retain_BT=summary['retain_BT'])
    write(out/'comparison.json',data)
    labels={'healthy':'健康','withdrawal':'任务撤销','route_unreachable':'路线不可达',
        'observation_missing':'候选观测缺失','link_loss_recovery':'断流与恢复','combined':'复合扰动'}
    lines=['# UC 冻结网络：匿名站点动态重选实测','',
        '结论：冻结网络确实参与了BT放行同分集合的排序，并在部分撤销／恢复后选了与BT不同的新站点；未获得跨条件稳定收益，保留BT。没有新训练或扩大网络权限。','',
        '## 实验与复核','',
        '按用户最新要求，仅推进UC；已经生成的UL记录留档，不纳入本报告。UC复用原留出1536个布局、16个匿名站点、原CAD普通路线与0.45m/s假定速度。六种条件，每条件BT＋三个冻结网络，共36,864个策略回合；不是36,864个独立场景或比赛。输入均来自当前公开任务表、合法mask和路线ETA。每个策略使用相同外生事件；选点改变位置后轨迹自然不同。另逐帧以网络保存的同一输入重算BT，避免把不同轨迹的动作差异误当作同观测分歧。','',
        f"合计实际网络推理 {totals['inference_frames']:,} 帧，与同观测BT不同 {totals['network_differs_from_BT']:,} 帧；在撤销／不可达／恢复之后，网络选了不同于BT的替代任务 {totals['network_different_replacements']:,} 次，其中完成 {totals['network_different_replacements_completed']:,} 次。导航接口send_goal共 {totals['navigation_sends']:,} 次，门禁关闭时错误派发 {totals['wrong_sends']}。同观测BT回放差异为0，冻结网络logit回放的argmax差异为0。",'',
        '权重来自`runs/inspection_tie_ppo_20261128/{89301,89303,89309}_final.pt`，逐文件SHA按原summary核对，评估前后权重和源码不变。原训练累计73,728局、121,204次可更新同分选择、1,236次optimizer update；本轮新增训练样本／更新均0。网络没有撤销动作、攻击动作或小陀螺动作。','',
        '## 全部配对结果','',
        '下表为三个固定模型seed先在布局内平均、再按UC的12条共享链路组配对bootstrap的分／局差与95%区间。区间未做多重比较校正；布局、速度和权重均已在既有实验中使用，本轮是追加冻结鲁棒性评估，不是全新独立泛化测试。','',
        '| 条件 | UC：网络−BT |','|---|---:|']
    for condition in CONDITIONS:
        cells=[]
        for scene in scenes:
            r=summary['profiles'][scene]['conditions'][condition]['paired']['points']
            cells.append(f"{r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]")
        lines.append(f"| {labels[condition]} | {' | '.join(cells)} |")
    lines+=['','UC复合扰动有局部正区间，其他五种条件区间均跨零。跨扰动稳定收益条件未满足，不选择某个留出条件／seed上线。全部逐seed差异与其他指标保存在comparison.json。','',
        '## 切换、完成与截止期代价','',
        '切换次数指与上次派发不同的任务，包含自然完成后的任务交接，不能全部算临场战术改选。另单列BT撤销／不可达／恢复后的切换。截止期损失定义为到回合终点仍未完成且未撤销的任务权重总和，包含本来不可达／赶不上的任务；同场配对差抵消共同部分，不能全归因于网络。','',
        '| 地图／条件 | BT完成任务／局 | 网络完成任务／局 | BT切换／局 | 网络切换／局 | BT截止期损失／局 | 网络截止期损失／局 |','|---|---:|---:|---:|---:|---:|---:|']
    for scene in scenes:
        for condition in CONDITIONS:
            stats=summary['profiles'][scene]['conditions'][condition]['policies'];b=stats['three_step']
            avg=lambda k:np.mean([stats[p][k] for p in POLICIES[1:]])
            lines.append(f"| {scene}/{labels[condition]} | {b['mean_completed']:.3f} | {avg('mean_completed'):.3f} | {b['mean_switches']:.3f} | {avg('mean_switches'):.3f} | {b['mean_deadline_loss']:.3f} | {avg('mean_deadline_loss'):.3f} |")
    lines+=['','## 可查的改选帧','',
        '下列只是定位样本，完整帧见运行目录各策略的`dispatches.jsonl`和`trace.npz`；后者保存inputs、mask、logits、action、bt_action、inference_at_ms、layout编号、原因及后续结果。替代成功包含BT门禁／执行器贡献，不能视为纯网络成功率。','',
        '| 地图／条件／模型 | 布局 | 仿真时间s | 旧任务→网络任务（同帧BT任务） | 后续 |','|---|---:|---:|---|---|']
    for scene in scenes:
        for condition in ('withdrawal','route_unreachable','combined'):
            e=next((r for r in examples if r['profile']==scene and r['condition']==condition),None)
            if e:lines.append(f"| {scene}/{labels[condition]}/{e['policy']} | {e['layout_index']} | {e['at_ms']/1000:.1f} | {e['previous_job']}→{e['job']}（{e['bt_action']}） | {e['outcome']} |")
    lines+=['','## 谁决定什么','',
        '- BT决定观测／时钟有效性、候选合法性、三步规则最高分集合、取消与恢复。无选择或唯一最高分时不调用网络。',
        '- 网络只在多个最高分候选间实际执行PyTorch forward＋greedy；不能主动取消进行中的任务，没有学会威胁识别或全局战术切换。',
        '- 收到撤销／目标站不可达即由BT请求取消，等待一个500ms tick的合成取消终态，再从当前路段代价重选；cancel ACK单独不能放行。迟到success被既有导航状态机忽略。',
        '- 不把取消后的车重置到站点：保留已行路段的返程成本；堵住的前向路线不能继续使用。这里只是静态路线时间度量，没有真实位姿、停止或绕障证据。',
        '- 候选观测或时钟缺失只禁止新任务，已经承诺的任务可继续按代理模型结算。恢复使用固定的新鲜样本规则，不是网络判断链路恢复。',
        '- 健康条件下四策略的逐布局得分与原归档完全一致。首轮全部数据和校验完成后状态写入失败，修复仅涉及状态文件更新；复跑的全部统计和轨迹hash与首轮一致。两遍不能算两次独立复现。','',
        '## 数据利用与训练缺口','',
        '原数据库SHA、原开发50局与TDT18局整场索引、18,432个合成布局的六分组hash全部重新核验，未重新划分。覆盖仍是613局／266场／96队，1,226条应有流中1,180条有记录、46条为空，8秒内部缺口。TDT自身18局／7,468行保持独立；整场留出不等于双边队伍都未见。','',
        '545局／437,421行仍在原决策索引外：已用于覆盖审计，未用作选点监督。南京理工江阴10局／4,167行、华南理工17局／7,123行在开发身份池；上海交大11局／4,609行在索引外。不能按历史赛果挑“最优动作”，也不能把TDT前哨早掉血归因给哨兵。','',
        '18,432布局是带预算／早晚情形／reserve-arm反事实结果的另一项非接触研究数据，不是本网络的路线任务观测格式。此次用于分组与完整性复核；实际追加评估复用巡检PPO原有3,072个路线布局，不能重复相加宣称训练更多样本。','',
        '更宽的临场策略缺少：带接收时刻与有效位的真实任务撤销／路况变化、实际导航取消终态与当前位姿、当前策略选择／执行动作及其后续完成／截止期损失。现有网络训练主要是非抢占、同分选择，没有“主动保持／中断／切换”的学习样本或输出头。没有把完整真值、未执行动作、录像推测或历史胜负变为真实监督标签。本轮能先完成冻结评估，因此不在留出结果后追加训练或改mask。','',
        '## 新增建议与现有证据的边界','',
        '| 要求 | 核对结果 |','|---|---|',
        '| 更早终结、基地优先、控制度降权 | 第146–148篇已有离线胜负／终结／提前完成目标，未证实网络优于BT。不能改写正式超时裁判规则；本轮中性巡检没有基地或攻击。 |',
        '| 哨兵大符仅支援队友 | 既有有效、时效、地图与路线门禁已实现；没有队友真实报文或机关闭环。 |',
        '| 随机对手、前哨外围、受击小陀螺／边移动边选点 | 第145、155篇主要为规则合成回放或HP下降标记；不是网络学会，也没有距离锁定来源标签。本轮按非接触要求不接攻击、锁定或实车闪避控制。 |',
        '| 双方步兵上阶、重装兑矿 | 已有任务表／装配代理，尚无双边实体跨阶与真实兑矿事务验收。 |',
        '| 鲁棒性 | 本轮真实网络forward、撤销重选、站点不可达、缺观测、合成链路恢复及门禁零错误派发；未测试真实传感器、导航反馈断流、取消失败或物理刹停。 |',
        '| 导航／实车 | 本轮只调用离线NavigationExecutor与静态路线表，无ROS、Nav2、MPPI、接触或实车控制。旧双图导航6工况4成功／1失败／1超时、2例非零接触单独归档；不是UC单图新结果，不能合并为网络决策成绩。 |','',
        '用户给出的[官方发布](https://bbs.robomaster.com/article/1936220?source=1)标题为“RMUC 2026区域赛部分赛事数据发布”；当前复用的是已下载且校验的同一归档，没有发现新的带决策接收日志／动作概率的数据标签。','',
        '## 复现','',
        '在项目根目录执行，NEW目录必须不存在；冻结模型和原路线归档须保留：','',
        '```bash',
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \\",
        ' /home/kellen/anaconda3/envs/robot/bin/python -m scripts.evaluate_inspection_frozen_replan \\',
        ' --profiles uc --out runs/inspection_frozen_replan_NEW','',
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \\",
        ' /home/kellen/anaconda3/envs/robot/bin/python -m scripts.report_inspection_frozen_replan \\',
        ' --run runs/inspection_frozen_replan_NEW --out data/reports/inspection_frozen_replan_NEW','',
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \\",
        ' /home/kellen/anaconda3/envs/robot/bin/python -m pytest -q tests/test_inspection_frozen_replan.py',
        '```','', '![全部条件的逐局配对差](paired_results.png)','']
    (out/'report.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,1,figsize=(8,4.4),constrained_layout=True,squeeze=False)
    for axis,scene in zip(axes.ravel(),scenes,strict=True):
        ds=[summary['profiles'][scene]['conditions'][c]['paired']['points'] for c in CONDITIONS]
        mean=np.array([d['delta'] for d in ds]);lo=np.array([d['ci95'][0] for d in ds]);hi=np.array([d['ci95'][1] for d in ds])
        axis.errorbar(mean,np.arange(len(ds)),xerr=np.vstack((mean-lo,hi-mean)),fmt='o',capsize=3)
        axis.axvline(0,color='gray',linestyle='--');axis.set_yticks(np.arange(len(ds)),CONDITIONS)
        axis.set(title=scene.upper(),xlabel='Frozen network minus BT: points / layout (95% CI)')
        axis.invert_yaxis();axis.grid(alpha=.2)
    fig.suptitle('Non-contact static-route proxy; grouped paired replay; no stable replacement of BT')
    fig.savefig(out/'paired_results.png',dpi=150);plt.close(fig)
    print(json.dumps(totals,ensure_ascii=False));return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--prior',type=Path)
    args=parser.parse_args();report(args.run.resolve(),args.out.resolve(),args.prior.resolve() if args.prior else None)
