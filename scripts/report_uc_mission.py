"""Render measured UC mission evidence and sampled per-frame replan outcomes."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_mission_learning import NAMES
from scripts.prepare_uc_mission_course import write_json


def interval(value):
    return f"{value['mean']:+.3f} [{value['ci95'][0]:+.3f}, {value['ci95'][1]:+.3f}]"


def trace_events(run,out):
    events=[];totals={};recovery=[]
    for file in sorted(run.glob('*_dev_selected_trace.npz')):
        with np.load(file,allow_pickle=False) as raw:d={k:raw[k] for k in raw}
        condition=file.name.split('_')[0];model_seed=int(file.name.split('_')[1]);group=[]
        for lane,scene in enumerate(d['seeds']):
            for frame in np.flatnonzero(d['changed'][:,lane]):
                target=int(d['target'][frame,lane]);end=frame
                while end+1<len(d['target']) and d['target'][end+1,lane]==target:end+=1
                reached=np.flatnonzero(d['remaining_after'][frame:end+1,lane]<=0)
                reached_at=int((frame+reached[0]+1)*2) if len(reached) else None
                entry=dict(condition=condition,model_seed=model_seed,scenario_seed=int(scene),frame=int(frame),
                    t_s=int(frame*2),old_target=NAMES[int(d['old_target'][frame,lane])],new_target=NAMES[target],
                    shadow_bt=NAMES[int(d['shadow_bt'][frame,lane])],
                    bt_invalidated=bool(d['invalidated'][frame,lane]),
                    recovery_forced=bool(d['state'][frame,lane,13]),
                    arrived=reached_at is not None,arrived_at_s=reached_at,
                    outpost_zero_while_holding=bool((d['outpost'][frame:end+1,lane]<=0).any()) if target in [1,2,3] else None,
                    enemy_base_zero_while_holding=bool((d['base'][frame:end+1,lane]<=0).any()) if target==8 else None)
                events.append(entry);group.append(entry)
            for frame in np.flatnonzero(d['exited'][:,lane]):
                future=np.arange(frame,len(d['task']))
                valid=(d['task'][future,lane]>0)&(d['task'][future,lane]!=7)&d['state'][future,lane,2].astype(bool)
                found=future[valid];at=int(found[0]) if len(found) else None
                recovery.append(dict(condition=condition,model_seed=model_seed,scenario_seed=int(scene),
                    exit_s=int(frame*2),observed_hp=float(d['state'][frame,lane,1]*400),
                    next_choice_s=None if at is None else int(at*2),
                    next_target=None if at is None else NAMES[int(d['task'][at,lane])],
                    latency_s=None if at is None else int((at-frame)*2),
                    obsolete_front_after_zero=bool(at is not None and d['state'][at,lane,4]<=0
                                                  and d['task'][at,lane] in [1,2,3])))
        free=[e for e in group if not e['recovery_forced']]
        totals[file.name]=dict(changes=len(group),nonforced_changes=len(free),
            nonforced_changes_different_bt=sum(e['new_target']!=e['shadow_bt'] for e in free),
            nonforced_arrived=sum(e['arrived'] for e in free),forced_supply_changes=len(group)-len(free))
    if events:
        with (out/'reselection_frames.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(events[0]));w.writeheader();w.writerows(events)
    write_json(out/'recovery_frames.json',recovery)
    summary=dict(trace_episodes_per_model_condition=32,events=totals,
        recovery_exits=len(recovery),reselected=sum(e['next_choice_s'] is not None for e in recovery),
        reselected_within_6s=sum(e['latency_s'] is not None and e['latency_s']<=6 for e in recovery),
        obsolete_front_after_zero=sum(e['obsolete_front_after_zero'] for e in recovery),
        scope='sampled trace; arrival is navigation-task completion, not combat-objective completion; forced recovery excluded from autonomous counts')
    write_json(out/'trace_audit.json',summary)
    return summary


def report(prepared,trained,run,navigation,out):
    out.mkdir(parents=True,exist_ok=False)
    summary=json.loads((run/'summary.json').read_text());prep=json.loads((prepared/'manifest.json').read_text())
    nav=json.loads((navigation/'summary.json').read_text());audit=trace_events(run,out)
    counts={};all_used=[]
    for seed in json.loads((trained/'registration.json').read_text())['seeds']:
        item=json.loads((trained/f'{seed}_training.json').read_text())
        with np.load(trained/f'{seed}_train_scenarios.npz') as raw:
            used=np.unique(np.concatenate((raw['bc'],raw['ppo'].ravel())));all_used.extend(used.tolist())
        counts[str(seed)]=dict(bc_rows=item['bc_generated_rows'],ppo_steps=item['ppo_environment_steps'],
                              selected_round=item['best_round'],unique_train_scenarios=len(used))
    write_json(out/'training_counts.json',dict(by_seed=counts,unique_train_scenarios=len(set(all_used))))
    lines=['# UC 整局任务网络：训练、回补与冻结对照','',
        '当前结论：'+summary['decision']+'。以下为420秒、2秒决策步长的离线合成课程；不代表正式比赛胜率。','',
        '网络在 BT 合法 mask 内独立选择任务点和模拟姿态，已不限于旧三步规则的同分集合。'
        '低血强制回补、缺测门禁、任务撤销和终局仍归 BT。', '',
        '## 冻结配对结果','',
        '| 条件 | 策略 | 回报−BT及95%区间 | 对方基地归零 | 己方基地归零 | 对方剩余基地HP | 己方剩余基地HP | 切换/局 | 截止期损失/局 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for condition,items in summary['report'].items():
        for stage in ['bt','bc','ppo_final','dev_selected']:
            r=items[stage];s=r if stage=='bt' else r['summary']
            delta='—' if stage=='bt' else interval(r['paired_return'])
            lines.append(f"| {condition} | {stage} | {delta} | {s['enemy_base_zero']:.2%} | {s['own_base_zero']:.2%} | "
                f"{s['enemy_base_hp']:.1f} | {s['own_base_hp']:.1f} | {s['switches']:.2f} | {s['deadline_losses']:.2f} |")
    lines+=['','逐模型种子及原始逐局结果见运行目录 `summary.json` 和 `*_results.npz`。'
        '按场景身份配对bootstrap，先平均三个训练种子；区间仅针对这张固定地图及代理分布，未校正多重比较。'
        '两种扰动共享场景，不是两批独立真实比赛。','',
        '## 低血回补与决策能力','',
        '配置为最大HP 400、≤120HP锁存回补、≥280HP退出；30%/70%是工程阈值。'
        '只有己方基地内指定补给点的合成到达和4秒激活确认后，才调用既有UC回血函数。'
        '补给路被封会撤销旧普通任务并等待，不将不可达目标强制放行。'
        '恢复后清除旧任务，保留当前位置成本，再由网络选当前合法点。没有新增买血／买弹头。','',
        '| 条件/开发选定网络 | 开局2秒内选前哨外围 | 前哨归零后重选 | 受击后模拟spin | 安静低威胁时关闭 | 回补退出后重选 | 异地回血/错误门禁 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c,items in summary['report'].items():
        s=items['dev_selected']['summary']
        lines.append(f"| {c} | {s['opening_front_fraction']:.2%} | {s['post_out_reselect']:.2%} | {s['hit_spin']:.2%} | "
            f"{s['quiet_off']:.2%} | {s['recovery_reselect']:.2%} | {s['bad_heal']:.0f}/{s['gate_errors']:.0f} |")
    lines+=['',f"采样轨迹回补退出 {audit['recovery_exits']} 次，后续重选 {audit['reselected']} 次，"
        f"6秒内重选 {audit['reselected_within_6s']} 次；前哨已归零却重派旧前哨任务 {audit['obsolete_front_after_zero']} 次。",
        '这些恢复指标含BT保护贡献，不能记成网络自行学会低血回城。模拟spin是二值意图，没有输出真实姿态或速度控制。','',
        '## 实际训练与数据','',
        f"原UC分组：{prep['split_sizes']}；只复用布局身份作为RNG种子，没有搬用旧储备任务反事实标签。"
        f"本轮v3实际涉及训练身份 {len(set(all_used))} 个。开发选择只用原开发前256个固定身份；最终3072身份只做冻结评价。",
        f"逐种子训练量：`{json.dumps(counts,ensure_ascii=False)}`。"
        'BC标签来自明确的合成公开状态教师，随后PPO采样自身动作计算GAE和clip损失，并保留0.02教师辅助项。'
        'BC、最终PPO、开发选定检查点全部对照，不能将BC模仿称作RL收益。',
        f"历史开发50局、{prep['development']['rows']}行、{prep['development']['positive_adjacent_hp_deltas']}个正向相邻秒掉血片段，"
        '涉及哈工大17局、华南理工17局、南京理工江阴10局、同济6局；只用于HP压力幅值。'
        '归一化400HP后的25/50/75分位20/25/40，课程截断为20/25/30HP/s的抽样幅值，仍是工程代理。'
        '不能归因攻击来源、锁定、决策或执行动作；未读取TDT18局或545局索引外数据做训练。',
        'v1/v2均为开发迭代，未做最终测试；初次预处理API拼写和首次PPO批字段错误保留原日志。'
        'v1/v2源码快照留在各训练目录。只有v3用于本报告最终冻结比较，不把多轮开发计成独立复现。','',
        '## 奖励与验收','',
        '前哨归零进度+2、对方基地进度+6、己方基地损失−8、自身掉血−0.35，均按各自满血比例。'
        '每次切换−0.008、每步模拟spin−0.004、单个支援请求首次完成+0.08。'
        '对方基地单独归零终结+3，并按提前结束最多+2；己方基地归零−5。控制度没有代理奖励。'
        '该课程没有复刻正式超时判胜或同时归零裁判流程。',
        '最终测试前固定门槛：回报、基地终结和对方剩余基地HP均须有正向配对区间，己方基地HP不退步，'
        '各模型不出现回报倒退，并满足开局、重选、模拟姿态及门禁指标。没有按测试挑权重。',
        '验收逐项：`'+json.dumps(summary['acceptance'],ensure_ascii=False)+'`。','',
        '## 导航证据和未验证范围','',
        f"独立接口回放：新目标 {nav['goals']}，到点 {nav['arrivals']}，取消 {nav['cancels']}，"
        f"关门/非法/终局后派发 {nav['closed_gate_sends']}/{nav['illegal_sends']}/{nav['terminal_sends']}。"
        '这仅为抽样轨迹经过现有NavigationExecutor的重放；500ms取消终态是合成反馈，未反馈到训练运动时间。',
        '路线来自原UC CAD的0.4m圆盘栅格时间表，途中取消保留图成本近似；不是实时位姿，也不是普通规划器、'
        'Point-LIO/Nav2/MPPI闭环或实车停车证据。正式地图角色、双方跨阶步兵/兑矿重装、'
        '基于视觉锁定的真实对手模型、位置噪声、导航反馈断流、实际执行延迟和NUC时延均未在本课程验收。',
        '本课程随机化的是压力场、请求窗口、外部保护提示、短时站点封闭、整包缺测和断流恢复；不是完整随机AI对局。'
        '基地效果开放时间185–214秒、固定站点作用及spin的代价收益均为工程设定，不能冒称官方完整规则。',
        '网络没有GRU；时序信息来自已接收的HP下降、安静计时、当前承诺、剩余路程及当前比赛时间。'
        '本实验不足以证明长期记忆、真实对手意图推断或整场战术水平。','',
        '## 产物','',
        f'- 准备：`{prepared}`',f'- 权重和训练日志：`{trained}`',f'- 冻结配对：`{run}`',
        f'- 独立导航接口回放：`{navigation}`',
        '- 本目录 `reselection_frames.csv` 保存改选帧、旧新目标、同观测BT选择、是否到点和结构归零结果；'
        '`recovery_frames.json` 保存回补退出与后续选点时刻。',
        '- 所有场景共用外部随机事件和接收流；不同策略的自身HP/位置会因执行动作分叉，另在每个网络帧重算同观测BT。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'inputs.json',dict(prepared_manifest_sha256=sha256(prepared/'manifest.json'),
        training_registration_sha256=sha256(trained/'registration.json'),
        final_summary_sha256=sha256(run/'summary.json'),navigation_summary_sha256=sha256(navigation/'summary.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','run','navigation','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();report(a.prepared,a.trained,a.run,a.navigation,a.out)
