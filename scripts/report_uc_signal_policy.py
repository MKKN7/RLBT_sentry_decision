"""Audit frozen signal-policy outcomes, feature ablations and NumPy exports."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_signal_learning import SignalEnv, SignalPolicy
from rl_bt.uc_selector_numpy import NumpySelector
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_signal_policy import load, verify_frozen
from scripts.uc_selector_experiment import digest, paired


def read_rows(path):
    with gzip.open(path, 'rt') as f: return [json.loads(row) for row in f]


def report(root):
    frozen = verify_frozen(root)
    settings, course, travel, _ = load(root)
    final = json.loads((root/'final/summary.json').read_text())
    data = json.loads((root/'dataset_manifest.json').read_text())
    if digest(root/'bc_submissions.npz') != data['dataset_sha256']:
        raise ValueError('Frozen dataset changed')
    export = root/'numpy_export'; export.mkdir(exist_ok=True)
    exports = {}; sensitivity = {}; events = {}
    for seed in settings['model_seeds']:
        model = SignalPolicy(); model.load_state_dict(torch.load(root/'models'/f'{seed}.pt', weights_only=True))
        weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
        np.savez_compressed(export/f'{seed}.npz', **weights)
        numpy_model = NumpySelector(weights)
        samples = read_rows(root/'final'/f'mixed_{seed}_snapshots.jsonl.gz')
        maximum = 0.; disagreements = 0; changed_attack = changed_defense = changed_radar = 0
        for row in samples:
            s = np.array([row['state']], np.float32); c = np.array([row['candidates']], np.float32)
            mask = np.array([row['mask']], bool)
            with torch.no_grad(): expected, value, _ = model(torch.as_tensor(s), torch.as_tensor(c), torch.as_tensor(mask))
            actual, actual_value, _ = numpy_model.forward(s, c, mask)
            maximum = max(maximum, float(np.abs(expected.numpy()-actual).max()), float(np.abs(value.numpy()-actual_value).max()))
            disagreements += int(expected.argmax(1)[0] != actual.argmax(1)[0])
            low, high = s.copy(), s.copy(); low[:, 38] = .5; high[:, 38] = 1.
            a = numpy_model.forward(low, c, mask)[0].argmax(1); b = numpy_model.forward(high, c, mask)[0].argmax(1)
            changed_attack += int(a[0] != b[0])
            low, high = s.copy(), s.copy(); low[:, 36] = 0.; high[:, 36] = .5
            a = numpy_model.forward(low, c, mask)[0].argmax(1); b = numpy_model.forward(high, c, mask)[0].argmax(1)
            changed_defense += int(a[0] != b[0])
            masked_s, masked_c = s.copy(), c.copy(); masked_s[:, 41:51] = 0; masked_c[:, :, 27:] = 0
            changed_radar += int(actual.argmax(1)[0] != numpy_model.forward(masked_s, masked_c, mask)[0].argmax(1)[0])
        if not samples: raise ValueError('No free received observations for export verification')
        row = samples[0]; s = np.array([row['state']], np.float32); c = np.array([row['candidates']], np.float32); mask = np.array([row['mask']], bool)
        latency = []
        for _ in range(300):
            start = time.perf_counter(); numpy_model.forward(s, c, mask); latency.append((time.perf_counter()-start)*1000)
        exports[str(seed)] = dict(max_abs_error=maximum, argmax_disagreements=disagreements,
            samples=len(samples), p95_ms=float(np.quantile(latency, .95)),
            export_sha256=digest(export/f'{seed}.npz'), weight_sha256=digest(root/'models'/f'{seed}.pt'),
            parameters=sum(p.numel() for p in model.parameters()))
        sensitivity[str(seed)] = dict(samples=len(samples), attack_argmax_changes=changed_attack,
            defense_argmax_changes=changed_defense, radar_mask_argmax_changes=changed_radar,
            interpretation='frozen same-observation perturbations only; no executed payoff or supervisory label')
        events[str(seed)] = {}
        for condition in ('mixed', 'stress'):
            rows = read_rows(root/'final'/f'{condition}_{seed}_targets.jsonl.gz')
            groups = {}
            for name, goals in [('front', (1, 2, 3)), ('base', (8,)), ('support', (5,)), ('supply', (7,))]:
                subset = [r for r in rows if r['new'] in goals]
                groups[name] = dict(goals=len(subset), arrived=sum(r['arrived'] for r in subset),
                    completed=sum(r['completed'] and r['arrived'] and r['arrival_s'] <= r['completion_s'] for r in subset),
                    different_from_bt_on_issue=sum(r['different_from_bt_on_issue'] and not r['forced'] for r in subset),
                    bt_cancelled=sum(r.get('bt_cancelled', False) for r in subset))
            events[str(seed)][condition] = groups
    passed = all(v['max_abs_error'] < 1e-4 and v['argmax_disagreements'] == 0 for v in exports.values())
    write_json(export/'verification.json', dict(passed=passed, models=exports, deployment='shadow_only',
        inference_source_sha256=digest('rl_bt/uc_selector_numpy.py'), measurement='workstation batch1 CPU forward; not NUC/ROS/Nav2'))
    if not passed: raise ValueError('NumPy export mismatch')
    env = SignalEnv([131], travel, course, settings); env.observe()
    fixture = {f'raw__{k}': np.asarray(v) for k, v in env.raw_observation.items() if k != 'signals'}
    fixture.update({f'signal__{k}': np.asarray(v) for k, v in env.signals.items()})
    np.savez_compressed(export/'received_fixture.npz', **fixture)
    ablations = {}; rng = np.random.default_rng(97523)
    for condition in ('mixed', 'stress'):
        ablations[condition] = {}
        for mode in ('no_own_buff', 'no_radar', 'sticky'):
            full = []; limited = []
            for seed in settings['model_seeds']:
                with np.load(root/'final'/f'ablation_{condition}_{seed}_full.npz') as f: full.append(f['balanced_objective'])
                with np.load(root/'final'/f'ablation_{condition}_{seed}_{mode}.npz') as f: limited.append(f['balanced_objective'])
            ablations[condition][mode] = paired(np.mean(full, 0), np.mean(limited, 0), rng)
    check = dict(registered_sources_unchanged=all(digest(p) == h for p, h in json.loads((root/'registration.json').read_text())['sources'].items()),
        frozen_sources_unchanged=all(digest(p) == h for p, h in frozen['sources'].items()),
        frozen_weights_unchanged=all(digest(root/p) == h for p, h in frozen['weights'].items()),
        no_closed_gate_dispatch=all(m['audit']['closed_gate_dispatch'] == m['audit']['mask_errors'] == 0
            for c in final['conditions'].values() for m in c['models'].values()), numpy_parity=passed)
    write_json(root/'delivery_audit.json', dict(checks=check, events=events, sensitivity=sensitivity,
        ablations=ablations, real_recording_alignment=False, new_field_source_contract='not defined by team; see docs/166_uc_signal_deployment_contract.md',
        reporter_source_sha256=digest(__file__), counterfactual_diagnostics_used_for_training=False))
    lines = ['# UC buff／分源MLP暖启动续训与冻结对照', '',
        '本轮从旧三份前压MLP追加输入后续训，旧权重保留；训练不使用真实动作标签、TDT留出或本轮最终身份。', '',
        '网络55维状态、9×33维候选，新增自身buff、雷达状态与位置／敌buff有效位及年龄、4个关键来源年龄。共享编码器和独立采样队列；仍是2秒任务代理，不是现场完整协议频率、Nav2或实车交战。', '',
        f"数据：{data['episodes']}个训练身份，{data['live_submissions']}条未终局合成提交，{data['free_decisions']}个自由选择；每种子1000批BC、100×64×210=1,344,000个PPO步，三种子共4,032,000步，包含强制／终局填充。", '',
        '新增输入权重以0初始化，旧参数保留，测试验证续训前函数与旧34/27模型一致。开发集选择后冻结；新最终身份384个，每条件同一身份、来源计划、BT候选和执行代理逐局配对。三训练种子先逐身份平均再bootstrap。', '',
        '自身有效攻击百分比改变抽象结构进度，防御／易伤和已收到的敌攻击buff对应的真实模拟状态改变承压；同类不叠加、已报值不重复乘双倍。回血只在己方指定补给点确认后发生。冷却、敌防御／易伤、经济等尚无完整实际对抗效果，不能因报文字段存在就称已全部利用。', '',
        'BT根据未知／过高自身buff承压否决前压并清除旧目标；这部分改选不计为网络学会。来源过期关闭新派发，独立导航回执可取消失效目标，低血回补覆盖普通决策时序。7个队友／对手规则式任务AI仍独立随机化。', '',
        '奖励仍用接收观测的等权基地／控制度潜势，另含前哨、终局、提前结束、轻量换点成本及原前压塑形。没有按换点次数或单纯前沿停留奖励。', '',
        '| 条件 | 新−BT等权分 [95% CI] | 新−旧MLP | 敌基地摧毁率差pp | 限制结束时间差s |',
        '|---|---:|---:|---:|---:|']
    for name, value in final['conditions'].items():
        p = value['paired_average']; d = p['balanced_objective']; low, high = d['ci95']
        lines.append(f"| {name} | {d['delta']:+.5f} [{low:+.5f},{high:+.5f}] | {value['versus_previous']['balanced_objective']['delta']:+.5f} | {p['enemy_base_zero']['delta']*100:+.2f} | {p['restricted_end_s']['delta']:+.2f} |")
    lines += ['', f"登记收益门槛：{'通过' if final['admitted'] else '未通过，保留BT'}。这只针对mixed/stress收益与代价及全组门禁；其他故障／风格分层完整报告，不据主门槛推断所有场景稳定改善。", '',
        '敌基地摧毁率指420秒内敌基地归零且己基地存活，不是官方比赛胜率；未摧毁时限制结束时间记420秒。本轮环境已改变，不能把旧环境的收益直接相减。', '',
        '## 输入及外围执行消融', '',
        '前128个新最终身份，冻结权重重跑完整轨迹；所有模式保留同一buff规则和来源门禁。遮去输入不是关闭真实buff效果，也不重新训练。sticky是在派发后锁当前前哨点，直到该点失效；buff门禁清除时可释放锁。', '',
        '| 条件 | 完整−去自身buff | 完整−去雷达 | 完整−锁点 |', '|---|---:|---:|---:|']
    for condition, values in ablations.items():
        formatted = []
        for mode in ('no_own_buff', 'no_radar', 'sticky'):
            p = values[mode]; low, high = p['ci95']; formatted.append(f"{p['delta']:+.5f} [{low:+.5f},{high:+.5f}]")
        lines.append('| '+condition+' | '+' | '.join(formatted)+' |')
    lines += ['', '区间跨零不支持独立收益。输入遮蔽可能带来分布变化，须结合对BT和旧模型的完整轨迹对照；不能把同帧敏感性或非零权重当作收益证据。', '',
        '## 实际目标事件', '', '| 条件/种子 | 前哨目标/到达/完成 | 基地目标/到达/完成 | 支援完成 | 前哨内换点 |', '|---|---:|---:|---:|---:|']
    for condition in ('mixed', 'stress'):
        for seed in settings['model_seeds']:
            v = events[str(seed)][condition]; a = final['conditions'][condition]['models'][str(seed)]['audit']
            triplet = lambda name: '/'.join(str(v[name][k]) for k in ('goals', 'arrived', 'completed'))
            lines.append(f"| {condition}/{seed} | {triplet('front')} | {triplet('base')} | {v['support']['completed']} | {a['front_to_other_front']} |")
    lines += ['', '完成要求已记录到达时间不晚于完成时间；结构由队友完成也可能影响任务结束，不是物理攻击归因。逐帧提议、实际接受来源时间、同帧／原提议BT差异和BT撤销分别保存在final的targets／proposals压缩JSONL。', '',
        '## 部署与证据边界', '',
        '桌面协议PDF与项目存档SHA一致，但雷达到哨兵格式尚未确定。真实来源／时钟／坐标、XML BT候选绑定、风险和队友覆盖在线算法、capability、控制度归一化及ETA仍未完成部署验收。合同与逐字段缺口见docs/166_uc_signal_deployment_contract.md。当前模型只能影子验证，不保证实车观测全部对齐。', '',
        'NumPy导出与Torch在冻结接收快照比较；verification.json记录误差与CPU前向时延，不是NUC整链路。训练位置是模拟地图上的采样坐标，部署0x0A01有厘米量化；共享编码不代表原始采样、误差和信息分布已完全一致。', '',
        '来源模拟具有独立丢包／延迟、TTL和重锁周期；2秒采样会将亚tick到达聚合到下一个决策帧，尚无完整推理队列／导航接受／执行结果返回模型。基地护甲、重建、正式控制度与经济仍未构成完整2027裁判仿真；移动风险为平面影响核，不是动态3D遮挡。', '',
        '没有更新实际火控、瞄准、锁定、速度或小陀螺；受击姿态规则与回补成功属于BT。历史94队HP幅度校准仅继承，真实动作标签0、TDT训练0。', '',
        '## 复现', '', '```bash', "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''",
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_signal_policy register --out runs/uc_signal_policy_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_signal_policy train --out runs/uc_signal_policy_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_signal_policy evaluate --out runs/uc_signal_policy_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.report_uc_signal_policy --trained runs/uc_signal_policy_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m pytest -q tests/test_uc_signal_policy.py', '```', '',
        '所有输出使用新目录，最终评估拒绝覆盖。可用prepare、train --only-seed及freeze分开运行三种子；数据准备后才启动各独立训练进程，freeze须全部完成固定预算。']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(audit=check, ablations=ablations, exports=exports)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trained', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(2); report(args.trained)
