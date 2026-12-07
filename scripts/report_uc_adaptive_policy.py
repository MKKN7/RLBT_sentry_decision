"""Report preregistered results, execution events and Torch/NumPy parity."""
import argparse
import gzip
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_selector_numpy import NumpySelector
from rl_bt.uc_signal_learning import SignalPolicy
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_adaptive_policy import load, read, verify
from scripts.uc_selector_experiment import digest


def records(path):
    with gzip.open(path, 'rt') as f:
        return [__import__('json').loads(row) for row in f]


def report(root):
    frozen = verify(root); settings, _, _, _ = load(root)
    summary = read(root/'final/summary.json')
    exports, event_counts, training = {}, {}, {}
    export = root/'numpy_export'; export.mkdir(exist_ok=True)
    for variant in settings['variants']:
        for seed in settings['model_seeds']:
            prefix = f'{variant}_{seed}'; model = SignalPolicy()
            model.load_state_dict(torch.load(root/'models'/f'{prefix}.pt', weights_only=True))
            weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
            np.savez_compressed(export/f'{prefix}.npz', **weights)
            numpy_model = NumpySelector(weights)
            snapshots = records(root/'final'/f'mixed_{variant}_{seed}_snapshots.jsonl.gz')
            maximum, disagreements, timings = 0., 0, []
            for row in snapshots:
                s = np.array([row['state']], np.float32); c = np.array([row['candidates']], np.float32)
                m = np.array([row['mask']], bool)
                if variant == 'core':
                    s[:, 34:] = 0; c[:, :, 27:] = 0
                with torch.no_grad():
                    expected, value, _ = model(*[torch.as_tensor(x) for x in (s, c, m)])
                actual, actual_value, _ = numpy_model.forward(s, c, m)
                maximum = max(maximum, float(np.abs(expected.numpy()-actual).max()),
                              float(np.abs(value.numpy()-actual_value).max()))
                disagreements += int(expected.argmax(1)[0] != actual.argmax(1)[0])
            if not snapshots:
                raise ValueError('No frozen observation snapshots')
            for _ in range(200):
                start = time.perf_counter(); numpy_model.forward(s, c, m)
                timings.append((time.perf_counter()-start)*1000)
            exports[prefix] = dict(max_abs_error=maximum, argmax_disagreements=disagreements,
                samples=len(snapshots), p95_ms=float(np.quantile(timings, .95)),
                export_sha256=digest(export/f'{prefix}.npz'), weight_sha256=digest(root/'models'/f'{prefix}.pt'),
                parameters=sum(p.numel() for p in model.parameters()), input_mode=variant)
            logs = read(root/'models'/f'{prefix}_training.json')
            training[prefix] = dict(rounds=len(logs), live_submissions=sum(x['submitted_frames'] for x in logs),
                free_decisions=sum(x['free_decisions'] for x in logs), padded_steps=sum(x['padded_steps'] for x in logs),
                unique_identities=int(len(np.unique(np.load(root/'models'/f'{prefix}_identities.npz')['batches']))))
    for condition in settings['conditions']:
        event_counts[condition] = {}
        for name in ['bt']+[f'{v}_{s}' for v in settings['variants'] for s in settings['model_seeds']]:
            rows = records(root/'final'/f'{condition}_{name}_events.jsonl.gz')
            groups = {}
            for task, allowed in [('front', [1, 2, 3]), ('base', [8]), ('support', [5]), ('supply', [7])]:
                selected = [r for r in rows if r['new'] in allowed]
                groups[task] = dict(goals=len(selected), arrived=sum(r['arrived'] for r in selected),
                    completed=sum(r['completed'] for r in selected),
                    free_different_from_bt=sum(r['free_on_issue'] and r['different_from_bt_on_issue'] for r in selected),
                    bt_cancelled=sum(r['bt_cancelled'] for r in selected))
            direct = [r for r in rows if r['direct_front_switch']]
            groups['direct_front_switches'] = dict(count=len(direct), arrived=sum(r['arrived'] for r in direct),
                completed=sum(r['completed'] for r in direct))
            event_counts[condition][name] = groups
    passed = all(x['max_abs_error'] < 1e-4 and x['argmax_disagreements'] == 0 for x in exports.values())
    write_json(export/'verification.json', dict(passed=passed, models=exports, deployment='shadow_only',
        measurement='workstation batch1 CPU forward; not NUC or ROS/Nav2 end to end'))
    write_json(root/'delivery_audit.json', dict(training=training, events=event_counts,
        numpy_parity=passed, frozen_sha256=digest(root/'frozen_selection.json'),
        no_real_action_labels=True, no_tdt_training=True, deployment='shadow_only', bt_default=True))
    if not passed:
        raise ValueError('NumPy parity failed')
    fmt = lambda p: f"{p['delta']:+.5f} [{p['ci95'][0]:+.5f},{p['ci95'][1]:+.5f}]"
    lines = ['# UC MLP续训：协议增益语义、接收历史与外围封堵课程', '',
        '旧35,202参数MLP原架构续训，未增加参数；BT合法性、回补、姿态与恢复保留。', '',
        '0x0204/0x0A05的attack_pct按原始攻击增益解释，0为无增益；共享编码映射到100名义有效百分比。冷却仍为直接附加值。该映射修正不等于已标定全部正式buff叠加及任务作用。', '',
        '新增风险趋势只由相邻新鲜接收样本计算；重复包不更新，断流恢复重新建立基线。守方外围封堵和轮换为合成压力课程，额外0.65m局部负担核刻意区分相邻候选；该核未经真实射程/遮挡标定，不代表射击模型。未用真实自瞄锁定或TDT动作监督。', '',
        'full与core由相同三份旧权重开始，各80×64×210步PPO、相同身份日程和优化器预算。core在训练与评估均遮掉新增21状态/6候选列，BT仍读取全部字段并共享mask。它检验新增输入整体价值，不等于单独分离每个buff字段。', '',
        '奖励仍以归一化基地血量差与控制度等权为主，降低额外前压/终局塑形，不奖励换点次数。开发集按最差分层收益再按均值选权重；最终384身份与旧最终身份隔离，不回流调参。', '',
        '| 条件 | full−BT等权分 [95% CI] | full−core | full−旧冻结 | 摧毁率差pp | 限制结束时间差s |',
        '|---|---:|---:|---:|---:|---:|']
    for condition, result in summary['conditions'].items():
        p = result['versus_bt']['full']
        lines.append(f"| {condition} | {fmt(p['balanced_objective'])} | {fmt(result['full_vs_core']['balanced_objective'])} | {fmt(result['full_vs_previous']['balanced_objective'])} | {p['enemy_base_zero']['delta']*100:+.2f} | {p['restricted_end_s']['delta']:+.2f} |")
    lines += ['', f"预登记全主分层收益门槛：{'通过' if summary['research_gate_passed'] else '未通过'}；始终保持BT默认、shadow_only。摧毁率不是正式胜率，未完成时限制结束时间计420秒。", '',
        '## 完整执行消融', '',
        '| 条件 | full−sticky | full−no_trend | full−no_own_buff | full−no_radar |', '|---|---:|---:|---:|---:|']
    for condition, values in summary['ablations'].items():
        lines.append('| '+condition+' | '+' | '.join(fmt(values[m]['balanced_objective'])
            for m in ['sticky', 'no_trend', 'no_own_buff', 'no_radar'])+' |')
    lines += ['', 'sticky只锁住已接受的前哨外围点，原点失效后可重选；不改变BT门禁。其余为冻结输入遮蔽，可能造成分布变化。真正等预算输入控制是上表core。', '',
        '## 实际直接外围换点', '', '| 条件/种子 | 换点/到达/完成前哨任务 |', '|---|---:|']
    for condition in ['mixed', 'stress', 'perimeter_shift', 'opponent_guard']:
        for seed in settings['model_seeds']:
            v = event_counts[condition][f'full_{seed}']['direct_front_switches']
            lines.append(f"| {condition}/{seed} | {v['count']}/{v['arrived']}/{v['completed']} |")
    lines += ['', 'BT取消目标后的重新派发不计为直接外围换点。到达后任务完成也可能由队友贡献；不是射击归因。逐帧改选、原提交时间、实际采用、同帧BT和完成回执保存在final的压缩events/proposals文件。', '',
        '## 部署与数据限制', '',
        '旧94队HP幅度校准和现有匿名地图/静态路线表继续复用；没有新增历史真实动作标签，也没有训练TDT留出。全部新增样本为合成执行轨迹。真实转发格式仍未确定，16项来源/执行绑定、capability、控制度尺度、正式基地护甲状态、风险和ETA分布仍未验收。', '',
        '原始攻击增益到模型输入的转换与接收风险趋势已在NumPy影子入口实现；不输出攻击、瞄准、速度或小陀螺命令。不能把NumPy数值一致称为NUC整链路对齐。', '',
        '## 复现', '', '```bash', "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''",
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_adaptive_policy register --out runs/uc_adaptive_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_adaptive_policy prepare --out runs/uc_adaptive_NEW',
        'for variant in full core; do',
        '  for seed in 98103 98107 98111; do',
        '    /home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_adaptive_policy train --out runs/uc_adaptive_NEW --variant "$variant" --seed "$seed"',
        '  done', 'done',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_adaptive_policy freeze --out runs/uc_adaptive_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_adaptive_policy evaluate --out runs/uc_adaptive_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.report_uc_adaptive_policy --trained runs/uc_adaptive_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m pytest -q tests/test_uc_adaptive_policy.py', '```']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print(__import__('json').dumps(dict(numpy_parity=passed, training=training,
        research_gate_passed=summary['research_gate_passed'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trained', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(2); report(args.trained)
