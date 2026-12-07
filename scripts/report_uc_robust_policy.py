"""Frozen objective/fault results, action attribution and NumPy parity."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_selector_numpy import NumpySelector
from rl_bt.uc_signal_learning import SignalPolicy
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_robust_policy import load, read, verify
from scripts.uc_selector_experiment import digest


def records(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(row) for row in f]


def report(root):
    verify(root); settings, _, _, _ = load(root)
    summary = read(root/'final/summary.json')
    export = root/'numpy_export'; export.mkdir(exist_ok=True)
    exports, training, events = {}, {}, {}
    for variant in settings['variants']:
        for seed in settings['model_seeds']:
            name = f'{variant}_{seed}'; model = SignalPolicy()
            model.load_state_dict(torch.load(root/'models'/f'{name}.pt', weights_only=True))
            weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
            np.savez_compressed(export/f'{name}.npz', **weights); numpy_model = NumpySelector(weights)
            snapshots = records(root/'final'/f'mixed_{variant}_{seed}_snapshots.jsonl.gz')
            maximum, disagreement = 0., 0
            for row in snapshots:
                s = np.array([row['state']], np.float32); c = np.array([row['candidates']], np.float32)
                mask = np.array([row['mask']], bool)
                with torch.no_grad():
                    expected, value, _ = model(*[torch.as_tensor(v) for v in (s, c, mask)])
                actual, av, _ = numpy_model.forward(s, c, mask)
                maximum = max(maximum, float(np.abs(expected.numpy()-actual).max()), float(np.abs(value.numpy()-av).max()))
                disagreement += int(expected.argmax(1)[0] != actual.argmax(1)[0])
            if not snapshots:
                raise ValueError('No frozen inference snapshots')
            timings = []
            for _ in range(200):
                start = time.perf_counter(); numpy_model.forward(s, c, mask)
                timings.append((time.perf_counter()-start)*1000)
            exports[name] = dict(max_abs_error=maximum, argmax_disagreements=disagreement,
                samples=len(snapshots), p95_ms=float(np.quantile(timings, .95)),
                export_sha256=digest(export/f'{name}.npz'), weight_sha256=digest(root/'models'/f'{name}.pt'))
            logs = read(root/'models'/f'{name}_training.json')
            training[name] = dict(rounds=len(logs), live_submissions=sum(x['submitted_frames'] for x in logs),
                free_decisions=sum(x['free_decisions'] for x in logs), padded_steps=sum(x['padded_steps'] for x in logs))
    for condition in settings['conditions']:
        events[condition] = {}
        for name in ['bt']+[f'{v}_{s}' for v in settings['variants'] for s in settings['model_seeds']]:
            rows = records(root/'final'/f'{condition}_{name}_events.jsonl.gz')
            direct = [r for r in rows if r['direct_front_switch']]
            different = [r for r in direct if r['free_on_issue'] and r['different_from_bt_on_issue']]
            metric = lambda values: dict(count=len(values), arrived=sum(r['arrived'] for r in values),
                completed=sum(r['completed'] for r in values), bt_cancelled=sum(r['bt_cancelled'] for r in values))
            groups = {task: metric([r for r in rows if r['new'] in allowed]) for task, allowed in
                      [('front', [1, 2, 3]), ('base', [8]), ('support', [5]), ('supply', [7])]}
            groups.update(direct_front=metric(direct), direct_front_different_from_bt=metric(different))
            events[condition][name] = groups
    parity = all(x['max_abs_error'] < 1e-4 and x['argmax_disagreements'] == 0 for x in exports.values())
    write_json(export/'verification.json', dict(passed=parity, models=exports, deployment='shadow_only',
        measurement='workstation batch1 CPU; not NUC/ROS/Nav2 end-to-end'))
    write_json(root/'delivery_audit.json', dict(training=training, events=events, numpy_parity=parity,
        no_real_action_labels=True, no_tdt_training=True, bt_default=True, real_recording_alignment=False,
        frozen_sha256=digest(root/'frozen_selection.json'), deployment='shadow_only'))
    if not parity:
        raise ValueError('NumPy parity failed')
    fmt = lambda p: f"{p['delta']:+.5f} [{p['ci95'][0]:+.5f},{p['ci95'][1]:+.5f}]"
    lines = ['# UC PPO回报对齐与来源鲁棒性冻结评估', '',
        '原35,202参数MLP从上一轮98103/98107/98111接续，输入仍55/33。两种回报合同各3种子、同训练身份/偏好日程和采样预算；终局结算及gamma有意不同。所有策略共用BT候选、回补、姿态和意图过期拒绝。', '',
        'aligned使用gamma=1和接收潜势差，终局校正最后未收到的模拟结算，并只附加轻量摧毁/时间偏好及切换/死亡成本。总回报可与最终等权指标逐局核对。模拟终局真值只作reward，不进入actor。legacy_return保留旧塑形与gamma=.997。', '',
        '每成员100×64×210=1,344,000采样步，共8,064,000，包含强制帧和终局填充；实际未终局提交/自由动作见delivery_audit.json。无新增BC、真实动作或TDT训练标签。', '',
        '真实收到位置增加厘米量化及偏差/噪声；导航故障注入ETA估计突增、临时不可达与6秒接受延迟；成段主源断流、重锁与超龄送达分开处理。combined_fault是未参与训练的组合故障。0.65m外围负担与4.2m广域核仍为未经实测标定的合成课程。', '',
        '| 条件 | aligned−BT等权分 [95% CI] | aligned−旧回报对照 | aligned−旧冻结网络 | 摧毁率差pp | 限制结束时间差s |',
        '|---|---:|---:|---:|---:|---:|']
    for condition, group in summary['conditions'].items():
        p = group['versus_bt']['aligned']
        lines.append(f"| {condition} | {fmt(p['balanced_objective'])} | {fmt(group['aligned_vs_control']['balanced_objective'])} | {fmt(group['aligned_vs_previous']['balanced_objective'])} | {p['enemy_base_zero']['delta']*100:+.2f} | {p['restricted_end_s']['delta']:+.2f} |")
    lines += ['', f"登记收益门槛：{'通过' if summary['research_gate_passed'] else '未通过'}。所有权重保持shadow_only，BT仍为默认。摧毁率为代理终局指标，不是官方胜率；未完成时限制结束时间记420秒。", '',
        '三种子先逐身份平均再bootstrap，不是三倍独立比赛。场景/外生计划/候选规则相同，动作改变后后续观测和mask可不同；同帧BT建议另记录在proposals。', '',
        '## 完整执行消融', '', '| 条件 | aligned−sticky | aligned−no_trend | aligned−no_own_buff | aligned−no_radar |',
        '|---|---:|---:|---:|---:|']
    for condition, group in summary['ablations'].items():
        lines.append('| '+condition+' | '+' | '.join(fmt(group[m]['balanced_objective']) for m in
            ['sticky', 'no_trend', 'no_own_buff', 'no_radar'])+' |')
    lines += ['', '输入遮蔽可能造成分布变化；sticky保留全部BT门禁，点失效后解锁。不得以有改选代替正收益证据。', '',
        '## 实际换点与执行', '', '| 条件/模型 | 直接外围改选/到达/完成 | 其中不同于原提议BT/到达/完成 |', '|---|---:|---:|']
    for condition in ['mixed', 'opponent_guard', 'perimeter_shift', 'combined_fault']:
        for seed in settings['model_seeds']:
            v = events[condition][f'aligned_{seed}']
            triplet = lambda k: '/'.join(str(v[k][x]) for x in ['count', 'arrived', 'completed'])
            lines.append(f"| {condition}/{seed} | {triplet('direct_front')} | {triplet('direct_front_different_from_bt')} |")
    lines += ['', 'BT撤销后重派发不算直接外围改选。完成可能包含队友贡献，不是攻击归因。新BT意图TTL守卫拒绝已超龄待执行建议；6秒延迟可能因此无法派发，需要真实Nav2接受/取消ack进一步验收。', '',
        '## 部署与复现', '',
        '新RobustShadow绑定BT候选版本并保留来源/会话/坐标/有效位门禁；validate_intent是只读验收函数，检查执行时TTL、序号和候选合法性，不负责真实发布。16项真实绑定、采样年龄、地图变换、风险/ETA和NUC整链路仍未验收。没有接入攻击、锁定、速度或小陀螺控制。', '',
        '```bash', "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''",
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_robust_policy register --out runs/uc_robust_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_robust_policy prepare --out runs/uc_robust_NEW',
        'for variant in aligned legacy_return; do', '  for seed in 98803 98807 98811; do',
        '    /home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_robust_policy train --out runs/uc_robust_NEW --variant "$variant" --seed "$seed"',
        '  done', 'done',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_robust_policy freeze --out runs/uc_robust_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.train_uc_robust_policy evaluate --out runs/uc_robust_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.report_uc_robust_policy --trained runs/uc_robust_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m scripts.verify_uc_robust_delivery --trained runs/uc_robust_NEW',
        '/home/kellen/anaconda3/envs/robot/bin/python -m pytest -q tests/test_uc_robust_policy.py', '```']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(numpy_parity=parity, training=training, research_gate=summary['research_gate_passed'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trained', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(2); report(args.trained)
