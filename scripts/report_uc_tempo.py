"""Summarize actual frozen tempo evidence, deployment parity and remaining gaps."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from rl_bt.inspection_grouped_dataset import sha256
from scripts.prepare_uc_mission_course import write_json


def ci(row):return f"{row['mean']:+.4f} [{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}]"


def report(prepared,trained,evaluated,exported,tdt,reactions,out,changes=None):
    out.mkdir(parents=True,exist_ok=False)
    result=json.loads((evaluated/'summary.json').read_text())
    export=json.loads((exported/'contract.json').read_text());historical=json.loads((prepared/'historical_use.json').read_text())
    reserved=json.loads((tdt/'summary.json').read_text());probe=json.loads((reactions/'summary.json').read_text())
    trainreg=json.loads((trained/'registration.json').read_text())
    runs={str(seed):json.loads((trained/f'{seed}_training.json').read_text()) for seed in trainreg['seeds']}
    lines=['# UC等权目标、速推与部署适配：冻结结果','',
        '本报告只覆盖固定UC地图上的合成任务课程。网络、BT使用相同候选和接收流；动作后位置和HP会分叉，另逐帧重算同观测BT。',
        '控制度与基地血量差按相同归一化权重训练，同时奖励基地终结和提前结束；官方超时判胜未修改。','',
        '| 条件 | 策略 | 敌基地终结 | 己基地归零 | 基地HP差 | 控制度差（代理） | 归一化等权分 | 限制终结时间s | 实际结束s | 切换/局 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for condition,items in result['report'].items():
        for stage in ['legacy_bt','bt','bc','final','selected']:
            s=items[stage]['summary']
            lines.append(f"| {condition} | {stage} | {s['enemy_base_zero']:.2%} | {s['own_base_zero']:.2%} | "
                f"{s['base_difference']:.1f} | {s['control_difference']:.2f} | {s['balanced_objective']:.4f} | "
                f"{s['restricted_end_s']:.2f} | {s['end_s']:.2f} | {s['switches']:.2f} |")
    lines+=['','限制终结时间对未摧毁敌基地的对局记420秒，避免只平均成功局掩盖大量拖满。实际结束也包含己方基地丢失，不能据此称速推成功。',
        '新旧课程的基地开放假设不同，本表只在同一新课程比较，不与第158篇终结率作直接提升对比。','',
        '| 条件：开发选定网络−BT | 等权分及95%区间 | 基地HP差 | 控制度差 | 敌基地终结 | 限制终结时间（负数较好） |',
        '|---|---:|---:|---:|---:|---:|']
    for condition,items in result['report'].items():
        d=items['selected']['paired_vs_bt']
        lines.append('| '+condition+' | '+' | '.join(ci(d[k]) for k in
            ['balanced_objective','base_difference','control_difference','enemy_base_zero','restricted_end_s'])+' |')
    lines+=['','旧BT参考的补充同局配对（仅描述比较，不事后修改已登记门槛）：',
        '', '| 条件：网络−旧BT | 等权分 | 敌基地终结 | 基地HP差 | 控制度差 |',
        '|---|---:|---:|---:|---:|']
    for condition,items in result['report'].items():
        if 'paired_vs_legacy_bt' in items['selected']:
            d=items['selected']['paired_vs_legacy_bt']
            lines.append('| '+condition+' | '+' | '.join(ci(d[k]) for k in
                ['balanced_objective','enemy_base_zero','base_difference','control_difference'])+' |')
    lines+=['','按新RNG场景身份配对bootstrap，先平均三个模型种子；共享同一地图和代理作用，未做多重比较校正。'
        '新RNG身份不等于新物理地图，也不能排除对既有课程家族的开发适配。',
        '预注册代理门槛：`'+json.dumps(result['acceptance'],ensure_ascii=False)+'`。'
        '当前是否通过：'+str(result['proxy_gate_passed'])+'。无论代理门槛结果，实车派发保持关闭。','',
        '当前网络仍未稳定胜过BT：普通条件等权分区间跨零、控制度下降，旧BT参考终结率也高于网络。'
        '压力条件相对新BT有局部正区间，但不能替代普通组与较强BT的失败结论。网络己方基地丢失也有增加，'
        '不把缩短终结时间当作无代价改善。',
        '## 网络是否在临场换任务','',
        '选点已由神经网络在BT合法候选内推理，而非规则分数回放。更换记录保存本帧网络logits、观测、mask、旧新任务、'
        '同帧BT、实际执行采用的提议时间、强制回补标记；延迟执行采用旧提议时，不将其伪装成本帧新动作。',
        '固定观察对照探针：`'+json.dumps({k:v['comparisons'] for k,v in probe['models'].items()},ensure_ascii=False)+'`。'
        '它是合成同观测扰动诊断，不能证明真实对手识别或全局战术优势。BT也会对事件响应。','',
        '低血仍由BT锁存回补；恢复后重新放开当前合法任务。缺失、封路、终局等硬mask不归功于网络。'
        '模拟小陀螺只有二值意图，没有速度、瞄准、开火、真实锁定或控制器输出。','',
        '## 训练和数据','',
        '正式本轮训练：`'+json.dumps({k:dict(bc_rows=v['bc_generated_rows'],ppo_steps=v['ppo_environment_steps'],
            selected_round=v['best_round']) for k,v in runs.items()},ensure_ascii=False)+'`。',
        'BC为明确的Python任务BT合成动作。PPO是在自身采样轨迹上计算GAE和clip损失；'
        '保留教师辅助项，BC、最终PPO、开发选择检查点均对照，不把模仿BT称作PPO增益。'
        '训练只用原训练身份；开发选择只用原开发前256个身份。旧3072最终身份未再读取，'
        '新3072RNG身份在本轮训练前登记并只做冻结评估。',
        f"额外档案整场划分：{len(historical['additional_train_games'])}局校准、{len(historical['additional_dev_games'])}局验证，"
        f"连同原开发50局共使用{historical['training_telemetry_rows']}行、{historical['schools']}队、"
        f"{historical['positive_hp_delta_samples']}个相邻秒掉血片段。仅校准幅值，没有历史动作标签。",
        f"TDT冻结后参考：{reserved['round_count']}局、{reserved['telemetry_rows']}行，"
        f"敌前哨首次观测归零{reserved['observed_outpost_zero_count']}局，中位时间{reserved['observed_outpost_zero_median_s']}秒。"
        '这些是旧赛季描述性时序，不能归因哨兵输出、不能作为网络真实胜率或动作监督。'
        'TDT训练行数0，2026到2027坐标未配准。',
        '两个开发中断目录保留原日志和源码：首轮critic尺度不良，次轮发现教师使用未编码的公开平滑状态。'
        '统一缩放完整奖励、修正同观测教师后重新训练；均未打开新最终场景。当前critic增加可观测候选池化，仍不读隐藏真值。','',
        '## 部署观测和导出','',
        '训练与影子接口共用同一raw编码器；来源身份、候选版本、采集／接收时间、TTL、乱序和终局锁存有测试。'
        '真实源绑定默认unverified，未绑定时没有可派发意图。只导出任务／模拟姿态actor，critic不在ONNX输出。',
        '| 模型 | ONNX对照行数 | 最大logit差 | argmax不一致 | 工作站batch32 p95毫秒 |',
        '|---|---:|---:|---:|---:|']
    for seed,item in export['artifacts'].items():
        lines.append(f"| {seed} | {item['parity_rows']} | {item['max_logit_error']:.8f} | {item['argmax_mismatches']} | "
                     f"{item['workstation_batch32_ms_p95']:.3f} |")
    lines+=['','这不是NUC时延，也不包括ROS通信、候选路径计算和Nav2执行。设备能力幅值、风险估计、'
        'ETA噪声和控制度尺度目前仍为代理，正式观测未绑定；不能声称已部署或能直接用于实车。',
        '仍未完成：标准Combat XML执行轨迹学习、完整2027阵地控制／前哨重建、双边实体随机AI、'
        '跨阶步兵／重装兑矿、真实自瞄压力、PointLIO/Nav2/MPPI闭环、NUC整链路与实车验收。',
        '详细实现、来源清单、未落实项目及复现命令见`docs/159_uc_tempo_implementation_audit.md`。']
    if result.get('finalization_recovered_from_saved_results'):
        lines+=['','汇总在所有回合保存后因NumPy布尔值序列化失败，已从原逐局结果恢复。'
            '没有重训、重跑或改权重；未落盘的原始内存计数不虚构补填。另有确定性全量改选结果审计。'
            '评估入口最初还出现重复关键字语法错误，修复后才开始执行回合；错误日志均保留。']
    if changes is not None:
        audit=json.loads((changes/'summary.json').read_text())
        totals={k:sum(e[k] for e in audit['entries'].values()) for k in
            ['changes','nonforced_changes','nonforced_arrived','structure_task_completed','support_request_completed']}
        lines+=['','## 全量改选结果审计','',
            f"六组冻结选定模型共{totals['changes']}次改选，其中{totals['nonforced_changes']}次非强制回补改选；"
            f"{totals['nonforced_arrived']}次在下一次撤销／改选前到达代理目标。结构任务归零"
            f"{totals['structure_task_completed']}次，支援请求完成{totals['support_request_completed']}次。"
            '到点与战术目标达成分开；全部原逐局结果复算一致，审计不计独立新测试。',
            f'原始逐目标结果与结束原因：`{changes}`。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'input_hashes.json',{str(p):sha256(p) for p in [prepared/'manifest.json',trained/'registration.json',
        evaluated/'summary.json',exported/'contract.json',tdt/'summary.json',reactions/'summary.json']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','evaluated','exported','tdt','reactions','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--changes',type=Path)
    a=p.parse_args();report(a.prepared,a.trained,a.evaluated,a.exported,a.tdt,a.reactions,a.out,a.changes)
