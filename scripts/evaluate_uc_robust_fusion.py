"""Preregistered BT idle-recovery complement; no training or hidden style gate."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_idle_fusion import arbitrate_idle
from scripts.train_uc_robust_policy import (read, load, verify, rollout, build_agent, means, ENDPOINTS)
from scripts.uc_selector_experiment import digest, paired
from scripts.prepare_uc_mission_course import write_json


class IdleFusionAgent:
    def __init__(self, agent):
        self.agent = agent; self.interventions = 0; self.calls = 0

    def choose(self, obs, bt, *, sample=False):
        if sample:
            raise ValueError('Idle fusion is evaluation-only; do not falsify PPO action log probabilities')
        action, logp, value = self.agent.choose(obs, bt)
        action, changed = arbitrate_idle(obs, action, bt)
        self.interventions += int(changed.sum()); self.calls += len(action)
        return action, logp, value


def register(root):
    if (root/'final').exists():
        raise ValueError('Must register before any final access')
    path = root/'fusion_registration.json'
    if path.exists():
        raise FileExistsError('Fusion already registered')
    settings, _, _, _ = load(root)
    write_json(path, dict(time=time.time(), registration_sha256=digest(root/'registration.json'),
        identities_sha256=digest(root/'identities.npz'),
        sources={p: digest(p) for p in ['rl_bt/uc_idle_fusion.py', __file__]},
        method='If received current=0, pending=0, fresh and neural suggestion=0, use legal BT suggestion; no other neural choice overridden',
        weight_selection='same frozen development-selected aligned weights; no selection on final or fusion results',
        conditions=settings['conditions'], test_subset='all 384 registered final identities',
        ablation='first128 mixed/stress/perimeter_shift sticky versus free for the same fusion',
        deployment='shadow_only', contribution='BT liveness contribution, not learned behavior'))


def evaluate(root):
    frozen = verify(root); registration = read(root/'fusion_registration.json')
    if registration['registration_sha256'] != digest(root/'registration.json'):
        raise ValueError('Study registration changed')
    if registration['identities_sha256'] != digest(root/'identities.npz'):
        raise ValueError('Identity registry changed')
    if any(digest(p) != h for p, h in registration['sources'].items()):
        raise ValueError('Fusion source changed')
    final = read(root/'final/summary.json'); settings, course, travel, ids = load(root)
    out = root/'fusion_final'; out.mkdir(exist_ok=False)
    write_json(out/'started.json', dict(time=time.time(), frozen_sha256=digest(root/'frozen_selection.json'),
        fusion_registration_sha256=digest(root/'fusion_registration.json')))
    rng = np.random.default_rng(98859); report = {}
    for condition in registration['conditions']:
        with np.load(root/'final'/f'{condition}_bt.npz') as f:
            bt = {k: f[k] for k in f.files}
        values, members, raw = [], {}, []
        for seed in settings['model_seeds']:
            agent = IdleFusionAgent(build_agent(root, 'aligned', seed))
            value, _, audit = rollout(agent, ids['test'], travel, course, settings,
                condition=condition, trace=out/f'{condition}_{seed}')
            np.savez_compressed(out/f'{condition}_{seed}.npz', **value); values.append(value)
            with np.load(root/'final'/f'{condition}_aligned_{seed}.npz') as f:
                raw.append({k: f[k] for k in f.files})
            members[str(seed)] = dict(means=means(value), audit=audit, bt_idle_interventions=agent.interventions,
                                      paired={k: paired(value[k], bt[k], rng) for k in ENDPOINTS})
        avg = {k: np.mean([v[k] for v in values], 0) for k in ENDPOINTS}
        report[condition] = dict(members=members,
            versus_bt={k: paired(avg[k], bt[k], rng) for k in ENDPOINTS},
            versus_unarbitrated_network={k: paired(avg[k], np.mean([v[k] for v in raw], 0), rng) for k in ENDPOINTS})
        print(json.dumps(dict(condition=condition, objective=report[condition]['versus_bt']['balanced_objective'],
            contribution=report[condition]['versus_unarbitrated_network']['balanced_objective'])), flush=True)
    ablations = {}
    for condition in ['mixed', 'stress', 'perimeter_shift']:
        groups = {'full': [], 'sticky': []}
        for seed in settings['model_seeds']:
            for mode in groups:
                result, _, _ = rollout(IdleFusionAgent(build_agent(root, 'aligned', seed)), ids['test'][:128],
                    travel, course, settings, condition=condition, sticky=mode == 'sticky')
                np.savez_compressed(out/f'ablation_{condition}_{seed}_{mode}.npz', **result)
                groups[mode].append(result)
        ablations[condition] = {k: paired(np.mean([v[k] for v in groups['full']], 0),
            np.mean([v[k] for v in groups['sticky']], 0), rng) for k in ENDPOINTS}
    safe = all(m['audit'].get('mask_errors', 0) == m['audit'].get('closed_gate_dispatch', 0) == 0
        and m['means']['bad_heal'] == m['means']['expired_intent_applies'] == 0
        for group in report.values() for m in group['members'].values())
    passed = safe and all(group['versus_bt']['balanced_objective']['ci95'][0] > 0
        and group['versus_bt']['enemy_base_zero']['delta'] >= -.02
        and group['versus_bt']['restricted_end_s']['delta'] <= 10 for group in report.values())
    write_json(out/'summary.json', dict(conditions=report, ablations=ablations,
        research_gate_passed=passed, no_gate_errors=safe, deployment='shadow_only', bt_default=True,
        weights_reselected=False, contribution='BT idle-recovery complement; no neural learning claimed for fallback'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('stage', choices=['register', 'evaluate'])
    p.add_argument('--trained', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(2)
    register(args.trained) if args.stage == 'register' else evaluate(args.trained)
