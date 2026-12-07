"""Register, train and evaluate the UC buff/source MLP on new frozen identities."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_pressure_learning import PressurePolicy
from rl_bt.uc_signal_learning import SignalEnv, SignalPolicy
from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import Agent, digest, paired, ppo_update, train_bc

PREVIOUS = Path('runs/uc_pressure_styles_v1_20261206')


def sources():
    previous = json.loads((PREVIOUS/'frozen_selection.json').read_text())
    extra = ['rl_bt/uc_signal_observation.py', 'rl_bt/uc_signal_learning.py', 'rl_bt/uc_signal_shadow.py',
             'rl_bt/uc_source_ledger.py', 'rl_bt/uc_radar_protocol.py', 'rl_bt/referee_protocol.py',
             'rl_bt/uc_advantage_tasks.py', 'rl_bt/uc_tempo_source_gate.py', 'rl_bt/uc_local_route_guard.py',
             'scripts/train_uc_signal_policy.py']
    return list(dict.fromkeys(list(previous['sources'])+extra))


def register(config, out):
    old = json.loads((PREVIOUS/'registration.json').read_text())
    settings = old['settings']; settings.update(json.loads(config.read_text()))
    with np.load(PREVIOUS/'identities.npz') as f:
        train, dev = f['train'], f['dev'][:settings['dev_episodes']]
    used = set(np.r_[train, dev].tolist())
    for path in Path('runs').glob('uc_*/identities.npz'):
        with np.load(path) as f:
            if 'test' in f.files: used.update(f['test'].tolist())
    rng = np.random.default_rng(settings['test_seed']); test = []
    while len(test) < settings['test_episodes']:
        identity = int(rng.integers(1 << 45, 1 << 46))
        if identity not in used: test.append(identity); used.add(identity)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/'identities.npz', train=train, dev=dev, test=np.array(test, np.int64))
    np.save(out/'travel.npy', np.load(PREVIOUS/'travel.npy'))
    previous = [PREVIOUS/'models'/f'{seed}.pt' for seed in (96303, 96307, 96311)]
    for name in sources():
        target = out/'source'/name; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(name).read_bytes())
    write_json(out/'registration.json', dict(schema='uc_signal_policy_registration_v1', time=time.time(),
        settings=settings, course=old['course'], config_sha256=digest(config),
        sources={p: digest(p) for p in sources()}, identity_sha256=digest(out/'identities.npz'),
        travel_sha256=digest(out/'travel.npy'), previous_weights={str(p): digest(p) for p in previous},
        previous_weight_order=[str(p) for p in previous], previous_registration_sha256=digest(PREVIOUS/'registration.json'),
        historical_use_sha256=old['historical_use_sha256'], real_action_labels=0, tdt_training_rows=0,
        admission='mixed/stress objective CI lower>0; per-seed means nonnegative; base-terminal drop<=2pp and restricted time<=10s; all groups zero mask/stale dispatch/bad-heal errors',
        ablations=dict(subset='first128 final identities', conditions=['mixed', 'stress'],
                       modes=['no_own_buff', 'no_radar', 'sticky'], used_for_selection=False),
        test_identity_domain=[1 << 45, 1 << 46], test_opened=False,
        source_scope='2s source sampling; sub-tick receipt timestamps and sampled TTL; no claim of full 1/10Hz wire cadence'))
    print(json.dumps(dict(stage='registered',out=str(out),final_identities=len(test))), flush=True)


def load(root):
    reg = json.loads((root/'registration.json').read_text())
    with np.load(root/'identities.npz') as f: ids = {k: f[k] for k in f.files}
    return reg['settings'], reg['course'], np.load(root/'travel.npy'), ids


class SignalAgent(Agent):
    def __init__(self, model, mode='full', *, old=False):
        super().__init__('ppo', model); self.mode, self.old = mode, old

    def choose(self, obs, bt, *, sample=False):
        s, c, m = obs
        if self.old: return super().choose((s[:, :34], c[:, :, :27], m), bt, sample=sample)
        if self.mode != 'full':
            s, c = s.copy(), c.copy()
            if self.mode == 'no_own_buff': s[:, 34:41] = 0
            elif self.mode == 'no_radar': s[:, 41:51] = 0; c[:, :, 27:] = 0
        return super().choose((s, c, m), bt, sample=sample)


def make_agent(root, seed, *, old=False, mode='full'):
    model = PressurePolicy() if old else SignalPolicy()
    path = PREVIOUS/'models'/f'{seed}.pt' if old else root/'models'/f'{seed}.pt'
    model.load_state_dict(torch.load(path, weights_only=True))
    return SignalAgent(model, mode, old=old)


def rollout(agent, ids, travel, course, settings, *, condition='mixed', preference=.85, collect=False, trace=None, sticky=False):
    env = SignalEnv(ids, travel, course, settings, condition=condition, preference=preference)
    rows = []; records = []; proposals = []; snapshots = []; active = {}; submissions = {}
    counts = Counter(); last = np.full(env.n, -1); previous_fresh = np.ones(env.n, bool)
    lock = np.zeros(env.n, int)
    for frame in range(210):
        before = env.target.copy(); old_exits = env.supply_exits.copy()
        obs = env.observe(); bt, spin = env.teacher()
        if sticky:
            s, c, m = obs; m = m.copy()
            invalid = (lock > 0) & ~m[env.ids, lock]; lock[invalid] = 0
            new = (lock == 0) & np.isin(env.target, [1, 2, 3]) & m[env.ids, env.target]
            lock[new] = env.target[new]
            for point in (1, 2, 3): m[(lock > 0) & (lock != point), point] = False
            m[~m.any(1), 0] = True
            obs = s, c, m; env.last_observation = obs
            bt = np.where(m[env.ids, bt], bt, m.argmax(1))
        s, c, mask = obs; live = ~env.done; fresh = s[:, 2].astype(bool)
        oldtarget = env.target.copy(); oldout, oldbase, oldsupport = env.outpost.copy(), env.base.copy(), env.supports.copy()
        action, logp, value = agent.choose(obs, bt, sample=collect)
        free = (mask.sum(1) > 1) & live
        counts['mask_errors'] += int((~mask[env.ids, action]).sum())
        counts['free_frames'] += int(free.sum()); counts['stale_live_frames'] += int((~fresh & live).sum())
        counts['restores'] += int((fresh & ~previous_fresh & live).sum())
        counts['buff_known_frames'] += int(((s[:, 39] > .5) & live).sum())
        counts['radar_position_frames'] += int(((s[:, 47] > .5) & live).sum())
        counts['different_from_same_frame_bt'] += int(((action != bt) & free).sum())
        for lane in np.flatnonzero(live): submissions[(lane, env.t)] = (int(action[lane]), int(bt[lane]))
        reward, newly = env.step(action, spin)
        counts['closed_gate_dispatch'] += int((env.last_changed & ~fresh).sum())
        counts['front_to_other_front'] += int((env.last_changed & np.isin(oldtarget, [1, 2, 3]) & np.isin(env.target, [1, 2, 3])).sum())
        if collect:
            rows.append(dict(s=s.copy(), c=c.copy(), mask=mask.copy(), a=action.copy(), r=reward.copy(),
                done=env.done.copy(), alive=live.copy(), free=free.copy(), logp=logp, value=value))
        if trace is not None:
            if frame in (0, 10, 20, 40, 60, 80):
                for lane in np.flatnonzero(free)[:8]:
                    snapshots.append(dict(seed=int(ids[lane]), t_s=frame*2, state=s[lane].tolist(),
                        candidates=c[lane].tolist(), mask=mask[lane].tolist()))
            for lane in np.flatnonzero(live):
                prior = active.get(lane)
                if prior is not None and before[lane] != oldtarget[lane]:
                    prior['end_s'] = frame*2; prior['bt_cancelled'] = True
                    if prior['new'] == 7 and env.supply_exits[lane] > old_exits[lane]:
                        prior['completed'] = True; prior['completion_s'] = frame*2
                    active.pop(lane, None)
                if env.last_changed[lane]:
                    if lane in active: active[lane]['end_s'] = env.t
                    issued = int(env.applied_issued[lane]); origin = submissions.get((lane, issued))
                    rec = dict(seed=int(ids[lane]), frame=frame, t_s=frame*2, issued_s=issued,
                        old=int(oldtarget[lane]), new=int(env.target[lane]),
                        proposal=int(action[lane]), bt=int(bt[lane]),
                        different_from_bt_on_issue=bool(origin and origin[0] != origin[1]),
                        forced=bool(mask[lane].sum() == 1), arrived=False, completed=False,
                        own_buff=s[lane, 34:41].tolist(), radar_known=bool(s[lane, 47] > .5))
                    records.append(rec); active[lane] = rec
                rec = active.get(lane)
                if rec is not None and env.target[lane] == rec['new']:
                    if env.remaining[lane] <= 0 and not rec['arrived']:
                        rec['arrived'] = True; rec['arrival_s'] = env.t
                    complete = ((rec['new'] in (1, 2, 3) and oldout[lane] > 0 >= env.outpost[lane])
                                or (rec['new'] == 8 and oldbase[lane] > 0 >= env.base[lane])
                                or (rec['new'] == 5 and env.supports[lane] > oldsupport[lane]))
                    if complete and rec['arrived']:
                        rec['completed'] = True; rec['completion_s'] = env.t
                if action[lane] != last[lane] or env.last_changed[lane] or fresh[lane] != previous_fresh[lane]:
                    proposals.append(dict(seed=int(ids[lane]), frame=frame, t_s=frame*2,
                        action=int(action[lane]), bt=int(bt[lane]), target=int(env.target[lane]),
                        fresh=bool(fresh[lane]), free=bool(free[lane]), mask=mask[lane].tolist(),
                        own_buff=s[lane, 34:41].tolist(), radar_position_valid=bool(s[lane, 47] > .5)))
        last = action.copy(); previous_fresh = fresh
    if trace is not None:
        for suffix, data in [('targets', records), ('proposals', proposals), ('snapshots', snapshots)]:
            with gzip.open(str(trace)+f'_{suffix}.jsonl.gz', 'wt') as f:
                for row in data: f.write(json.dumps(row)+'\n')
    batch = {k: np.stack([row[k] for row in rows]) for k in rows[0]} if rows else None
    counts['agent_style_changes'] = int(env.agents.switches.sum())
    return env.results(), batch, dict(counts)


def dev_score(factory, ids, travel, course, settings):
    result = {}
    for condition in settings['dev_conditions']:
        values, _, _ = rollout(factory(), ids, travel, course, settings, condition=condition)
        result[condition] = {k: float(np.asarray(v, float).mean()) for k, v in values.items()}
    return result


def selection_key(result, bt, settings):
    eligible = all(result[c]['enemy_base_zero']-bt[c]['enemy_base_zero'] >= -settings['allowed_terminal_drop']
        and result[c]['restricted_end_s']-bt[c]['restricted_end_s'] <= settings['allowed_extra_seconds']
        and result[c]['bad_heal'] == result[c]['gate_errors'] == 0 for c in bt)
    return [int(eligible), float(np.mean([v['balanced_objective'] for v in result.values()]))]


def prepare_training(root):
    settings, course, travel, ids = load(root); (root/'models').mkdir(exist_ok=False)
    rng = np.random.default_rng(settings['seed']); chosen = rng.choice(ids['train'], settings['bc_episodes'], replace=False)
    chunks = []
    for start in range(0, len(chosen), 128):
        _, batch, _ = rollout(Agent('bt'), chosen[start:start+128], travel, course, settings,
            condition=settings['dev_conditions'][(start//128) % len(settings['dev_conditions'])], collect=True)
        chunks.append({k: batch[k] for k in ('s', 'c', 'mask', 'a', 'alive', 'free')})
    data = {k: np.concatenate([v[k] for v in chunks], 1) for k in chunks[0]}
    np.savez_compressed(root/'bc_submissions.npz', **data, seeds=chosen)
    write_json(root/'dataset_manifest.json', dict(episodes=len(chosen), live_submissions=int(data['alive'].sum()),
        free_decisions=int(data['free'].sum()), dataset_sha256=digest(root/'bc_submissions.npz'),
        training_only=bool(np.isin(chosen, ids['train']).all()), real_action_labels=0, tdt_training_rows=0,
        source='synthetic submitted BT tasks with causal independent-source observations; not demo action labels or offline transitions'))
    bt = dev_score(lambda: Agent('bt'), ids['dev'], travel, course, settings)
    write_json(root/'development_bt.json', bt)
    print(json.dumps(dict(stage='data_ready', episodes=len(chosen), live_submissions=int(data['alive'].sum()),
                          free_decisions=int(data['free'].sum()))), flush=True)


def train_models(root, only_seed=None):
    settings, course, travel, ids = load(root)
    manifest = json.loads((root/'dataset_manifest.json').read_text())
    if digest(root/'bc_submissions.npz') != manifest['dataset_sha256']:
        raise ValueError('Training dataset changed')
    with np.load(root/'bc_submissions.npz') as f:
        tensor = {k: torch.as_tensor(f[k]) for k in ('s', 'c', 'mask', 'a', 'alive', 'free')}
    bt = json.loads((root/'development_bt.json').read_text())
    previous = json.loads((root/'registration.json').read_text())['previous_weight_order']
    selected = []
    for number, seed in enumerate(settings['model_seeds']):
        if only_seed is not None and seed != only_seed:
            continue
        if (root/'models'/f'{seed}.json').exists():
            raise FileExistsError('Refuse to overwrite an existing training seed')
        torch.manual_seed(seed); rng = np.random.default_rng(seed); model = SignalPolicy()
        model.load_pressure(torch.load(previous[number], weights_only=True))
        opt = train_bc(model, tensor, settings, rng, settings['bc_batches'])
        logs = []; batches = []; best = None; member = None
        for iteration in range(settings['ppo_rounds']+1):
            if iteration:
                identities = rng.choice(ids['train'], settings['ppo_lanes'], replace=False); batches.append(identities)
                preference = rng.choice(settings['train_preferences'], len(identities))
                condition = settings['conditions'][(iteration-1) % len(settings['conditions'])]
                _, batch, audit = rollout(SignalAgent(model), identities, travel, course, settings,
                    condition=condition, preference=preference, collect=True)
                metrics = ppo_update(model, opt, batch, settings, rng)
                logs.append(dict(round=iteration, condition=condition, loss=metrics,
                    received_return=float(batch['r'].sum(0).mean()), free_frames=audit['free_frames']))
            if iteration % settings['checkpoint_every'] == 0 or iteration == settings['ppo_rounds']:
                result = dev_score(lambda: SignalAgent(model), ids['dev'], travel, course, settings)
                key = selection_key(result, bt, settings)
                if best is None or tuple(key) > tuple(best):
                    best = key; member = dict(seed=seed, round=iteration, key=key, dev=result,
                        warmstart=previous[number], warmstart_sha256=digest(previous[number]),
                        parameters=sum(p.numel() for p in model.parameters()))
                    torch.save(model.state_dict(), root/'models'/f'{seed}.pt')
                    write_json(root/'models'/f'{seed}.json', member)
                write_json(root/'models'/f'{seed}_training.json', logs)
                print(json.dumps(dict(stage='train', seed=seed, round=iteration, key=key, selected_round=member['round'])), flush=True)
        np.savez_compressed(root/'models'/f'{seed}_identities.npz', batches=np.stack(batches))
        selected.append(member)
    if only_seed is None:
        freeze_selection(root)


def freeze_selection(root):
    settings, _, _, _ = load(root)
    if (root/'frozen_selection.json').exists():
        raise FileExistsError('Selection already frozen')
    selected = [json.loads((root/'models'/f'{seed}.json').read_text()) for seed in settings['model_seeds']]
    for seed in settings['model_seeds']:
        logs = json.loads((root/'models'/f'{seed}_training.json').read_text())
        if len(logs) != settings['ppo_rounds']:
            raise ValueError('A training seed has not completed its fixed budget')
    write_json(root/'frozen_selection.json', dict(members=selected, selection='development only; eligibility then mean equal base/control objective',
        weights={str(p.relative_to(root)): digest(p) for p in (root/'models').glob('*.pt')},
        sources={p: digest(p) for p in sources()}, registration_sha256=digest(root/'registration.json'),
        identities_sha256=digest(root/'identities.npz'), travel_sha256=digest(root/'travel.npy'), test_opened=False))


def verify_frozen(root):
    frozen = json.loads((root/'frozen_selection.json').read_text())
    for p, h in frozen['sources'].items():
        if digest(p) != h: raise ValueError('Frozen source changed: '+p)
    for p, h in frozen['weights'].items():
        if digest(root/p) != h: raise ValueError('Frozen weight changed')
    for field, name in [('registration_sha256', 'registration.json'), ('identities_sha256', 'identities.npz'), ('travel_sha256', 'travel.npy')]:
        if digest(root/name) != frozen[field]: raise ValueError('Frozen registration/input changed')
    return frozen


def evaluate(root):
    frozen = verify_frozen(root); settings, course, travel, ids = load(root)
    out = root/'final'; out.mkdir(exist_ok=False)
    write_json(out/'started.json', dict(time=time.time(), frozen_sha256=digest(root/'frozen_selection.json')))
    rng = np.random.default_rng(97519); report = {}
    endpoints = ['balanced_objective', 'base_difference', 'control_difference', 'enemy_base_zero', 'restricted_end_s',
        'forward_fraction', 'switches', 'deadline_losses', 'supports', 'self_dead', 'bad_heal', 'gate_errors']
    for condition in settings['conditions']:
        bt, _, bta = rollout(Agent('bt'), ids['test'], travel, course, settings, condition=condition)
        np.savez_compressed(out/f'{condition}_bt.npz', **bt)
        new_values = []; old_values = []; models = {}
        for seed in settings['model_seeds']:
            value, _, audit = rollout(make_agent(root, seed), ids['test'], travel, course, settings,
                condition=condition, trace=out/f'{condition}_{seed}')
            np.savez_compressed(out/f'{condition}_{seed}.npz', **value); new_values.append(value)
            models[str(seed)] = dict(paired={k: paired(value[k], bt[k], rng) for k in endpoints}, audit=audit,
                                     means={k: float(np.asarray(v, float).mean()) for k, v in value.items()})
        for seed in (96303, 96307, 96311):
            value, _, _ = rollout(make_agent(root, seed, old=True), ids['test'], travel, course, settings, condition=condition)
            np.savez_compressed(out/f'{condition}_previous_{seed}.npz', **value); old_values.append(value)
        avg = {k: paired(np.mean([v[k] for v in new_values], 0), bt[k], rng) for k in endpoints}
        old = {k: paired(np.mean([v[k] for v in new_values], 0), np.mean([v[k] for v in old_values], 0), rng) for k in endpoints}
        report[condition] = dict(bt={k: float(np.asarray(v, float).mean()) for k, v in bt.items()}, bt_audit=bta,
                                 models=models, paired_average=avg, versus_previous=old)
        print(json.dumps(dict(stage='final', condition=condition, objective=avg['balanced_objective'])), flush=True)
    ablations = {}
    for condition in ('mixed', 'stress'):
        ablations[condition] = {}
        for seed in settings['model_seeds']:
            subset = ids['test'][:128]; baseline = None; scores = {}
            for mode in ('full', 'no_own_buff', 'no_radar', 'sticky'):
                value, _, audit = rollout(make_agent(root, seed, mode=mode if mode != 'sticky' else 'full'),
                    subset, travel, course, settings, condition=condition, sticky=mode == 'sticky')
                np.savez_compressed(out/f'ablation_{condition}_{seed}_{mode}.npz', **value)
                if mode == 'full': baseline = value
                else: scores[mode] = {k: paired(baseline[k], value[k], rng) for k in endpoints}
                if audit['mask_errors'] or audit['closed_gate_dispatch']: raise ValueError('Ablation gate violation')
            ablations[condition][str(seed)] = scores
    admitted = all(report[c]['paired_average']['balanced_objective']['ci95'][0] > 0
        and report[c]['paired_average']['enemy_base_zero']['delta'] >= -.02
        and report[c]['paired_average']['restricted_end_s']['delta'] <= 10 for c in ('mixed', 'stress'))
    admitted &= all(m['paired']['balanced_objective']['delta'] >= 0 for c in ('mixed', 'stress') for m in report[c]['models'].values())
    admitted &= all(m['audit']['mask_errors'] == m['audit']['closed_gate_dispatch'] == 0
                     and m['means']['bad_heal'] == 0 for c in report.values() for m in c['models'].values())
    write_json(out/'summary.json', dict(conditions=report, ablations=ablations, admitted=admitted,
        deployment='shadow_only', final_identities=len(ids['test']), weights_reselected=False,
        evidence='station ETA and abstract HP accounting; no real combat/Nav2/robot evidence'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['register', 'prepare', 'train', 'freeze', 'evaluate'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/uc_signal_policy_v1.json'))
    parser.add_argument('--only-seed', type=int)
    args = parser.parse_args(); torch.set_num_threads(2)
    if args.stage == 'register': register(args.config, args.out)
    elif args.stage == 'prepare': prepare_training(args.out)
    elif args.stage == 'train':
        if args.only_seed is None:
            prepare_training(args.out)
        elif args.only_seed not in load(args.out)[0]['model_seeds']:
            parser.error('only-seed must name a registered training seed')
        train_models(args.out, args.only_seed)
    elif args.stage == 'freeze': freeze_selection(args.out)
    else: evaluate(args.out)
