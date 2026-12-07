"""UC objective-aligned PPO continuation and frozen source-fault evaluation.

Only synthetic executed PPO trajectories are learning samples. TDT and real
demo action labels are not used. Final identities are opened after freezing.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from rl_bt.uc_robust_learning import RobustEnv, variant_settings
from rl_bt.uc_adaptive_observation import model_inputs
from rl_bt.uc_selector_benchmark import gae
from rl_bt.uc_signal_learning import SignalPolicy
from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import Agent, digest, paired

PREVIOUS = Path('runs/uc_adaptive_policy_v1_20261206')
EXTRA = ['rl_bt/uc_robust_learning.py', 'rl_bt/uc_robust_shadow.py', 'scripts/train_uc_robust_policy.py',
         'scripts/report_uc_robust_policy.py', 'scripts/verify_uc_robust_delivery.py',
         'configs/uc_robust_policy_v1.json', 'configs/uc_robust_deployment_contract_v1.json']
ENDPOINTS = ['balanced_objective', 'base_difference', 'control_difference', 'enemy_base_zero',
             'restricted_end_s', 'switches', 'deadline_losses', 'supports', 'self_dead',
             'bad_heal', 'gate_errors', 'forward_fraction', 'outpost_at', 'expired_intents', 'expired_intent_applies']


def read(path):
    return json.loads(Path(path).read_text())


def source_files():
    return list(dict.fromkeys(list(read(PREVIOUS/'frozen_selection.json')['sources'])+EXTRA))


def load(root):
    reg = read(root/'registration.json')
    with np.load(root/'identities.npz') as f:
        ids = {k: f[k].copy() for k in f.files}
    return reg['settings'], reg['course'], np.load(root/'travel.npy'), ids


def register(config, root):
    old = read(PREVIOUS/'registration.json')
    settings = dict(old['settings']); settings.update(read(config))
    with np.load(PREVIOUS/'identities.npz') as f:
        train, dev = f['train'].copy(), f['dev'][:settings['dev_episodes']].copy()
    used = set(np.r_[train, dev].tolist())
    for path in Path('runs').glob('uc_*/identities.npz'):
        with np.load(path) as f:
            if 'test' in f.files:
                used.update(f['test'].tolist())
    rng = np.random.default_rng(settings['test_seed']); final = []
    while len(final) < settings['test_episodes']:
        identity = int(rng.integers(1 << 41, 1 << 42))
        if identity not in used:
            final.append(identity); used.add(identity)
    root.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(root/'identities.npz', train=train, dev=dev, test=np.array(final, np.int64))
    np.save(root/'travel.npy', np.load(PREVIOUS/'travel.npy'))
    previous = [PREVIOUS/'models'/f'full_{seed}.pt' for seed in (98103, 98107, 98111)]
    sources = {p: digest(p) for p in source_files()}
    for name in sources:
        target = root/'source'/name; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(name).read_bytes())
    write_json(root/'registration.json', dict(schema='uc_robust_registration_v1', time=time.time(),
        settings=settings, course=old['course'], sources=sources, config_sha256=digest(config),
        identities_sha256=digest(root/'identities.npz'), travel_sha256=digest(root/'travel.npy'),
        previous_weights={str(p): digest(p) for p in previous}, previous_weight_order=[str(p) for p in previous],
        previous_frozen_sha256=digest(PREVIOUS/'frozen_selection.json'),
        historical_use_sha256=old['historical_use_sha256'], real_action_labels=0, tdt_training_rows=0,
        training_data='on-policy simulated submitted actions and executed consequences; no new BC labels',
        reward_control='aligned/legacy_return: identical initial MLP, input features, external fault schedules, training identity/preference schedule and sampling budget; reward/gamma intentionally differ',
        selection='development only: all-group safety/cost eligibility, minimum paired objective then mean objective',
        admission='all registered primary conditions mean nonnegative for each seed; group CI lower>0 and terminal drop<=2pp and time<=10s; all fault groups zero gate/bad-heal errors',
        ablations=dict(subset='first128 final identities', conditions=['mixed', 'stress', 'perimeter_shift'],
                       modes=['sticky', 'no_trend', 'no_own_buff', 'no_radar'], used_for_selection=False),
        final_identity_domain=[1 << 41, 1 << 42], final_used_for_selection=False,
        evidence='anonymous UC station/ETA proxy and source faults; combined_fault held out from training; no real combat/Nav2/robot evidence'))
    print(json.dumps(dict(stage='registered', out=str(root), final=len(final))), flush=True)


def transformed(obs, mode):
    if mode in ('full', 'core'):
        return model_inputs(obs, mode)
    s, c, m = obs; s, c = s.copy(), c.copy()
    if mode == 'no_trend':
        c[:, :, 26] = 0
    elif mode == 'no_own_buff':
        s[:, 34:41] = 0
    elif mode == 'no_radar':
        s[:, 41:51] = 0; c[:, :, 27:] = 0
    else:
        raise ValueError('Unknown observation ablation')
    return s, c, m


def rollout(agent, identities, travel, course, settings, *, condition='mixed', preference=.85,
            collect=False, trace=None, mode='full', sticky=False):
    env = RobustEnv(identities, travel, course, settings, condition=condition, preference=preference)
    rows, events, proposals, snapshots = [], [], [], []
    counts = Counter(); active = {}; submissions = {}; lock = np.zeros(env.n, int)
    last_action = np.full(env.n, -1); last_fresh = np.ones(env.n, bool)
    for frame in range(210):
        before = env.target.copy(); exits = env.supply_exits.copy()
        obs = env.observe(); bt, spin = env.teacher()
        s, c, mask = obs
        if sticky:
            mask = mask.copy()
            lock[(lock > 0) & ~mask[env.ids, lock]] = 0
            new = (lock == 0) & np.isin(env.target, [1, 2, 3]) & mask[env.ids, env.target]
            lock[new] = env.target[new]
            for point in (1, 2, 3):
                mask[(lock > 0) & (lock != point), point] = False
            mask[~mask.any(1), 0] = True
            bt = np.where(mask[env.ids, bt], bt, mask.argmax(1))
            obs = s, c, mask; env.last_observation = obs
        used = transformed(obs, mode)
        live = ~env.done; fresh = s[:, 2].astype(bool)
        old = env.target.copy(); oldout = env.outpost.copy(); oldbase = env.base.copy()
        oldsupport = env.supports.copy()
        task, logp, value = agent.choose(used, bt, sample=collect)
        free = (mask.sum(1) > 1) & live
        counts['mask_errors'] += int((~mask[env.ids, task]).sum())
        counts['free_frames'] += int(free.sum())
        counts['live_frames'] += int(live.sum())
        counts['stale_live_frames'] += int((~fresh & live).sum())
        counts['restores'] += int((fresh & ~last_fresh & live).sum())
        counts['nonzero_received_trend_frames'] += int(((np.abs(c[:, :, 26]).max(1) > 1e-5) & live).sum())
        counts['different_from_same_frame_bt'] += int(((task != bt) & free).sum())
        for lane in np.flatnonzero(live):
            submissions[(lane, env.t)] = (int(task[lane]), int(bt[lane]), bool(free[lane]))
        reward, _ = env.step(task, spin)
        counts['closed_gate_dispatch'] += int((env.last_changed & ~fresh).sum())
        front_switch = env.last_changed & np.isin(old, [1, 2, 3]) & np.isin(env.target, [1, 2, 3])
        counts['front_to_other_front'] += int(front_switch.sum())
        counts['bt_cancellations'] += int(((before != old) & live).sum())
        if collect:
            us, uc, um = used
            rows.append(dict(s=us.copy(), c=uc.copy(), mask=um.copy(), a=task.copy(), r=reward.copy(),
                done=env.done.copy(), alive=live.copy(), free=free.copy(), logp=logp, value=value))
        if trace is not None:
            if frame in (0, 10, 20, 40, 60, 80):
                for lane in np.flatnonzero(free)[:8]:
                    snapshots.append(dict(identity=int(identities[lane]), t_s=frame*2,
                        state=s[lane].tolist(), candidates=c[lane].tolist(), mask=mask[lane].tolist()))
            for lane in np.flatnonzero(live):
                prior = active.get(lane)
                if prior is not None and before[lane] != old[lane]:
                    prior.update(end_s=frame*2, bt_cancelled=True)
                    if prior['new'] == 7 and env.supply_exits[lane] > exits[lane]:
                        prior.update(completed=True, completion_s=frame*2)
                    active.pop(lane, None)
                if env.last_changed[lane]:
                    if lane in active:
                        active[lane]['end_s'] = env.t
                    issued = int(env.applied_issued[lane]); origin = submissions.get((lane, issued))
                    rec = dict(identity=int(identities[lane]), frame=frame, adopted_s=frame*2,
                        issued_s=issued, old=int(old[lane]), new=int(env.target[lane]),
                        different_from_bt_on_issue=bool(origin and origin[0] != origin[1]),
                        free_on_issue=bool(origin and origin[2]), direct_front_switch=bool(front_switch[lane]),
                        arrived=False, completed=False, bt_cancelled=False)
                    events.append(rec); active[lane] = rec
                rec = active.get(lane)
                if rec is not None and env.target[lane] == rec['new']:
                    if env.remaining[lane] <= 0 and not rec['arrived']:
                        rec.update(arrived=True, arrival_s=env.t)
                    completed = ((rec['new'] in (1, 2, 3) and oldout[lane] > 0 >= env.outpost[lane])
                        or (rec['new'] == 8 and oldbase[lane] > 0 >= env.base[lane])
                        or (rec['new'] == 5 and env.supports[lane] > oldsupport[lane]))
                    if completed and rec['arrived']:
                        rec.update(completed=True, completion_s=env.t)
                if task[lane] != last_action[lane] or env.last_changed[lane] or fresh[lane] != last_fresh[lane]:
                    proposals.append(dict(identity=int(identities[lane]), frame=frame, t_s=frame*2,
                        action=int(task[lane]), bt=int(bt[lane]), target=int(env.target[lane]),
                        fresh=bool(fresh[lane]), free=bool(free[lane]), mask=mask[lane].tolist()))
        last_action = task.copy(); last_fresh = fresh
    if trace is not None:
        for suffix, values in [('events', events), ('proposals', proposals), ('snapshots', snapshots)]:
            with gzip.open(str(trace)+f'_{suffix}.jsonl.gz', 'wt') as f:
                for row in values:
                    f.write(json.dumps(row)+'\n')
    batch = {k: np.stack([row[k] for row in rows]) for k in rows[0]} if rows else None
    counts['agent_style_changes'] = int(env.agents.switches.sum())
    return env.results(), batch, dict(counts)


def ppo_update(model, optimizer, batch, settings, rng):
    advantage, returns = gae(batch['r'], batch['value'], batch['done'], batch['alive'],
                             settings['gamma'], settings['gae_lambda'])
    free = batch['free']
    if free.any():
        advantage = (advantage-advantage[free].mean())/max(advantage[free].std(), 1e-6)
    else:
        advantage[:] = 0
    data = {k: torch.as_tensor(v).flatten(0, 1) for k, v in batch.items()}
    data['advantage'] = torch.as_tensor(advantage).flatten()
    data['returns'] = torch.as_tensor(returns).flatten()
    metrics = []
    for _ in range(settings['ppo_epochs']):
        order = rng.permutation(len(data['a']))
        for start in range(0, len(order), settings['ppo_minibatch']):
            index = order[start:start+settings['ppo_minibatch']]
            b = {k: v[index] for k, v in data.items()}
            logits, value, _ = model(b['s'], b['c'], b['mask'])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(b['a']); ratio = (logp-b['logp']).exp()
            free, alive = b['free'], b['alive']; count = free.sum().clamp(min=1)
            policy = -(torch.minimum(ratio*b['advantage'], ratio.clamp(1-settings['clip'], 1+settings['clip'])
                       *b['advantage'])*free).sum()/count
            critic = ((value-b['returns']).square()*alive).sum()/alive.sum().clamp(min=1)
            entropy = (dist.entropy()*free).sum()/count
            kl = (((ratio-1)-(logp-b['logp']))*free).sum()/count
            loss = policy+.5*critic-settings['entropy_coefficient']*entropy
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), .5); optimizer.step()
            metrics.append([float(policy), float(critic), float(entropy), float(kl)])
            if kl > settings['target_kl']:
                break
        if kl > settings['target_kl']:
            break
    result = np.mean(metrics, 0).tolist()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite PPO update')
    return result


def means(values):
    return {k: float(np.asarray(v, float).mean()) for k, v in values.items()}


def dev_score(agent, ids, travel, course, settings, mode='full'):
    return {c: means(rollout(agent(), ids, travel, course, settings, condition=c, mode=mode)[0])
            for c in settings['dev_conditions']}


def selection_key(result, bt, settings):
    differences = [result[c]['balanced_objective']-bt[c]['balanced_objective'] for c in bt]
    eligible = all(result[c]['enemy_base_zero']-bt[c]['enemy_base_zero'] >= -settings['allowed_terminal_drop']
        and result[c]['restricted_end_s']-bt[c]['restricted_end_s'] <= settings['allowed_extra_seconds']
        and result[c]['balanced_objective']-bt[c]['balanced_objective'] >= -settings['objective_tolerance']
        and result[c]['bad_heal'] == result[c]['gate_errors'] == 0 for c in bt)
    return [int(eligible), float(min(differences)), float(np.mean(differences))]


def prepare(root):
    settings, course, travel, ids = load(root)
    (root/'models').mkdir(exist_ok=False)
    result = dev_score(lambda: Agent('bt'), ids['dev'], travel, course, settings)
    write_json(root/'development_bt.json', result)
    print(json.dumps(dict(stage='prepared', dev_objectives={k: v['balanced_objective'] for k, v in result.items()})), flush=True)


def train(root, seed, variant):
    settings, course, travel, ids = load(root)
    settings = variant_settings(settings, variant)
    if seed not in settings['model_seeds'] or variant not in settings['variants']:
        raise ValueError('Unregistered seed/variant')
    prefix = f'{variant}_{seed}'; target = root/'models'/f'{prefix}.json'
    if target.exists():
        raise FileExistsError('Refuse to overwrite training member')
    number = settings['model_seeds'].index(seed)
    previous = read(root/'registration.json')['previous_weight_order'][number]
    model = SignalPolicy(); model.load_state_dict(torch.load(previous, weights_only=True))
    torch.manual_seed(seed)
    # Optimizer early KL stops must not change the paired identity/style plan.
    schedule_rng = np.random.default_rng(seed)
    update_rng = np.random.default_rng(np.random.SeedSequence([seed, 98147]))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    bt = read(root/'development_bt.json'); logs, batches = [], []; best = None
    for iteration in range(settings['ppo_rounds']+1):
        if iteration:
            identities = schedule_rng.choice(ids['train'], settings['ppo_lanes'], replace=False); batches.append(identities)
            preference = schedule_rng.choice(settings['train_preferences'], len(identities))
            condition = settings['train_conditions'][(iteration-1) % len(settings['train_conditions'])]
            _, batch, audit = rollout(Agent('ppo', model), identities, travel, course, settings,
                condition=condition, preference=preference, collect=True, mode='full')
            metrics = ppo_update(model, optimizer, batch, settings, update_rng)
            logs.append(dict(round=iteration, condition=condition, loss=metrics,
                submitted_frames=int(batch['alive'].sum()), free_decisions=int(batch['free'].sum()),
                padded_steps=int(np.prod(batch['alive'].shape)), return_mean=float(batch['r'].sum(0).mean()), audit=audit))
        if iteration % settings['checkpoint_every'] == 0 or iteration == settings['ppo_rounds']:
            result = dev_score(lambda: Agent('ppo', model), ids['dev'], travel, course, settings, 'full')
            key = selection_key(result, bt, settings)
            if best is None or tuple(key) > tuple(best):
                best = key
                member = dict(seed=seed, variant=variant, round=iteration, key=key, dev=result,
                    warmstart=previous, warmstart_sha256=digest(previous), parameters=sum(p.numel() for p in model.parameters()))
                torch.save(model.state_dict(), root/'models'/f'{prefix}.pt'); write_json(target, member)
            write_json(root/'models'/f'{prefix}_training.json', logs)
            print(json.dumps(dict(stage='train', variant=variant, seed=seed, round=iteration,
                key=key, selected_round=member['round'])), flush=True)
    np.savez_compressed(root/'models'/f'{prefix}_identities.npz', batches=np.stack(batches))


def freeze(root):
    settings, _, _, _ = load(root)
    if (root/'frozen_selection.json').exists():
        raise FileExistsError('Selection already frozen')
    members = []
    for variant in settings['variants']:
        for seed in settings['model_seeds']:
            prefix = f'{variant}_{seed}'
            logs = read(root/'models'/f'{prefix}_training.json')
            if len(logs) != settings['ppo_rounds']:
                raise ValueError('Fixed training budget incomplete')
            members.append(read(root/'models'/f'{prefix}.json'))
    registered = read(root/'registration.json')
    if any(digest(p) != h for p, h in registered['sources'].items()):
        raise ValueError('Registered source changed')
    write_json(root/'frozen_selection.json', dict(members=members, sources=registered['sources'],
        weights={str(p.relative_to(root)): digest(p) for p in (root/'models').glob('*.pt')},
        registration_sha256=digest(root/'registration.json'), identities_sha256=digest(root/'identities.npz'),
        travel_sha256=digest(root/'travel.npy'), final_opened=False, selection='development robust minimum then mean; no final reselection'))


def verify(root):
    reg, frozen = read(root/'registration.json'), read(root/'frozen_selection.json')
    for p, h in reg['sources'].items():
        if digest(p) != h:
            raise ValueError('Registered source changed: '+p)
    for p, h in frozen['weights'].items():
        if digest(root/p) != h:
            raise ValueError('Frozen weight changed')
    for p, h in reg['previous_weights'].items():
        if digest(p) != h:
            raise ValueError('Warmstart weight changed')
    for key, name in [('registration_sha256', 'registration.json'), ('identities_sha256', 'identities.npz'),
                      ('travel_sha256', 'travel.npy')]:
        if digest(root/name) != frozen[key]:
            raise ValueError('Frozen input changed')
    return frozen


def build_agent(root, variant, seed, *, previous=False):
    model = SignalPolicy()
    path = (Path(read(root/'registration.json')['previous_weight_order'][seed]) if previous
            else root/'models'/f'{variant}_{seed}.pt')
    model.load_state_dict(torch.load(path, weights_only=True)); model.eval()
    return Agent('ppo', model)


def evaluate(root):
    verify(root); settings, course, travel, ids = load(root)
    out = root/'final'; out.mkdir(exist_ok=False)
    write_json(out/'started.json', dict(time=time.time(), frozen_sha256=digest(root/'frozen_selection.json')))
    rng = np.random.default_rng(98119); report = {}
    for condition in settings['conditions']:
        bt, _, bta = rollout(Agent('bt'), ids['test'], travel, course, settings, condition=condition,
                             trace=out/f'{condition}_bt')
        np.savez_compressed(out/f'{condition}_bt.npz', **bt)
        values = {}; members = {}
        for variant in settings['variants']+['previous']:
            values[variant] = []
            for number, seed in enumerate(settings['model_seeds']):
                agent = build_agent(root, variant, number if variant == 'previous' else seed,
                                    previous=variant == 'previous')
                value, _, audit = rollout(agent, ids['test'], travel, course, settings, condition=condition,
                    mode='full', trace=out/f'{condition}_{variant}_{seed}')
                np.savez_compressed(out/f'{condition}_{variant}_{seed}.npz', **value)
                values[variant].append(value)
                members[f'{variant}_{seed}'] = dict(means=means(value), audit=audit,
                    paired={k: paired(value[k], bt[k], rng) for k in ENDPOINTS})
        avg = {v: {k: np.mean([x[k] for x in group], 0) for k in ENDPOINTS} for v, group in values.items()}
        report[condition] = dict(bt=means(bt), bt_audit=bta, members=members,
            versus_bt={v: {k: paired(avg[v][k], bt[k], rng) for k in ENDPOINTS} for v in values},
            aligned_vs_control={k: paired(avg['aligned'][k], avg['legacy_return'][k], rng) for k in ENDPOINTS},
            aligned_vs_previous={k: paired(avg['aligned'][k], avg['previous'][k], rng) for k in ENDPOINTS})
        print(json.dumps(dict(stage='final', condition=condition,
            objective=report[condition]['versus_bt']['aligned']['balanced_objective'],
            aligned_vs_control=report[condition]['aligned_vs_control']['balanced_objective'])), flush=True)
    ablations = {}
    for condition in ('mixed', 'stress', 'perimeter_shift'):
        all_values = {mode: [] for mode in ['full', 'sticky', 'no_trend', 'no_own_buff', 'no_radar']}
        for seed in settings['model_seeds']:
            for mode in all_values:
                value, _, audit = rollout(build_agent(root, 'aligned', seed), ids['test'][:128], travel, course,
                    settings, condition=condition, mode='full' if mode == 'sticky' else mode, sticky=mode == 'sticky')
                np.savez_compressed(out/f'ablation_{condition}_{seed}_{mode}.npz', **value)
                all_values[mode].append(value)
                if audit.get('mask_errors', 0) or audit.get('closed_gate_dispatch', 0):
                    raise ValueError('Ablation gate violation')
        ablations[condition] = {mode: {k: paired(np.mean([x[k] for x in all_values['full']], 0),
            np.mean([x[k] for x in group], 0), rng) for k in ENDPOINTS}
            for mode, group in all_values.items() if mode != 'full'}
    primary = settings['dev_conditions']
    admission = all(report[c]['versus_bt']['aligned']['balanced_objective']['ci95'][0] > 0
        and report[c]['versus_bt']['aligned']['enemy_base_zero']['delta'] >= -.02
        and report[c]['versus_bt']['aligned']['restricted_end_s']['delta'] <= 10 for c in primary)
    admission &= all(report[c]['members'][f'aligned_{seed}']['paired']['balanced_objective']['delta'] >= 0
                     for c in primary for seed in settings['model_seeds'])
    no_errors = all(m['audit'].get('mask_errors', 0) == m['audit'].get('closed_gate_dispatch', 0) == 0
                    and m['means']['bad_heal'] == m['means']['expired_intent_applies'] == 0
                    for group in report.values() for m in group['members'].values())
    write_json(out/'summary.json', dict(conditions=report, ablations=ablations,
        research_gate_passed=bool(admission and no_errors), no_gate_errors=no_errors,
        final_identities=len(ids['test']), seed_aggregation='mean per identity then paired identity bootstrap',
        final_used_for_tuning=False, deployment='shadow_only', bt_default=True,
        evidence='UC station/ETA task proxy, source faults and terminal reward settlement; not real match win rate or Nav2 evidence'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['register', 'prepare', 'train', 'freeze', 'evaluate'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path('configs/uc_robust_policy_v1.json'))
    p.add_argument('--seed', type=int)
    p.add_argument('--variant', choices=['aligned', 'legacy_return'])
    args = p.parse_args(); torch.set_num_threads(2)
    if args.stage == 'register':
        register(args.config, args.out)
    elif args.stage == 'prepare':
        prepare(args.out)
    elif args.stage == 'train':
        if args.seed is None or args.variant is None:
            p.error('train requires a registered --seed and --variant')
        train(args.out, args.seed, args.variant)
    elif args.stage == 'freeze':
        freeze(args.out)
    else:
        evaluate(args.out)


if __name__ == '__main__':
    main()
