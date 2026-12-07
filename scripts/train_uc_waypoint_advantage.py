"""Fit simulated option-return differences; train/dev only, no historical actions."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_tempo_learning import TempoEnv
from rl_bt.uc_waypoint_advantage import WaypointAdvantage
from scripts.prepare_uc_mission_course import write_json

TEMPORAL = {'risk', 'missing', 'requests', 'blocked', 'intent_delay', 'cue_missing', 'eta_jitter'}
SOURCES = ['rl_bt/uc_waypoint_advantage.py', 'scripts/train_uc_waypoint_advantage.py',
           'scripts/evaluate_uc_waypoint_advantage.py', 'rl_bt/uc_tempo_learning.py',
           'rl_bt/uc_tempo_observation.py', 'rl_bt/uc_mission_learning.py']


def selected_lanes(env, indices):
    """Copy selected lanes without modifying their exogenous schedules."""
    branch = copy.copy(env)
    for name, value in vars(env).items():
        if isinstance(value, np.ndarray):
            if name == 'travel':
                setattr(branch, name, value.copy())
            else:
                setattr(branch, name, np.take(value,indices,axis=1 if name in TEMPORAL else 0))
    branch.n = len(indices)
    branch.ids = np.arange(branch.n)
    branch.last_observation = None
    if hasattr(branch, 'raw_observation'):
        del branch.raw_observation
    return branch


def candidate_branches(env):
    """Independent copies of all nine actions, sharing identical exogenous futures."""
    return selected_lanes(env,np.repeat(np.arange(env.n),9))


def option_returns(env, observation, bt, settings):
    """Execute an alternative short option, then unchanged BT until episode end.

    Baseline candidate follows BT every tick, including during the option window.
    Future simulator state is used for return targets only, never actor inputs.
    """
    branch = candidate_branches(env)
    proposal = np.tile(np.arange(9), env.n)
    reference = np.repeat(bt, 9)
    initial = np.repeat(observation[0], 9, axis=0)
    initial_c = np.repeat(observation[1], 9, axis=0)
    legal = observation[2].reshape(-1)
    active = legal & (proposal != reference)
    start = env.t
    total = np.zeros(branch.n)
    while branch.t < 420:
        obs = branch.observe()
        fallback, spin = branch.legacy_teacher()
        s, c, mask = obs
        row = np.arange(branch.n)
        if branch.t > start:
            interrupted = ((s[:, 4] <= 0) != (initial[:, 4] <= 0))
            interrupted |= (s[:, 8] > .5) != (initial[:, 8] > .5)
            interrupted |= s[:, 13] > .5
            interrupted |= (s[:, 12] <= 1e-6) & (initial[:, 12] > 1e-6)
            risk_delta = np.where(c[:, :, 17] > .5, np.abs(c[:, :, 10] - initial_c[:, :, 10]), 0)
            interrupted |= risk_delta.max(1) >= settings['risk_change_trigger']
            active &= ~interrupted
        active &= mask[row, proposal] & (s[:, 2] > .5)
        use = active & (branch.t < start + settings['option_seconds'])
        reward, _ = branch.step(np.where(use, proposal, fallback), spin)
        total += reward / settings['return_scale']
    if settings.get('return_target') in ['balanced_terminal_speed','multiobjective']:
        result=branch.results()
        won=result['enemy_base_zero'].astype(float)
        total=(result['balanced_objective']
               +settings['terminal_fraction']*(won-result['own_base_zero'])
               +settings['early_win_fraction']*won*(420-result['end_s'])/420)
        if settings['return_target']=='multiobjective':
            total=np.column_stack((result['balanced_objective'],won-result['own_base_zero'],
                                   -result['restricted_end_s']/420))
    returns = total.reshape((env.n,9)+total.shape[1:])
    return returns - returns[np.arange(env.n), bt, None], returns


def collect(train, travel, course, settings, out):
    rng = np.random.default_rng(settings['training_seed'])
    seeds = rng.choice(train, settings['training_scenarios'], replace=False)
    records = {k: [] for k in ['state', 'candidates', 'mask', 'bt', 'advantage', 'returns',
                               'scenario', 'time_s', 'stress', 'event_code']}
    simulated_branch_steps = 0
    started = time.monotonic()
    size = settings['scenario_batch']
    for batch, start in enumerate(range(0, len(seeds), size)):
        used = seeds[start:start + size]
        stress = batch % 2 == 1
        env = TempoEnv(used, travel, course, stress=stress)
        previous=None
        for frame in range(210):
            obs = env.observe()
            bt, spin = env.legacy_teacher()
            event_code=np.full(env.n,int(frame in settings['snapshot_frames']),int)
            if settings.get('decision_event_samples') and previous is not None:
                event_code|=2*((obs[0][:,4]<=0)!=(previous[:,4]<=0))
                event_code|=4*((obs[0][:,8]>.5)!=(previous[:,8]>.5))
                event_code|=8*((obs[0][:,13]<.5)&(previous[:,13]>.5))
            snapshot=event_code>0
            if snapshot.any():
                eligible = snapshot & (obs[2].sum(1) > 1) & (obs[0][:, 2] > .5)
                if eligible.any():
                    subset=selected_lanes(env,np.flatnonzero(eligible))
                    selected_obs=tuple(x[eligible] for x in obs)
                    advantage, returns = option_returns(subset, selected_obs, bt[eligible], settings)
                    simulated_branch_steps += subset.n * 9 * (210 - frame)
                    values = (*selected_obs, bt[eligible], advantage, returns, used[eligible],
                              np.full(subset.n, env.t), np.full(subset.n, stress),event_code[eligible])
                    for key, value in zip(records, values):
                        records[key].append(value.copy())
            previous=obs[0].copy()
            # Off-BT training coverage; simulator exploration is not a match label.
            random = np.array([rng.choice(np.flatnonzero(m)) for m in obs[2]])
            newer, _ = env.teacher()
            draw = rng.random(env.n)
            action = np.where(draw < .08, random, np.where(draw < .20, newer, bt))
            env.step(action, spin)
        print(json.dumps(dict(stage='collect',batch=batch + 1,scenarios=start + len(used),
                              rows=sum(len(x) for x in records['bt']),
                              elapsed_s=time.monotonic() - started)), flush=True)
    result = {k: np.concatenate(v) for k, v in records.items()}
    np.savez_compressed(out / 'simulated_option_returns.npz', **result)
    write_json(out / 'data_provenance.json', dict(
        kind='synthetic Monte Carlo option-return differences, not real action labels',
        training_scenario_ids=seeds.tolist(), training_scenarios=len(seeds),
        observed_decision_rows=len(result['bt']),
        legal_candidate_returns=int(result['mask'].sum()),
        simulated_branch_environment_steps=simulated_branch_steps,
        historical_action_labels=0, tdt_training_rows=0,
        event_rows={name:int(((result['event_code']&bit)>0).sum())
                    for name,bit in [('periodic',1),('outpost_changed',2),('request_changed',4),('recovery_released',8)]},
        target=settings.get('return_target','sum of tempo rewards / return_scale'),
        action_semantics=f"alternative option up to {settings['option_seconds']} seconds then legacy BT; return minus same-state BT continuation",
        scenario_future='common random futures used by simulator targets only',
        data_sha256=sha256(out / 'simulated_option_returns.npz')))
    return result


def train(prepared, config_path, out):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    settings = json.loads(config_path.read_text())
    course = json.loads((prepared / 'config.json').read_text())
    with np.load(prepared / 'seeds.npz') as raw:
        train_ids = raw['train']
        dev_ids = raw['dev'][:settings['development_scenarios']]
    travel = np.load(prepared / 'travel.npy')
    write_json(out / 'registration.json', dict(
        config=settings, course=course, prepared=str(prepared),
        prepared_manifest_sha256=sha256(prepared / 'manifest.json'),
        sources_sha256={p: sha256(Path(p)) for p in SOURCES},
        config_sha256=sha256(config_path), training_ids_sha256=sha256(prepared / 'seeds.npz'),
        old_or_new_final_opened=False, historical_action_labels=0,
        algorithm='Monte Carlo fitted option advantage over BT; three-member ensemble, no PPO claim'))
    data = collect(train_ids, travel, course, settings, out)
    arrays = [torch.as_tensor(data[k]) for k in ['state','candidates','mask','bt']]
    target = torch.as_tensor(data['advantage'] * settings['target_scale'], dtype=torch.float32)
    models = []
    for seed in settings['model_seeds']:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = WaypointAdvantage(settings.get('output_components',1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=.001)
        log = []
        started = time.monotonic()
        for step in range(settings['training_batches']):
            ids = rng.integers(0, len(target), settings['batch_size'])
            s, c, mask, bt = [x[ids] for x in arrays]
            prediction = model(s, c, mask, bt)
            y = target[ids]
            valid=mask if y.ndim==2 else mask[:,:,None]
            weight = valid.to(y.dtype) * (1 + y.abs().clamp(max=2))
            loss = (F.smooth_l1_loss(prediction, y, reduction='none') * weight).sum() / weight.sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            if (step + 1) % 400 == 0:
                item = dict(batch=step + 1,loss=float(loss.detach()),elapsed_s=time.monotonic() - started)
                log.append(item)
                print(json.dumps(dict(stage='fit',seed=seed,**item)), flush=True)
        model.eval()
        torch.save(model.state_dict(), out / f'{seed}.pt')
        write_json(out / f'{seed}_training.json',dict(log=log))
        models.append(model)
    from scripts.evaluate_uc_waypoint_advantage import rollout, select_development
    selection = select_development(models, dev_ids, travel, course, settings, out)
    write_json(out / 'complete.json',dict(
        selection=selection, weights={p.name:sha256(p) for p in out.glob('*.pt')},
        parameter_count_per_member=sum(p.numel() for p in models[0].parameters()),
        new_training_rows=len(target), new_ppo_steps=0, final_opened=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/uc_waypoint_advantage_v1.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    train(args.prepared, args.config, args.out)
