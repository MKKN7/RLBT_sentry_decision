"""Train a masked PPO ranker for synthetic, non-adversarial inspection rounds."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from rl_bt.inspection_round_batch import Course, SERVICE_MS, simulate
from rl_bt.inspection_round_rule import choose_three_step
from rl_bt.match_timeline import ROUND_PROFILES
from scripts import report_inspection_round_batch as base


SEEDS = (79201, 79207, 79213)
EVAL_SEEDS = {"ul": 79241, "uc": 79249}
ITERATIONS, LANES, EVAL = 24, 256, 1024
EPOCHS, MINIBATCH = 4, 512
GAMMA, LAMBDA = .997, .995


def waves(profile, seed, size):
    """Groups of overlapping tasks make candidate choice consequential."""
    ref = base.fixture(profile, seed, size)
    rng = np.random.default_rng(seed + 30001)
    schedule = np.arange(8) * profile.duration_ms // 8
    release = (schedule[None, :] + 500 * rng.integers(0, 12, size=(size, 8))).repeat(3, axis=1)
    deadline = np.minimum(profile.duration_ms, release + 500 * rng.integers(7, 24, size=release.shape))
    return Course(ref.origin, ref.tasks, release, deadline, ref.reward, ref.travel_ms)


def trajectory_gae(times, values, finish_ms, rewards, end_ms, gamma=GAMMA, lam=LAMBDA):
    """SMDP credit: completions at a choice time belong to the preceding action."""
    times, values, finish_ms, rewards = map(np.asarray, (times, values, finish_ms, rewards))
    if len(times) == 0:
        return np.empty(0), np.empty(0)
    span = np.diff(np.r_[times, end_ms]) / 1000.
    if (times.shape != values.shape or finish_ms.shape != rewards.shape
            or (span <= 0).any() or np.any(finish_ms > end_ms)):
        raise ValueError("Inconsistent trajectory times or rewards")
    interval = np.searchsorted(times, finish_ms, side="left") - 1
    valid = interval >= 0
    idx = interval[valid]
    credited = np.bincount(idx, weights=rewards[valid] * gamma ** ((finish_ms[valid] - times[idx]) / 1000.),
                           minlength=len(times))
    delta = credited + gamma ** span * np.r_[values[1:], 0.] - values
    advantage = np.empty(len(times))
    carry = 0.
    for i in range(len(times) - 1, -1, -1):
        carry = delta[i] + (gamma * lam) ** span[i] * carry
        advantage[i] = carry
    return advantage, advantage + values


def features(profile, travel, now, pos, sites, release, deadline, reward, legal):
    transit = travel[pos[:, None], sites] + SERVICE_MS
    finish = now + transit
    following = travel[sites[:, :, None], sites[:, None, :]]
    next_tick = (finish + profile.decision_period_ms - 1) // profile.decision_period_ms * profile.decision_period_ms
    possible = (next_tick[:, :, None] + following + SERVICE_MS <= deadline[:, None, :])
    possible &= (following >= 0) & legal[:, None, :] & ~np.eye(sites.shape[1], dtype=bool)
    next_reward = np.where(possible, reward[:, None, :], 0).max(2)
    return np.where(legal[..., None], np.stack((
        transit / 10000., (deadline - finish) / 10000., reward / 10.,
        (now - release) / 10000., (deadline - now) / 10000., next_reward / 10.,
        np.full(legal.shape, 1. - now / profile.duration_ms),
        np.broadcast_to(legal.sum(1)[:, None] / legal.shape[1], legal.shape),
    ), axis=-1), 0.).astype(np.float32)


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.actor = nn.Sequential(nn.Linear(96, 24), nn.Tanh(), nn.Linear(24, 1))
        self.critic = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, x, mask):
        z = self.encode(x) * mask[..., None]
        avg = z.sum(1) / mask.sum(1, keepdim=True)
        pooled = torch.cat((avg, z.amax(1)), dim=1)
        logits = self.actor(torch.cat((z, pooled[:, None].expand(-1, z.shape[1], -1)), dim=2)).squeeze(2)
        return logits.masked_fill(~mask, -torch.inf), self.critic(pooled).squeeze(1)


def rollout(profile, frames, course, model, sample_rng=None):
    logs = []
    choice_count = 0

    @torch.no_grad()
    def choose(lanes, now, positions, sites, release, deadline, reward, mask):
        nonlocal choice_count
        choice_count += len(lanes)
        x = features(profile, course.travel_ms, now, positions, sites, release, deadline, reward, mask)
        logits, value = model(torch.from_numpy(x), torch.from_numpy(mask))
        if sample_rng is None:
            return logits.argmax(1).numpy()
        dist = Categorical(logits=logits)
        action = torch.multinomial(dist.probs, 1, generator=sample_rng).squeeze(1)
        logs.append((lanes, np.full(len(lanes), now), x, mask, action.numpy(),
                     dist.log_prob(action).numpy(), value.numpy()))
        return action.numpy()

    result = simulate(profile, frames, course, choose=choose)
    result["actor_choices"] = choice_count
    return result, logs


def batch_targets(logs, finished_at, rewards, end):
    lanes, times, x, masks, actions, prob, pred = (np.concatenate(v) for v in zip(*logs, strict=True))
    advantage, target = np.empty(len(lanes), np.float32), np.empty(len(lanes), np.float32)
    order = np.argsort(lanes, kind="stable")
    for ix in np.split(order, np.flatnonzero(np.diff(lanes[order])) + 1):
        lane = lanes[ix[0]]
        mask = finished_at[lane] >= 0
        a, ret = trajectory_gae(times[ix], pred[ix], finished_at[lane, mask], rewards[lane, mask] / 10., end)
        advantage[ix], target[ix] = a, ret
    normalized = (advantage - advantage.mean()) / max(float(advantage.std()), 1e-6)
    return tuple(torch.from_numpy(v) for v in (x, masks, actions, prob, normalized, target))


def update(model, optimizer, batch, rng):
    x, masks, actions, prob, advantage, target = batch
    losses = []
    with torch.no_grad():
        logits, _ = model(x, masks)
        observed = Categorical(logits=logits).log_prob(actions)
        if not torch.allclose(observed, prob, rtol=0., atol=2e-6):
            raise AssertionError("Stored log probabilities do not match the rollout policy")
    for _ in range(EPOCHS):
        for ids in np.array_split(rng.permutation(len(x)), (len(x) + MINIBATCH - 1) // MINIBATCH):
            logits, value = model(x[ids], masks[ids])
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(actions[ids]) - prob[ids]).exp()
            a = advantage[ids]
            actor = -torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a).mean()
            loss = actor + .5 * F.smooth_l1_loss(value, target[ids]) - .015 * dist.entropy().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            losses.append(float(loss.detach()))
    return float(np.mean(losses)), len(losses)


def train(out, seed, clock, iterations):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 50000)
    generator = torch.Generator().manual_seed(seed + 60000)
    model = Ranker()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    step_count = choice_count = dispatch_count = updates = 0
    collect_s = update_s = 0.
    for i in range(iterations):
        key, outage = ("ul", "uc")[i % 2], bool(i // 2 % 2)
        profile = ROUND_PROFILES[key]
        course = waves(profile, seed * 1000 + i, LANES)
        start = perf_counter()
        run, logs = rollout(profile, clock[key, outage], course, model, generator)
        if not logs:
            raise ValueError("Training batch has no multi-candidate decisions")
        batch = batch_targets(logs, run["finished_at"], course.reward, profile.duration_ms)
        collect_s += perf_counter() - start
        start = perf_counter()
        loss, count = update(model, optimizer, batch, rng)
        update_s += perf_counter() - start
        updates += count
        choices = len(batch[0])
        if choices != run["actor_choices"]:
            raise AssertionError("Rollout and PPO actor sample counts disagree")
        steps = (len(clock[key, outage]) - 1) * LANES
        step_count += steps
        choice_count += choices
        dispatch_count += int(run["dispatches"].sum())
        row = dict(iteration=i + 1, profile=key, outage=outage, rounds=LANES, decision_steps=steps,
            actor_choices=choices, dispatches=int(run["dispatches"].sum()),
            mean_reward=float(run["reward"].mean()), loss=loss, minibatch_updates=count)
        out.write(json.dumps(row, allow_nan=False) + "\n")
        out.flush()
    total = dict(rounds=LANES * iterations, steps=step_count, choices=choice_count,
                 dispatches=dispatch_count, optimizer_updates=updates)
    timing = dict(rollout_and_targets_s=collect_s, updates_s=update_s,
                  steps_per_second=step_count / (collect_s + update_s),
                  actor_choices_per_second=choice_count / (collect_s + update_s))
    return model.eval(), total, timing


def as_rule(profile, travel):
    def callback(_lanes, now, positions, sites, release, deadline, rewards, legal):
        return choose_three_step(now, positions, sites, release, deadline, rewards, legal,
                                 travel, SERVICE_MS, profile.decision_period_ms)
    return callback


def paired(delta, rng):
    draws = rng.integers(len(delta), size=(1600, len(delta)))
    return dict(delta=float(delta.mean()), ci95=np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
                better=int((delta > 0).sum()), tied=int((delta == 0).sum()), worse=int((delta < 0).sum()))


def assess(models, clock, trace):
    result = {}
    for key, profile in ROUND_PROFILES.items():
        for name, make in (("waves", waves), ("spread", base.fixture)):
            course = make(profile, EVAL_SEEDS[key], EVAL)
            for outage in (False, True):
                frame = clock[key, outage]
                case = f"{key}_{name}_{'outage' if outage else 'healthy'}"
                runs = {"earliest": simulate(profile, frame, course),
                        "three_step": simulate(profile, frame, course, choose=as_rule(profile, course.travel_ms))}
                runs.update({f"ppo_{seed}": rollout(profile, frame, course, model)[0] for seed, model in models.items()})
                for row in runs.values():
                    base.verify(profile, course, frame, row)
                refs = ("earliest", "three_step")
                rng = np.random.default_rng(EVAL_SEEDS[key] + 80000)
                avg = np.mean([row["reward"] for k, row in runs.items() if k.startswith("ppo_")], axis=0)
                result[case] = dict(means={k: float(row["reward"].mean()) for k, row in runs.items()},
                    mean_completions={k: float(row["completed"].mean()) for k, row in runs.items()},
                    actor_choices={k: row["actor_choices"] for k, row in runs.items() if k.startswith("ppo_")},
                    mean_ppo_vs={k: paired(avg - runs[k]["reward"], rng) for k in refs},
                    per_seed_vs={k: {r: paired(row["reward"] - runs[r]["reward"], rng) for r in refs}
                                 for k, row in runs.items() if k.startswith("ppo_")})
                for i in range(EVAL):
                    row = dict(case=case, layout=i, origin=int(course.origin[i]), tasks=course.tasks[i].tolist(),
                        release=course.release_ms[i].tolist(), deadline=course.deadline_ms[i].tolist(),
                        reward=course.reward[i].tolist(),
                        policies={k: {v: r[v][i].tolist() for v in ("reward", "started_at", "finished_at")} for k, r in runs.items()})
                    trace.write(json.dumps(row, separators=(",", ":")) + "\n")
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(out, iterations):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    paths = ("scripts/train_inspection_round_ppo.py", "scripts/report_inspection_round_batch.py",
             "rl_bt/inspection_round_batch.py", "rl_bt/inspection_round_rule.py",
             "rl_bt/match_timeline.py", "rl_bt/match_observation.py")
    root = Path(__file__).resolve().parents[1]
    spec = dict(scope="synthetic non-adversarial inspection, not match or hardware simulation",
        source_sha256={p: sha(root / p) for p in paths}, seeds=SEEDS, evaluation_seeds=EVAL_SEEDS,
        iterations=iterations, lanes=LANES, evaluation_layouts_per_case=EVAL, epochs=EPOCHS, minibatch=MINIBATCH,
        gamma_per_s=GAMMA, lambda_per_s=LAMBDA, checkpoint_rule="final update",
        exposure="waves; alternating UL/UC, healthy/outage counterbalanced",
        reward_scale=10, train_seed_formula="seed * 1000 + iteration_zero_based")
    base.write(out / "manifest.json", spec)
    totals, timing, models = {}, {}, {}
    for seed in SEEDS:
        folder = out / f"seed_{seed}"
        folder.mkdir()
        clock = {(k, outage): base.timeline(v, outage) for k, v in ROUND_PROFILES.items() for outage in (False, True)}
        with (folder / "learning.jsonl").open("x") as handle:
            model, totals[seed], timing[seed] = train(handle, seed, clock, iterations)
        target = folder / "final.pt"
        torch.save(model.state_dict(), target)
        totals[seed]["checkpoint_sha256"] = sha(target)
        frozen = Ranker()
        frozen.load_state_dict(torch.load(target, map_location="cpu", weights_only=True))
        models[seed] = frozen.eval()
        print(seed, totals[seed], flush=True)
    trace = out / "paired.jsonl"
    with trace.open("x") as handle:
        result = assess(models, clock, handle)
    base.write(out / "summary.json", dict(manifest=spec, training=totals, evaluation=result, trace_sha256=sha(trace)))
    base.write(out / "timing.json", dict(scope="CPU rollout, target build and updates, excluding evaluation and setup",
                                        by_seed=timing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args()
    if args.iterations <= 0 or args.iterations % 4:
        parser.error("--iterations must be a positive multiple of four")
    run(args.out, args.iterations)
