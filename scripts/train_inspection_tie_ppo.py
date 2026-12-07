"""Offline neutral inspection: train PPO inside the three-step rule's tie set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_referee_replay import make_clock
from rl_bt.inspection_round_batch import SERVICE_MS, simulate
from rl_bt.inspection_round_rule import choose_three_step
from rl_bt.match_timeline import ROUND_PROFILES
from scripts import evaluate_inspection_field_geometry as geometry
from scripts import train_inspection_field_ppo as field_ppo
from scripts import train_inspection_planner_ppo as planner_ppo
from scripts import train_inspection_round_ppo as ppo
from scripts.replay_inspection_planner_bridge import BUNDLES, ROOT
from scripts.report_inspection_round_batch import frame_gate, verify, write


REFERENCE = ROOT / "runs/inspection_planner_ppo_20261128"
EVIDENCE = ROOT / "runs/cad_web/acceptance/tunnel_view_20261128/closed_loop_final"
SEEDS = (89301, 89303, 89309)
TEST_SEEDS = {"ul": 89339001, "uc": 89339003}
LAYOUTS = geometry.LAYOUTS
LANES = field_ppo.LANES
TRAIN_CLOCKS = ("healthy", "release_outage")
TEST_CLOCKS = (*TRAIN_CLOCKS, "idle_outage")


class TieRanker(ppo.Ranker):
    """Keep all legal context, but assign probability only to rule-approved ties."""
    def forward(self, inputs, action_mask):
        public, legal = inputs[..., :-1], inputs[..., -1].bool()
        logits, value = super().forward(public, legal)
        return logits.masked_fill(~action_mask, -torch.inf), value


def rollout(scene, frames, course, *, model=None, sample_rng=None):
    """The baseline uses the earliest finish within the same tie set."""
    profile = ROUND_PROFILES[scene]
    travel = course.travel_ms
    logs = []
    counts = dict(multi=0, ties=0, changed=0)

    @torch.no_grad()
    def choose(lanes, now, pos, sites, release, deadline, reward, legal):
        rule, top = choose_three_step(now, pos, sites, release, deadline, reward, legal, travel,
            SERVICE_MS, profile.decision_period_ms, return_ties=True)
        multiple = top.sum(1) > 1
        counts["multi"] += len(rule)
        counts["ties"] += int(multiple.sum())
        if not multiple.any():
            return rule
        original = rule[multiple]
        positions, goals = pos[multiple], sites[multiple]
        valid, mask = legal[multiple], top[multiple]
        if model is None:
            time = travel[positions[:, None], goals]
            actions = np.where(mask, time, np.iinfo(np.int64).max).argmin(1)
        else:
            x = ppo.features(profile, travel, now, positions, goals, release[multiple],
                             deadline[multiple], reward[multiple], valid)
            inputs = np.concatenate((x, valid[..., None].astype(np.float32)), axis=-1)
            logits, value = model(torch.from_numpy(inputs), torch.from_numpy(mask))
            if sample_rng is None:
                actions = logits.argmax(1).numpy()
            else:
                dist = Categorical(logits=logits)
                sampled = torch.multinomial(dist.probs, 1, generator=sample_rng).squeeze(1)
                actions = sampled.numpy()
                logs.append((lanes[multiple], np.full(len(actions), now), inputs, mask, actions,
                             dist.log_prob(sampled).numpy(), value.numpy()))
        counts["changed"] += int((actions != original).sum())
        rule[multiple] = actions
        return rule

    run = simulate(profile, frames, course, choose=choose)
    return run, counts, logs


def archived_observation_boundary():
    """Record what the latest offline validation supports; do not train on terminal logs."""
    rows = []
    for path in sorted(EVIDENCE.glob("*/probe.json")):
        row = json.loads(path.read_text())
        attempts = row["crossing_attempts"]
        rows.append(dict(path=str(path.relative_to(ROOT)), sha256=sha256(path), scene=row["scene"],
            fixture=path.parent.name, result=row["result"], moving_commands=sum(x["moving_commands"] for x in attempts)))
    if {r["fixture"] for r in rows} != {f"{s}_{k}" for s in ROUND_PROFILES for k in ("open", "blocked")}:
        raise ValueError("Missing current UL/UC evidence fixtures")
    return dict(scope="archived outcomes only; excluded from policy inputs and learning targets", cases=rows)


def course(scene, routes, speed, seed, size):
    return field_ppo.build_courses(ROUND_PROFILES[scene], routes[scene], speed, seed, size)["cad_train"]


def train(seed, out, routes, clocks, heldout, iterations):
    torch.manual_seed(seed)
    model = TieRanker()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(seed + 50000)
    generator = torch.Generator().manual_seed(seed + 60000)
    total = dict(rounds=0, steps=0, multi=0, ties=0, changed=0, optimizer_updates=0)
    with (out / f"{seed}_learning.jsonl").open("x") as handle:
        for i in range(iterations):
            scene = tuple(ROUND_PROFILES)[i % 2]
            speed = geometry.SPEEDS[i // 2 % len(geometry.SPEEDS)]
            clock = TRAIN_CLOCKS[i // 6 % len(TRAIN_CLOCKS)]
            layout_seed = seed * 1000 + i
            layout = course(scene, routes, speed, layout_seed, LANES)
            if any(r.tobytes() in heldout[scene] for r in field_ppo.layout_rows(layout)):
                raise ValueError("A held-out layout entered training")
            frames = clocks[scene, clock]
            result, counts, logs = rollout(scene, frames, layout, model=model, sample_rng=generator)
            batch = ppo.batch_targets(logs, result["finished_at"], layout.reward, ROUND_PROFILES[scene].duration_ms)
            if counts["ties"] != len(batch[0]):
                raise ValueError("PPO samples must come from exactly the multiple-tie decisions")
            loss, updates = ppo.update(model, optimizer, batch, rng)
            row = dict(rounds=LANES, steps=LANES * (len(frames) - 1), **counts, optimizer_updates=updates)
            for k in total:
                total[k] += row[k]
            handle.write(json.dumps(dict(iteration=i+1, scene=scene, speed=speed, clock=clock,
                layout_seed=layout_seed, loss=loss, mean_points=float(result["reward"].mean()), **row), allow_nan=False) + "\n")
    path = out / f"{seed}_final.pt"
    torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval(), dict(**total, checkpoint_sha256=sha256(path),
                             learning_sha256=sha256(out / f"{seed}_learning.jsonl"))


def evaluate(out, scene, layouts, clocks, new, old):
    profile = ROUND_PROFILES[scene]
    methods = ("three_step", "earliest_tie", *(f"{k}_{s}" for k, models in (("frozen", old), ("trained", new)) for s in models))
    cases, starts, finishes, rewards, tables = {}, [], [], [], []
    for speed, layout in layouts.items():
        travel = layout.travel_ms
        for clock in TEST_CLOCKS:
            frames = clocks[scene, clock]
            rule = simulate(profile, frames, layout, choose=ppo.as_rule(profile, travel))
            earliest, earliest_stats, _ = rollout(scene, frames, layout)
            runs = dict(three_step=rule, earliest_tie=earliest)
            counts = dict(earliest_tie=earliest_stats)
            for kind, models in (("frozen", old), ("trained", new)):
                for seed, model in models.items():
                    name = f"{kind}_{seed}"
                    runs[name], counts[name], _ = rollout(scene, frames, layout, model=model)
            for r in runs.values():
                verify(profile, layout, frames, r)
            points = {k: r["reward"] for k, r in runs.items()}
            fitted = np.mean([points[f"trained_{s}"] for s in new], axis=0)
            old_avg = np.mean([points[f"frozen_{s}"] for s in old], axis=0)

            def paired(a, b):
                return ppo.paired(a - b, np.random.default_rng(TEST_SEEDS[scene] + 700001))

            cases[f"{speed:.2f}/{clock}"] = dict(mean_points={k: float(v.mean()) for k, v in points.items()},
                counts=counts, unknown_frames=int(frame_gate(frames).sum()),
                dispatches=sum(int(v["dispatches"].sum()) for v in runs.values()),
                trained_vs_rule=paired(fitted, points["three_step"]), trained_vs_earliest=paired(fitted, points["earliest_tie"]),
                trained_vs_frozen=paired(fitted, old_avg), earliest_vs_rule=paired(points["earliest_tie"], points["three_step"]),
                trained_seed_vs_rule={str(s): paired(points[f"trained_{s}"], points["three_step"]) for s in new})
            starts.append(np.stack([runs[k]["started_at"] for k in methods]))
            finishes.append(np.stack([runs[k]["finished_at"] for k in methods]))
            rewards.append(np.stack([points[k] for k in methods]))
            tables.append(travel)
    trace = out / f"{scene}_test.npz"
    np.savez_compressed(trace, cases=list(cases), methods=methods, started_at=starts, finished_at=finishes,
        reward=rewards, travel_ms=tables, **{k: getattr(layout, k) for k in ("origin", "tasks", "release_ms", "deadline_ms")},
        task_reward=layout.reward)
    return dict(cases=cases, trace_sha256=sha256(trace))


def run(out, iterations, reference):
    if not 0 < iterations < 1000 or iterations % 12:
        raise ValueError("Iterations must be a positive multiple of 12 below 1000")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old_summary = json.loads((reference / "summary.json").read_text())
    sources = set(old_summary["manifest"]["source_sha256"]) | {"scripts/train_inspection_tie_ppo.py"}
    files = {p: sha256(ROOT / p) for p in sorted(sources)}
    out.mkdir(parents=True, exist_ok=False)
    routes, map_proof = {}, {}
    for scene, bundle in BUNDLES.items():
        routes[scene], map_proof[scene] = planner_ppo.compile_routes(bundle, scene, out)
        prior = reference / f"{scene}_routes.npz"
        if sha256(prior) != old_summary["manifest"]["maps"][scene]["archive_sha256"]:
            raise ValueError("Previous route archive hash mismatch")
        with np.load(prior, allow_pickle=False) as a, np.load(out / f"{scene}_routes.npz", allow_pickle=False) as b:
            if not np.array_equal(a["stations_xy_m"], b["stations_xy_m"]):
                raise ValueError("Station coordinates changed; audit geometry shift before comparing models")
            same = np.isfinite(a["distance_m"]) == np.isfinite(b["distance_m"])
            finite = np.isfinite(a["distance_m"]) & np.isfinite(b["distance_m"])
            change = np.abs(a["distance_m"][finite] - b["distance_m"][finite])
            map_proof[scene]["comparison_to_previous_cache"] = dict(reachability_changes=int((~same).sum()),
                max_difference_m=float(change.max()), previous_sha256=sha256(prior))
        print(scene, map_proof[scene]["comparison_to_previous_cache"], flush=True)
    old, old_hash = {}, {}
    for seed, record in old_summary["training"].items():
        path = reference / f"{seed}_final.pt"
        digest = sha256(path)
        if digest != record["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint SHA-256 mismatch")
        old[seed] = TieRanker().eval()
        old[seed].load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        old_hash[seed] = digest
    clocks = {(s, c): make_clock(s, c)[0] for s in ROUND_PROFILES for c in TEST_CLOCKS}
    layouts = {s: {v: course(s, routes, v, TEST_SEEDS[s], LAYOUTS) for v in geometry.SPEEDS} for s in ROUND_PROFILES}
    heldout = {s: {row.tobytes() for row in field_ppo.layout_rows(next(iter(c.values())))} for s, c in layouts.items()}
    spec = dict(scope="non-adversarial offline neutral inspection; no actuation", maps=map_proof,
        source_sha256=files, archived_observation_boundary=archived_observation_boundary(),
        frozen_checkpoints=old_hash, train_seeds=SEEDS, test_seeds=TEST_SEEDS, iterations=iterations, lanes=LANES,
        test_layouts_per_scene=LAYOUTS, nominal_speeds_mps=geometry.SPEEDS, train_clocks=TRAIN_CLOCKS,
        test_clocks=TEST_CLOCKS, gamma_per_s=ppo.GAMMA, lambda_per_s=ppo.LAMBDA, reward_scale=10,
        action_mask="three-step best projected score; at least two tied legal options", checkpoint_rule="final update")
    write(out / "manifest.json", spec)
    new, training = {}, {}
    for seed in SEEDS:
        new[seed], training[seed] = train(seed, out, routes, clocks, heldout, iterations)
        print(seed, training[seed], flush=True)
    evaluation = {s: evaluate(out, s, layouts[s], clocks, new, old) for s in ROUND_PROFILES}
    if any(sha256(ROOT / p) != digest for p, digest in files.items()):
        raise ValueError("Training or planner source changed during the study")
    write(out / "summary.json", dict(manifest=spec, training=training, evaluation=evaluation))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--iterations", type=int, default=48)
    args = parser.parse_args()
    run(args.out, args.iterations, args.reference)
