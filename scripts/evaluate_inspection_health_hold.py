"""Pair neutral inspection rankers on the same offline equipment-health feed."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_health_hold import health_hold
from rl_bt.inspection_referee_replay import make_clock
from rl_bt.inspection_round_batch import Course, simulate
from rl_bt.match_timeline import ROUND_PROFILES, TimedField, replay
from scripts.evaluate_inspection_dispatch_recovery import ARCHIVE, POLICIES, causal_prefix, checked, opened, read_archive
from scripts.evaluate_inspection_field_geometry import travel_times
from scripts.report_inspection_round_batch import verify, write
from scripts.train_inspection_round_ppo import as_rule, paired
from scripts.train_inspection_tie_ppo import ROOT, rollout


SEEDS = {"ul": 2006121, "uc": 2006127}
CLUSTERS = 12
TTL_MS = 1250
EARLY_CLEAR_MS = (3000, 4000)
MODES = (0, 2500)
SPEED = .45


def fixture(scene, seed):
    profile = ROUND_PROFILES[scene]
    rng = np.random.default_rng(seed)
    windows = [((profile.duration_ms * wave // 8 // 1000) + int(rng.integers(-2, 3))) * 1000
               for wave in (2, 5)]
    sources = {t: True for t in range(0, profile.duration_ms, 1000)}
    transient = set()
    for start in windows:
        for delta in range(0, 9000, 1000):
            sources.pop(start + delta)
        sources[start] = False
        for delta in EARLY_CLEAR_MS[:int(rng.integers(1, 3))]:
            sources[start + delta] = True
            transient.add(start + delta)
    events = []
    for t, clear in sources.items():
        events.append(TimedField(t + (0 if t == 0 else int(rng.integers(0, 251))), "equipment_clear", clear, t))
        if t in transient:
            events.append(TimedField(t + 900, "equipment_clear", True, t))
    health = replay(profile, events, ttl_ms={"equipment_clear": TTL_MS})
    clock = make_clock(scene, "healthy")[0]
    merged = tuple(replace(c, fields=MappingProxyType(dict(c.fields) | dict(h.fields)))
                   for c, h in zip(clock, health, strict=True))
    pulse_frames = np.array([any(s.source_ms in transient for k, s in row.fields.items() if k == "equipment_clear")
                             for row in merged])
    return merged, pulse_frames, dict(fault_source_ms=windows, transient_clear_source_ms=sorted(transient))


def evaluate_scene(scene, archive, folder, spec, archived, hashes, models):
    profile = ROUND_PROFILES[scene]
    route, test = f"{scene}_routes.npz", f"{scene}_test.npz"
    hashes[route] = checked(archive / route, spec["maps"][scene]["archive_sha256"])
    hashes[test] = checked(archive / test, archived["evaluation"][scene]["trace_sha256"])
    with np.load(archive / route, allow_pickle=False) as a:
        d = a["distance_m"]
        travel = travel_times(d, SPEED, np.isfinite(d))
    with np.load(archive / test, allow_pickle=False) as a:
        case = a["cases"].tolist().index(f"{SPEED:.2f}/healthy")
        np.testing.assert_array_equal(a["travel_ms"][case], travel)
        arrays = [a[k] for k in ("origin", "tasks", "release_ms", "deadline_ms", "task_reward")]
    n = len(arrays[0])
    rng = np.random.default_rng(SEEDS[scene])
    groups = rng.permutation(n).reshape(CLUSTERS, n // CLUSTERS)
    seeds = rng.integers(1, 1_000_000_000, CLUSTERS)
    points, traces, gates, temporary = [], [], [], np.zeros((len(MODES), len(POLICIES)), dtype=int)
    audit = []
    for ids, seed in zip(groups, seeds, strict=True):
        course = Course(*(a[ids] for a in arrays), travel)
        raw, pulse, info = fixture(scene, seed)
        raw_open = opened(raw)
        outcomes, masks = [], []
        for mode in MODES:
            frames = tuple(health_hold(raw, confirm_ms=mode, max_age_ms=TTL_MS))
            gate = opened(frames)
            assert np.all(~gate | raw_open) and (mode == 0 or not np.any(gate & pulse))
            rows = [simulate(profile, frames, course, choose=as_rule(profile, travel)),
                    *(rollout(scene, frames, course, model=model)[0] for model in models.values())]
            for i, row in enumerate(rows):
                verify(profile, course, frames, row)
                starts = row["started_at"]
                ticks = starts[starts >= 0] // profile.decision_period_ms
                assert gate[ticks].all()
                temporary[len(masks), i] += pulse[ticks].sum()
            masks.append(gate)
            outcomes.append(rows)
        # Confirmation also holds startup until the first continuous clear interval.
        # Assert every shared prefix where both gates would make identical decisions.
        change = np.flatnonzero(masks[0] != masks[1])
        if len(change):
            for a, b in zip(*outcomes, strict=True):
                causal_prefix(a, b, raw[change[0]].at_ms)
        points.append(np.array([[r["reward"] for r in rows] for rows in outcomes]))
        traces.append(np.array([[r["started_at"] for r in rows] for rows in outcomes]))
        gates.append(masks)
        audit.append(info)
    path = folder / f"{scene}.npz"
    p = np.asarray(points)
    np.savez_compressed(path, layout_indices=groups, link_seeds=seeds, confirm_ms=MODES, policies=POLICIES,
                        points=p, started_at=traces, open_gates=gates)

    def contrast(delta):
        return paired(delta.mean(axis=1), np.random.default_rng(SEEDS[scene]))

    rule, ppo = p[:, :, 0], p[:, :, 1:].mean(axis=2)
    return dict(layouts=n, link_clusters=CLUSTERS, fixture_audit=audit, trace_sha256=sha256(path),
                means_by_mode_and_policy=p.mean(axis=(0, 3)).tolist(),
                starts_during_transient_clear=temporary.tolist(), starts_outside_gate=0,
                confirmed_vs_immediate_rule=contrast(rule[:, 1] - rule[:, 0]),
                confirmed_vs_immediate_ppo=contrast(ppo[:, 1] - ppo[:, 0]),
                ppo_vs_rule_under_confirmation=contrast(ppo[:, 1] - rule[:, 1]))


def run(out, archive):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec, summary, hashes, models = read_archive(archive)
    out.mkdir(parents=True, exist_ok=False)
    scenes = {s: evaluate_scene(s, archive, out, spec, summary, hashes, models) for s in ROUND_PROFILES}
    sources = set(spec["source_sha256"]) | {"rl_bt/inspection_health_hold.py",
        "scripts/evaluate_inspection_health_hold.py", "scripts/evaluate_inspection_dispatch_recovery.py"}
    write(out / "summary.json", dict(schema="inspection_health_hold_v1", scope="offline neutral equipment health",
        archive=str(archive.resolve()), archive_sha256=hashes, source_sha256={p: sha256(ROOT / p) for p in sources},
        modes_confirm_ms=MODES, health_ttl_ms=TTL_MS, speed_mps=SPEED, seed_by_scene=SEEDS, policies=POLICIES,
        new_training_layouts=0, new_optimizer_updates=0, bootstrap_unit="shared link fixture; 1600 resamples",
        profiles=scenes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    run(args.out, args.archive)
