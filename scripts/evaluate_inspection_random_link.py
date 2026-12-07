"""Paired CPU replay of neutral inspection under randomized clock delivery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from struct import Struct

import numpy as np
import torch

from rl_bt.inspection_dispatch_recovery import confirm_recovery
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_referee_replay import _inspection_phase
from rl_bt.inspection_round_batch import Course, simulate
from rl_bt.match_timeline import ROUND_PROFILES
from rl_bt.offline_referee_clock import ClockReceipt, replay_clock
from rl_bt.referee_protocol import PROTOCOL_VERSION
from scripts.evaluate_inspection_dispatch_recovery import ARCHIVE, POLICIES, causal_prefix, checked, opened, read_archive
from scripts.report_inspection_round_batch import verify, write
from scripts.train_inspection_round_ppo import as_rule, paired
from scripts.train_inspection_tie_ppo import ROOT, rollout


REGIMES = ("iid", "compound")
COUNTS = (1, 2, 3)
SPEED = .45
CLUSTERS = 12
SEEDS = {"ul": 609115, "uc": 609121}


def replay_fixture(scene, seed, regime):
    profile = ROUND_PROFILES[scene]
    duration = profile.duration_ms
    rng = np.random.default_rng(seed)
    ticks = np.arange(0, duration, 1000, dtype=np.int64)
    keep = rng.random(len(ticks)) >= .12
    delay = rng.integers(0, 1301, len(ticks))
    # Same background draws for both regimes. Use dedicated draws for pulses.
    windows = []
    pulse_ms = []
    if regime == "compound":
        for nominal in (duration // 4, duration * 3 // 4):
            start = int(round(nominal / 1000)) + int(rng.integers(-2, 3))
            end = start + 12
            n = int(rng.integers(1, 3))
            selected = start + int(rng.integers(2, 5)) + np.arange(n)
            keep[start:end] = False
            keep[selected] = True
            delay[selected] = rng.integers(0, 301, n)
            pulse_ms.extend((selected * 1000).tolist())
            windows.append([start * 1000, end * 1000])
    elif regime != "iid":
        raise ValueError("Unknown synthetic link regime")

    kind, order = (4, "little") if scene == "ul" else (1, "big")
    session = f"neutral-{scene}-{seed}-{regime}"
    pack = Struct(("<" if order == "little" else ">") + "BHQ").pack

    def receipt(at, source, phase=4):
        remain = 0 if source is None else (duration - source) // 1000
        return ClockReceipt(session, pack(phase << 4 | kind, remain, 0), at, source)

    packets = [receipt(int(t + d), int(t)) for t, d in zip(ticks[keep], delay[keep], strict=True) if t + d < duration]
    for t in pulse_ms:
        packets.extend((receipt(t + 500, t), receipt(t + 1200, t - 1000), receipt(t + 1600, None)))
    packets.append(receipt(duration, duration, 5))
    frames = tuple(map(_inspection_phase,
        replay_clock(packets, profile=scene, session_id=session, protocol_version=PROTOCOL_VERSION, byte_order=order)))
    sample = np.array([f.fields["phase"].source_ms if "phase" in f.fields else -1 for f in frames])
    arrivals = sorted(p.received_ms for p in packets)
    sources = [x.sampled_ms for x in sorted(packets, key=lambda p: p.received_ms) if x.sampled_ms is not None]
    assert arrivals[-1] == duration
    return frames, sample, dict(windows=windows, pulse_source_ms=pulse_ms,
        running_sources=int(keep.sum()), receipt_order_inversions=int(np.sum(np.diff(sources) < 0)))


def deltas(scores, ppo, seed):
    # Each row shares one link trajectory across 128 layouts.
    def cmp(x):
        result = paired(x.mean(axis=-1), np.random.default_rng(seed))
        return {"delta": result["delta"], "ci95": result["ci95"]}

    return dict(rule_three_vs_two=cmp(scores[2] - scores[1]),
                rule_two_vs_one=cmp(scores[1] - scores[0]),
                ppo_three_vs_two=cmp(ppo[2] - ppo[1]),
                ppo_vs_rule={str(n): cmp(ppo[i] - scores[i]) for i, n in enumerate(COUNTS)})


def evaluate_scene(scene, folder, out, spec, frozen, hashes, models):
    profile = ROUND_PROFILES[scene]
    file = f"{scene}_test.npz"
    hashes[file] = checked(folder / file, frozen["evaluation"][scene]["trace_sha256"])
    rng = np.random.default_rng(SEEDS[scene])
    with np.load(folder / file, allow_pickle=False) as data:
        speed_case = data["cases"].tolist().index(f"{SPEED:.2f}/healthy")
        route_file = f"{scene}_routes.npz"
        hashes[route_file] = checked(folder / route_file, spec["maps"][scene]["archive_sha256"])
        with np.load(folder / route_file, allow_pickle=False) as routes:
            from scripts.evaluate_inspection_field_geometry import travel_times
            d = routes["distance_m"]
            travel = travel_times(d, SPEED, np.isfinite(d))
            np.testing.assert_array_equal(data["travel_ms"][speed_case], travel)
        labels = ("origin", "tasks", "release_ms", "deadline_ms", "task_reward")
        arrays = {k: data[k] for k in labels}
    n = len(arrays["origin"])
    layout_indices = rng.permutation(n).reshape(CLUSTERS, n // CLUSTERS)
    seeds = rng.integers(1, 1_000_000_000, CLUSTERS)
    result, traces = {}, {}
    for regime in REGIMES:
        scores, open_masks, sampled, pulse_dispatches, all_dispatches, reopens, audit = [], [], [], [], [], [], []
        for seed, ids in zip(seeds, layout_indices, strict=True):
            raw, sample, info = replay_fixture(scene, seed, regime)
            course = Course(*(arrays[k][ids] for k in labels), travel)
            masks, totals, pulses, sums, openings = [], [], [], [], []
            pulse = np.isin(sample, info["pulse_source_ms"])
            base_results = None
            for threshold in COUNTS:
                frames = tuple(confirm_recovery(raw, required_samples=threshold))
                mask = opened(frames)
                batches = [simulate(profile, frames, course, choose=as_rule(profile, travel)),
                           *(rollout(scene, frames, course, model=m)[0] for m in models.values())]
                if base_results is None:
                    base_results, base_mask = batches, mask
                    np.testing.assert_array_equal(base_mask, opened(raw))
                assert np.all(~mask | base_mask)
                changed = np.flatnonzero(mask != base_mask)
                for base, row in zip(base_results, batches, strict=True):
                    verify(profile, course, frames, row)
                    starts = row["started_at"][row["started_at"] >= 0] // profile.decision_period_ms
                    assert mask[starts].all()
                    if len(changed):
                        causal_prefix(base, row, raw[changed[0]].at_ms)
                totals.append(np.stack([row["reward"] for row in batches]))
                pulses.append([int(pulse[row["started_at"][row["started_at"] >= 0]
                                         // profile.decision_period_ms].sum()) for row in batches])
                sums.append([int(row["dispatches"].sum()) for row in batches])
                masks.append(mask)
                openings.append(int((~mask[:-1] & mask[1:]).sum()))
            assert not (np.asarray(pulses)[2] > 0).any(), "The bounded pulses must not reopen a three-sample gate"
            scores.append(totals)
            open_masks.append(masks)
            sampled.append(sample)
            pulse_dispatches.append(pulses)
            all_dispatches.append(sums)
            reopens.append(openings)
            audit.append(info)
        # gate, policy, cluster, layout
        points = np.asarray(scores).transpose(1, 2, 0, 3)
        result[regime] = dict(mean_points=points.mean(axis=(2, 3)).tolist(),
            starts_on_temporary_samples=np.asarray(pulse_dispatches).sum(0).tolist(),
            total_dispatches=np.asarray(all_dispatches).sum(0).tolist(),
            reopen_count=np.asarray(reopens).sum(0).tolist(),
            closed_or_unknown_decision_ticks=(~np.asarray(open_masks)[..., :-1]).sum(axis=(0, 2)).tolist(),
            seed_audit=audit, contrasts=deltas(points[:, 0], points[:, 1:].mean(1), SEEDS[scene]),
            starts_outside_gate=0)
        traces.update({f"{regime}_points": points, f"{regime}_open": np.asarray(open_masks),
                       f"{regime}_sample_sources": np.asarray(sampled)})
        print(f"{scene}/{regime}: {n} layouts, {len(seeds)} independent link draws", flush=True)
    path = out / f"{scene}.npz"
    np.savez_compressed(path, clusters=layout_indices, seeds=seeds, **traces)
    return dict(layouts=n, clusters=CLUSTERS, trace_sha256=sha256(path), regimes=result)


def run(out, archive):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec, frozen, hashes, models = read_archive(archive)
    out.mkdir(parents=True, exist_ok=False)
    profiles = {s: evaluate_scene(s, archive, out, spec, frozen, hashes, models) for s in ROUND_PROFILES}
    sources = set(spec["source_sha256"]) | {
        "scripts/evaluate_inspection_dispatch_recovery.py", "scripts/evaluate_inspection_random_link.py",
        "rl_bt/inspection_dispatch_recovery.py"}
    write(out / "summary.json", dict(schema="inspection_random_link_v1",
        scope="offline synthetic neutral inspection; no transport, actuation, or hardware validation",
        archive=str(archive.resolve()), archive_sha256=hashes, source_sha256={p: sha256(ROOT / p) for p in sources},
        new_training_layouts=0, new_optimizer_updates=0, archived_training=frozen["training"],
        regimes=REGIMES, thresholds=COUNTS, policies=POLICIES, profile_layout_shuffle_seed=SEEDS,
        nominal_speed_mps=SPEED, iid_loss_probability=.12, nominal_delivery_delay_max_ms=1300,
        resampling_unit="paired link trajectory cluster; PPO seeds averaged", bootstrap_replicates=1600,
        profiles=profiles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    run(args.out, args.archive)
