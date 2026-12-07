"""Pair two offline inspection dispatch gates under intermittent clock recovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from struct import Struct

import numpy as np
import torch

from rl_bt.inspection_dispatch_recovery import confirm_recovery
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_referee_replay import _inspection_phase, make_clock
from rl_bt.inspection_round_batch import Course, simulate
from rl_bt.match_timeline import ROUND_PROFILES
from rl_bt.offline_referee_clock import ClockReceipt, replay_clock
from rl_bt.referee_protocol import PROTOCOL_VERSION
from scripts.evaluate_inspection_field_geometry import travel_times
from scripts.report_inspection_round_batch import verify, write
from scripts.train_inspection_round_ppo import as_rule, paired
from scripts.train_inspection_tie_ppo import ROOT, SEEDS, TieRanker, rollout


ARCHIVE = ROOT / "runs/inspection_tie_ppo_20261128"
POLICIES = ("three_step", *(f"trained_{seed}" for seed in SEEDS))
PULSE_OFFSETS_MS = (2000, 6000)
RUNS = ("stable_immediate_archived", "intermittent_immediate", "confirmed")


def intermittent_clock(scene, audit):
    """Restore two isolated samples per outage and add synthetic receipt anomalies."""
    duration = ROUND_PROFILES[scene].duration_ms
    windows = audit["packet_omissions_ms"]
    period = audit["nominal_publish_period_ms"]
    delays = audit["nominal_delay_cycle_ms"]
    order = audit["byte_order_fixture"]
    session = audit["session_id"] + "-intermittent"
    pack = Struct(("<" if order == "little" else ">") + "BHQ").pack
    pulses = tuple(start + offset for start, _ in windows for offset in PULSE_OFFSETS_MS)

    def receipt(received, sample, *, phase=4):
        remaining = 0 if sample is None else (duration - sample) // period
        return ClockReceipt(session, pack(phase << 4 | audit["game_type"], remaining, 0), received, sample)

    packets = [receipt(t + delays[t // period % len(delays)], t) for t in range(0, duration, period)
               if t in pulses or not any(start <= t < stop for start, stop in windows)]
    for t in pulses:
        packets.extend((receipt(t + 500, t), receipt(t + 1000, t), receipt(t + 1400, t - period),
                        receipt(t + 1800, None)))
    packets.append(receipt(duration, duration, phase=5))
    frames = replay_clock(packets, profile=scene, session_id=session, protocol_version=PROTOCOL_VERSION,
                          byte_order=order, max_age_ms=audit["max_sample_age_ms"])
    return tuple(map(_inspection_phase, frames)), pulses


def opened(frames):
    return np.array(["phase" in f.fields and f.fields["phase"].value == 1 for f in frames])


def checked(path, expected):
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"Archive checksum mismatch: {path}")
    return digest


def read_archive(folder):
    manifest, summary = (json.loads((folder / f"{name}.json").read_text()) for name in ("manifest", "summary"))
    if summary["manifest"] != manifest or tuple(manifest["train_seeds"]) != SEEDS:
        raise ValueError("Frozen run metadata disagrees")
    hashes = {f"{name}.json": sha256(folder / f"{name}.json") for name in ("manifest", "summary")}
    models = {}
    for name, seed in zip(POLICIES[1:], SEEDS, strict=True):
        file = f"{seed}_final.pt"
        hashes[file] = checked(folder / file, summary["training"][str(seed)]["checkpoint_sha256"])
        model = TieRanker().eval()
        model.load_state_dict(torch.load(folder / file, map_location="cpu", weights_only=True))
        models[name] = model
    return manifest, summary, hashes, models


def archived_result(a, case, index):
    starts = a["started_at"][case, index]
    return dict(started_at=starts, finished_at=a["finished_at"][case, index],
                reward=a["reward"][case, index], completed=(starts >= 0).sum(1))


def causal_prefix(a, b, until):
    for field in ("started_at", "finished_at"):
        before = lambda row: np.where(row[field] < until, row[field], -1)
        np.testing.assert_array_equal(before(a), before(b))


def profile_replay(scene, folder, out, manifest, summary, hashes, models):
    profile = ROUND_PROFILES[scene]
    healthy, _ = make_clock(scene, "healthy")
    stable, audit = make_clock(scene, "release_outage")
    intermittent, pulses = intermittent_clock(scene, audit)
    confirmed = tuple(confirm_recovery(intermittent))
    raw_masks = np.stack([opened(frames) for frames in (stable, intermittent, confirmed)])
    np.testing.assert_array_equal(opened(healthy), opened(confirm_recovery(healthy)))
    np.testing.assert_array_equal(raw_masks[2], opened(confirm_recovery(stable)))
    times = np.array([f.at_ms for f in stable])
    sampled = np.array([f.fields["phase"].source_ms if "phase" in f.fields else -1 for f in intermittent])
    pulse_ticks = np.isin(sampled, pulses)
    transient_ticks = opened(intermittent) & ~raw_masks[0]
    np.testing.assert_array_equal(raw_masks[1] & ~raw_masks[0], pulse_ticks)
    assert pulse_ticks.any() and not np.any(raw_masks[2] & pulse_ticks)
    assert np.all(~raw_masks[2] | raw_masks[0])
    stable_delay_ticks = raw_masks[0] & ~raw_masks[2]
    assert stable_delay_ticks.any()
    stable_reopens = np.flatnonzero(stable_delay_ticks & ~np.r_[False, stable_delay_ticks[:-1]])
    confirmation_delays = [int(times[i + np.flatnonzero(raw_masks[2, i:])[0]] - times[i]) for i in stable_reopens]
    for raw, gated in zip(intermittent, confirmed, strict=True):
        assert {k: v for k, v in raw.fields.items() if k != "phase"} == {
            k: v for k, v in gated.fields.items() if k != "phase"}

    map_record = manifest["maps"][scene]
    route_file, test_file = f"{scene}_routes.npz", f"{scene}_test.npz"
    hashes[route_file] = checked(folder / route_file, map_record["archive_sha256"])
    hashes[test_file] = checked(folder / test_file, summary["evaluation"][scene]["trace_sha256"])
    with np.load(folder / route_file, allow_pickle=False) as routes:
        distances = routes["distance_m"]
    with np.load(folder / test_file, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}

    rows, scores, traces = {}, [], []
    seed = manifest["test_seeds"][scene] + 61001

    def comparisons(p):
        # p axes: run, policy, layout. Average the three fixed PPO seeds first.
        return dict(ppo_vs_rule={k: paired(v[1:].mean(0) - v[0], np.random.default_rng(seed))
                                 for k, v in zip(RUNS, p, strict=True)},
                    confirmed_vs_immediate={
                        RUNS[base]: dict(rule=paired((p[2] - p[base])[0], np.random.default_rng(seed)),
                                         ppo=paired((p[2] - p[base])[1:].mean(0), np.random.default_rng(seed)))
                        for base in (0, 1)})

    for speed in manifest["nominal_speeds_mps"]:
        case = a["cases"].tolist().index(f"{speed:.2f}/release_outage")
        travel = a["travel_ms"][case]
        np.testing.assert_array_equal(travel, travel_times(distances, speed, np.isfinite(distances)))
        course = Course(*(a[k] for k in ("origin", "tasks", "release_ms", "deadline_ms", "task_reward")), travel)
        assert len(course.origin) == manifest["test_layouts_per_scene"]
        archived = [archived_result(a, case, a["methods"].tolist().index(k)) for k in POLICIES]

        def simulate_rankers(frames):
            rule = simulate(profile, frames, course, choose=as_rule(profile, travel))
            return [rule, *(rollout(scene, frames, course, model=m)[0] for m in models.values())]

        batches = [archived, simulate_rankers(intermittent), simulate_rankers(confirmed)]
        for j, (frames, batch) in enumerate(zip((stable, intermittent, confirmed), batches, strict=True)):
            for ref, result in zip(archived, batch, strict=True):
                verify(profile, course, frames, result)
                accepted = result["started_at"] >= 0
                ticks = result["started_at"][accepted] // profile.decision_period_ms
                assert raw_masks[j, ticks].all(), "Dispatch outside the applicable gate"
                if j:
                    causal_prefix(ref, result, times[np.flatnonzero(raw_masks[0] != raw_masks[j])[0]])
        for immediate, guarded in zip(*batches[1:], strict=True):
            first = times[np.flatnonzero(raw_masks[1] != raw_masks[2])[0]]
            causal_prefix(immediate, guarded, first)

        points = np.array([[result["reward"] for result in batch] for batch in batches])
        starts = np.array([[result["started_at"] for result in batch] for batch in batches])
        finishes = np.array([[result["finished_at"] for result in batch] for batch in batches])
        pulse_starts = np.isin(starts, times[pulse_ticks]).sum(axis=(-1, -2))
        transient_starts = np.isin(starts, times[transient_ticks]).sum(axis=(-1, -2))
        assert not pulse_starts[2].any()
        assert not transient_starts[2].any()
        finish_ticks = np.maximum(finishes, 0) // profile.decision_period_ms
        unknown_finishes = ((finishes >= 0) & (sampled[finish_ticks] < 0)).sum(axis=(-1, -2))
        rows[f"{speed:.2f}"] = dict(points={k: dict(zip(POLICIES, v.mean(-1).tolist(), strict=True))
                                           for k, v in zip(RUNS, points, strict=True)},
            starts_at_isolated_samples=pulse_starts.tolist(),
            starts_during_transient_reopen=transient_starts.tolist(),
            starts_outside_dispatch_gate=0,
            completed_in_shared_unknown_intervals=unknown_finishes.tolist(), **comparisons(points))
        scores.append(points)
        traces.append((starts, finishes))
        print(f"{scene} {speed:.2f}: verified {len(course.origin)} paired layouts", flush=True)

    trace = out / f"{scene}.npz"
    np.savez_compressed(trace, frame_time_ms=times, intermittent_sampled_ms=sampled, pulse_ms=pulses,
        open_mask=raw_masks, runs=RUNS, policies=POLICIES, speeds=manifest["nominal_speeds_mps"],
        started_at=np.stack([pair[0] for pair in traces]), finished_at=np.stack([pair[1] for pair in traces]),
        points=np.stack(scores))
    return dict(layouts=manifest["test_layouts_per_scene"], map_hash=map_record["map_hash"],
                static_reachable_ordered_pairs=map_record["reachable_ordered_pairs"],
                static_unreachable_ordered_pairs=map_record["unreachable_ordered_pairs"],
                pulse_samples_ms=pulses, pulse_snapshot_count=int(pulse_ticks.sum()),
                stable_confirmation_delays_ms=confirmation_delays,
                by_speed=rows, averaged_within_layout=comparisons(np.mean(scores, axis=0)),
                trace_sha256=sha256(trace))


def run(out, archive):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, summary, hashes, models = read_archive(archive)
    source = {p: sha256(ROOT / p) for p in manifest["source_sha256"]}
    changed = sorted(p for p, h in source.items() if h != manifest["source_sha256"][p])
    source.update({p: sha256(ROOT / p) for p in (
        "rl_bt/inspection_dispatch_recovery.py", "scripts/evaluate_inspection_dispatch_recovery.py")})
    out.mkdir(parents=True, exist_ok=False)
    result = {s: profile_replay(s, archive, out, manifest, summary, hashes, models) for s in ROUND_PROFILES}
    write(out / "summary.json", dict(schema="inspection_dispatch_recovery_v1",
        scope="offline synthetic neutral inspection; static CAD travel; no transport, actuation or hardware evidence",
        archive=str(archive.resolve()), archive_sha256=hashes, source_sha256=source,
        source_files_changed_since_archive=changed, runs=RUNS, policies=POLICIES,
        new_training_layouts=0, new_optimizer_updates=0, archived_training=summary["training"],
        bootstrap_unit="complete held-out layout; average repeated speeds and fixed seeds before resampling",
        bootstrap_replicates=1600, profiles=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    run(args.out, args.archive)
