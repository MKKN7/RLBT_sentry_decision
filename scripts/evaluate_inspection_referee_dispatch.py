"""Compare fixed inspection rankers under equal-length synthetic match-clock outages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rl_bt.inspection_referee_replay import make_clock
from rl_bt.inspection_round_batch import simulate
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.match_timeline import ROUND_PROFILES
from scripts import train_inspection_round_ppo as frozen
from scripts.report_inspection_round_batch import verify, write


MODES = ("healthy", "release_outage", "idle_outage")
POLICIES = ("earliest", "three_step", *(f"ppo_{seed}" for seed in frozen.SEEDS))
SEEDS = {"ul": 79601, "uc": 79603}
N_LAYOUT = 3072
BOOTSTRAP_SEED_OFFSET = 400_000
TRAINING_ARCHIVE = Path("runs/inspection_round_ppo_20261122")


def load_frozen(checkpoints):
    manifest_path = checkpoints / "manifest.json"
    summary_path = checkpoints / "summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if manifest != summary["manifest"] or tuple(manifest["seeds"]) != frozen.SEEDS:
        raise ValueError("Checkpoint archive and evaluation model set do not match")
    root = Path(__file__).resolve().parents[1]
    for name, expected in manifest["source_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Archived inspection source changed: {name}")
    models, hashes = {}, {}
    for seed in frozen.SEEDS:
        relative = f"seed_{seed}/final.pt"
        path = checkpoints / relative
        hashes[relative] = sha256(path)
        if hashes[relative] != summary["training"][str(seed)]["checkpoint_sha256"]:
            raise ValueError(f"Frozen model hash mismatch: {relative}")
        model = frozen.Ranker()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models[f"ppo_{seed}"] = model.eval()
    return models, dict(manifest_sha256=sha256(manifest_path), summary_sha256=sha256(summary_path),
                        checkpoint_sha256=hashes)


def compute_windows(frames, known, opened):
    times = np.array([frame.at_ms for frame in frames], dtype=np.int64)
    boundary = np.flatnonzero(np.diff(np.r_[False, ~known[:-1], False]))
    return tuple((int(times[a]), int(times[b]), bool(opened[b])) for a, b in zip(boundary[::2], boundary[1::2], strict=True))


def run_profile(name, profile, models, out):
    course = frozen.waves(profile, SEEDS[name], N_LAYOUT)
    trace = {k: [] for k in ("started_at", "finished_at", "points", "blocked", "phase_known",
                            "phase_open", "sampled_ms", "received_ms", "stage_remaining_s")}
    result = {}
    for mode in MODES:
        frames, fixture_audit = make_clock(name, mode)
        samples = [frame.fields.get("phase") for frame in frames]
        known = np.array([sample is not None for sample in samples])
        opened = np.array([sample is not None and sample.value == 1 for sample in samples])
        frames_at = np.array([frame.at_ms for frame in frames])
        windows = compute_windows(frames, known, opened)
        if not known[-1] or opened[-1] or frames[-1].kind != "terminal":
            raise AssertionError("Expected observed settlement at terminal")
        trace["phase_known"].append(known)
        trace["phase_open"].append(opened)
        trace["sampled_ms"].append(np.array([sample.source_ms if sample is not None else -1 for sample in samples]))
        trace["received_ms"].append(np.array([sample.received_ms if sample is not None else -1 for sample in samples]))
        trace["stage_remaining_s"].append(np.array([frame.fields["stage_remaining_s"].value if seen else -1
                                                      for frame, seen in zip(frames, known, strict=True)]))
        runs = {"earliest": simulate(profile, frames, course),
                "three_step": simulate(profile, frames, course, choose=frozen.as_rule(profile, course.travel_ms))}
        runs.update({key: frozen.rollout(profile, frames, course, model)[0] for key, model in models.items()})
        metrics = {}
        for key, row in runs.items():
            verify(profile, course, frames, row)
            starts, ends = row["started_at"], row["finished_at"]
            seen = opened[:-1][np.maximum(starts, 0) // profile.decision_period_ms]
            if not (seen | (starts < 0)).all():
                raise AssertionError("New dispatch without a known open phase")
            per_window = []
            for first, resume, reopened in windows:
                complete = ((starts >= 0) & (starts < first) & (ends >= first) & (ends < resume)).sum()
                per_window.append(dict(first_unknown_ms=first, next_known_ms=resume, reopened=reopened,
                    existing_completions_while_unknown=int(complete),
                    recovery_starts=int((starts == resume).sum()) if reopened else 0))
            metrics[key] = dict(mean_points=float(row["reward"].mean()),
                mean_completed=float(row["completed"].mean()), blocked_eligible_ticks=int(row["blocked"].sum()),
                actor_choices=row.get("actor_choices"), windows=per_window)
        for field, column in (("started_at", "started_at"), ("finished_at", "finished_at"),
                              ("points", "reward"), ("blocked", "blocked")):
            trace[field].append(np.stack([runs[key][column] for key in POLICIES]))
        result[mode] = dict(clock=fixture_audit, unknown_decisions=int((~known[:-1]).sum()),
            releases_during_unknown=int(np.isin(course.release_ms, frames_at[~known]).sum()), policies=metrics)
        if windows:
            early = windows[0][0]
            baseline = trace["started_at"][0]
            np.testing.assert_array_equal(np.where(baseline < early, baseline, -1),
                                          np.where(trace["started_at"][-1] < early, trace["started_at"][-1], -1))
    if result["healthy"]["unknown_decisions"] or result["release_outage"]["unknown_decisions"] <= 0:
        raise AssertionError("Expected healthy and disrupted schedules")
    if result["release_outage"]["unknown_decisions"] != result["idle_outage"]["unknown_decisions"]:
        raise AssertionError("Exposure to unknown frames must be matched")
    if result["idle_outage"]["releases_during_unknown"] or not result["release_outage"]["releases_during_unknown"]:
        raise AssertionError("Outage slots are not isolated by wave timing")

    points = np.asarray(trace["points"])
    ppo = points[:, 2:].mean(1)
    by_policy = dict(zip(POLICIES, points.transpose(1, 0, 2), strict=True))
    by_policy["mean_ppo"] = ppo

    def compare(delta):
        return frozen.paired(delta, np.random.default_rng(SEEDS[name] + BOOTSTRAP_SEED_OFFSET))

    contrasts = dict(ppo_vs_three_step={key: compare(ppo[i] - points[i, 1]) for i, key in enumerate(MODES)},
        ppo_vs_earliest={key: compare(ppo[i] - points[i, 0]) for i, key in enumerate(MODES)},
        ppo_gap_change_under_release_outage=compare((ppo[1] - points[1, 1]) - (ppo[0] - points[0, 1])),
        release_vs_healthy={key: compare(x[1] - x[0]) for key, x in by_policy.items()},
        idle_vs_healthy={key: compare(x[2] - x[0]) for key, x in by_policy.items()},
        release_vs_idle={key: compare(x[1] - x[2]) for key, x in by_policy.items()})
    path = out / f"{name}.npz"
    np.savez_compressed(path, **{k: np.stack(v) for k, v in trace.items()}, frame_at_ms=frames_at,
        mode_names=MODES, policy_names=POLICIES, origin=course.origin, tasks=course.tasks,
        release_ms=course.release_ms, deadline_ms=course.deadline_ms, reward=course.reward, travel_ms=course.travel_ms)
    return dict(by_mode=result, contrasts=contrasts, trace_sha256=sha256(path))


def run(out, checkpoints):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, model_sources = load_frozen(checkpoints)
    root = Path(__file__).resolve().parents[1]
    paths = ("scripts/evaluate_inspection_referee_dispatch.py", "scripts/train_inspection_round_ppo.py",
             "scripts/report_inspection_round_batch.py", "rl_bt/match_timeline.py", "rl_bt/match_observation.py",
             "rl_bt/match_referee_adapter.py", "rl_bt/offline_referee_clock.py", "rl_bt/referee_protocol.py",
             "rl_bt/inspection_referee_replay.py", "rl_bt/inspection_round_batch.py",
             "rl_bt/inspection_round_rule.py", "rl_bt/inspection_grouped_dataset.py")
    manifest = dict(scope="synthetic neutral inspection only; aligned 0x0001 fixtures; no transport or control",
        checkpoints=model_sources, modes=MODES, policies=POLICIES, training_updates=0,
        layouts_per_profile=N_LAYOUT, layout_seeds=SEEDS, bootstrap_replicates=1600,
        bootstrap_seed_offset=BOOTSTRAP_SEED_OFFSET, bootstrap_unit="shared complete layout; PPO averaged before resampling",
        source_sha256={p: sha256(root / p) for p in paths})
    out.mkdir(parents=True, exist_ok=False)
    write(out / "manifest.json", manifest)
    profiles = {}
    for name, profile in ROUND_PROFILES.items():
        profiles[name] = run_profile(name, profile, models, out)
        print(f"{name}: {N_LAYOUT} paired layouts across {len(MODES)} schedules", flush=True)
    write(out / "summary.json", dict(manifest=manifest, profiles=profiles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoints", type=Path, default=TRAINING_ARCHIVE)
    args = parser.parse_args()
    run(args.out, args.checkpoints)
