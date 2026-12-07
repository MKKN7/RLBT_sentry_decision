"""Run and verify complete batched rounds of synthetic inspection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from rl_bt.inspection_round_batch import Course, PHASE, SERVICE_MS, simulate
from rl_bt.match_timeline import ROUND_PROFILES, TimedField, replay


SITES, TASKS, LANES = 16, 24, 2048
TTL_MS = 1250
OUTAGES = ((70_000, 82_000), (220_000, 232_000))
SEEDS = {"ul": 79101, "uc": 79109}


def fixture(profile, seed, size=LANES):
    rng = np.random.default_rng(seed)
    origin = rng.integers(SITES, size=size)
    tasks = rng.integers(SITES, size=(size, TASKS))
    slices = np.arange(TASKS) * profile.duration_ms // TASKS
    release = slices[None, :] + 500 * rng.integers(0, 12, size=(size, TASKS))
    deadline = np.minimum(profile.duration_ms, release + 500 * rng.integers(12, 65, size=release.shape))
    reward = rng.integers(1, 10, size=release.shape)
    offsets = np.abs(np.arange(SITES)[:, None] - np.arange(SITES))
    travel = np.where(offsets, 500 + 750 * np.minimum(offsets, SITES - offsets), 0)
    return Course(origin, tasks, release, deadline, reward, travel)


def timeline(profile, interrupted):
    events = [TimedField(t, "phase", 1) for t in range(0, profile.duration_ms, 1000)
              if not interrupted or not any(start <= t < end for start, end in OUTAGES)]
    if interrupted:
        for start, _ in OUTAGES:
            # Replay a previously accepted packet late; it must not refresh TTL.
            events.append(TimedField(start + 4000, "phase", 1, source_ms=start - 1000))
    events.append(TimedField(profile.duration_ms, "phase", 0))
    return replay(profile, events, ttl_ms={"phase": TTL_MS})


def frame_gate(frames):
    status = [PHASE.project(f) for f in frames[:-1]]
    unknown = np.array([not x.known[0] for x in status], dtype=bool)
    return unknown


def count_starts(values, timestamps):
    return int(np.isin(values, timestamps).sum())


def verify(profile, course, frames, result):
    """Reconstruct every accepted task from its causal lane position and table."""
    started, finished = result["started_at"], result["finished_at"]
    take = started >= 0
    assert np.array_equal(take, finished >= 0)
    assert np.array_equal(take.sum(1), result["completed"])
    assert np.array_equal((course.reward * take).sum(1), result["reward"])
    assert np.all(started[take] % profile.decision_period_ms == 0)
    assert np.all(started[take] >= course.release_ms[take])
    assert np.all(finished[take] <= np.minimum(course.deadline_ms, profile.duration_ms)[take])
    assert np.all(started[take] < profile.duration_ms)
    order = np.argsort(np.where(take, started, np.iinfo(np.int64).max), axis=1)
    times = np.take_along_axis(started, order, axis=1)
    ends = np.take_along_axis(finished, order, axis=1)
    visits = np.take_along_axis(course.tasks, order, axis=1)
    previous = np.column_stack((course.origin, visits[:, :-1]))
    present = times >= 0
    assert np.all(ends[present] - times[present] == (course.travel_ms[previous, visits] + SERVICE_MS)[present])
    assert np.all((times[:, 1:] >= ends[:, :-1])[present[:, 1:]])
    unknown = frame_gate(frames)
    at = np.array([f.at_ms for f in frames[:-1]])
    assert count_starts(started, at[unknown]) == 0
    return unknown, at


def evaluate():
    out = {}
    for name, profile in ROUND_PROFILES.items():
        course = fixture(profile, SEEDS[name])
        healthy, interrupted = (timeline(profile, dropout) for dropout in (False, True))
        control, lost = (simulate(profile, frames, course) for frames in (healthy, interrupted))
        assert not verify(profile, course, healthy, control)[0].any()
        unknown, at = verify(profile, course, interrupted, lost)
        expect = np.zeros_like(unknown)
        recovery = []
        for start, end in OUTAGES:
            last = start - 1000
            window = (at > last + TTL_MS) & (at < end)
            expect |= window
            resumed = count_starts(lost["started_at"], [end])
            assert resumed > 0
            if start == OUTAGES[0][0]:
                first_unknown = at[window][0]
                before = lambda row: np.where(row["started_at"] < first_unknown, row["started_at"], -1)
                np.testing.assert_array_equal(before(control), before(lost))
            completed = int(((lost["finished_at"] > last + TTL_MS) & (lost["finished_at"] < end)).sum())
            assert completed > 0
            recovery.append(dict(first_unknown_ms=int(at[window][0]), recovered_ms=end,
                                 dispatched_on_recovery=resumed, in_flight_finishes_while_unknown=completed))
        np.testing.assert_array_equal(unknown, expect)
        assert int(lost["blocked"].sum()) > 0
        values = {}
        for key, result in (("healthy", control), ("outage", lost)):
            stable = {k: v.tolist() for k, v in result.items()}
            values[key] = dict(completions=int(result["completed"].sum()), reward=int(result["reward"].sum()),
                blocked_eligible_decisions=int(result["blocked"].sum()),
                trace_sha256=hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
        out[name] = dict(duration_ms=profile.duration_ms, seed=SEEDS[name], lanes=LANES,
            decisions=len(at), terminal_frames=1, decision_lane_steps=len(at) * LANES,
            unknown_frames=int(unknown.sum()), dispatches_while_unknown=0, recovery=recovery, outcomes=values)
    return dict(scope="synthetic non-adversarial inspection; only UL/UC time profiles",
                sites=SITES, tasks=TASKS, injected_outages_ms=OUTAGES, ttl_ms=TTL_MS, profiles=out)


def benchmark():
    measurements = {}
    for name, profile in ROUND_PROFILES.items():
        frames = timeline(profile, True)
        for size in (128, 512, 2048):
            course = fixture(profile, SEEDS[name], size)
            simulate(profile, frames, course)
            runs = []
            for _ in range(3):
                start = perf_counter()
                simulate(profile, frames, course)
                runs.append(perf_counter() - start)
            count = (len(frames) - 1) * size
            measurements[f"{name}_{size}"] = dict(lanes=size, decision_lane_steps=count, seconds=runs,
                median_steps_per_second=float(count / np.median(runs)))
    return dict(scope="NumPy inspection step + shared phase projection; excludes fixture creation and model/PPO",
                machine=platform.machine(), numpy_version=np.__version__, measurements=measurements)


def write(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timing-out", type=Path)
    options = parser.parse_args()
    write(options.out, evaluate())
    if options.timing_out:
        write(options.timing_out, benchmark())
