"""Vectorized neutral inspection on a shared offline decision clock."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_bt.match_observation import ObservationSchema
from rl_bt.match_timeline import RoundProfile


SERVICE_MS = 500
PHASE = ObservationSchema(("phase",))


@dataclass(frozen=True, slots=True)
class Course:
    """One task table per layout; travel costs are shared and already computed."""

    origin: np.ndarray
    tasks: np.ndarray
    release_ms: np.ndarray
    deadline_ms: np.ndarray
    reward: np.ndarray
    travel_ms: np.ndarray

    def __post_init__(self):
        for name in ("origin", "tasks", "release_ms", "deadline_ms", "reward", "travel_ms"):
            raw = np.asarray(getattr(self, name))
            if raw.dtype.kind not in "iu" or np.any(raw > np.iinfo(np.int32).max):
                raise ValueError(f"{name} requires integer values within the course range")
            x = raw.astype(np.int64, copy=True)
            x.flags.writeable = False
            object.__setattr__(self, name, x)
        n, k = self.tasks.shape if self.tasks.ndim == 2 else (0, 0)
        if not n or not k or self.origin.shape != (n,) or any(
            a.shape != (n, k) for a in (self.release_ms, self.deadline_ms, self.reward)
        ):
            raise ValueError("Expected nonempty aligned task tables and origins")
        travel = self.travel_ms
        if travel.ndim != 2 or not len(travel) or travel.shape != (len(travel), len(travel)):
            raise ValueError("Expected a square travel table")
        if (np.any(travel < -1) or np.any(travel.diagonal() != 0)
                or np.any(self.tasks < 0) or np.any(self.tasks >= len(travel))
                or np.any(self.origin < 0) or np.any(self.origin >= len(travel))
                or np.any(self.release_ms < 0) or np.any(self.deadline_ms < self.release_ms)
                or np.any(self.reward < 0)):
            raise ValueError("Invalid travel cost, site, task window, or reward")


def simulate(profile: RoundProfile, frames, course: Course, *, choose=None):
    """Run earliest finish or let a callback rank multiple legal tasks.

    A synthetic phase bit guards new starts. A missing or closed bit cannot
    cancel work already started. Completion credits use actual planned finish
    time even if the next observation lands later.

    The callback sees only free lanes with at least two legal tasks. Its
    task arrays are redacted outside the mask and the result is checked.
    """
    ticks = range(0, profile.duration_ms, profile.decision_period_ms)
    frames = tuple(frames)
    if len(frames) != len(ticks) + 1:
        raise ValueError("Expected every decision frame and one terminal frame")
    lanes, width = course.tasks.shape
    ids = np.arange(lanes)
    positions = course.origin.copy()
    active = np.full(lanes, -1, dtype=np.int64)
    busy_until = np.full_like(active, -1)
    started = np.full((lanes, width), -1, dtype=np.int64)
    finished = np.full_like(started, -1)
    completed, reward, dispatches, blocked = np.zeros((4, lanes), dtype=np.int64)
    deadline = np.minimum(course.deadline_ms, profile.duration_ms)

    for index, frame in enumerate(frames):
        terminal = index == len(ticks)
        now = profile.duration_ms if terminal else ticks[index]
        if (frame.at_ms != now or frame.kind != ("terminal" if terminal else "decision")
                or frame.remaining_ms != profile.duration_ms - now):
            raise ValueError("Frame does not match the requested course clock")
        done = ids[(active >= 0) & (busy_until <= now)]
        job = active[done]
        finished[done, job] = busy_until[done]
        positions[done] = course.tasks[done, job]
        reward[done] += course.reward[done, job]
        completed[done] += 1
        active[done] = -1
        if terminal:
            break

        free = ids[active < 0]
        costs = course.travel_ms[positions[free, None], course.tasks[free]]
        finish = now + costs + SERVICE_MS
        legal = (started[free] < 0) & (course.release_ms[free] <= now) & (costs >= 0) & (finish <= deadline[free])
        phase = PHASE.project(frame)
        accepted = legal.any(1)
        if not phase.known[0] or phase.values[0] != 1.:
            blocked[free[accepted]] += 1
            continue

        next_job = np.where(legal, finish, np.iinfo(np.int64).max).argmin(1)
        if choose is not None:
            multi = legal.sum(1) > 1
            if multi.any():
                select = free[multi]
                mask = legal[multi]

                def public(array):
                    return np.where(mask, array[select], 0)

                choice = np.asarray(choose(select, now, positions[select], public(course.tasks),
                    public(course.release_ms), public(deadline), public(course.reward), mask))
                if (choice.shape != (len(select),) or choice.dtype.kind not in "iu"
                        or np.any(choice < 0) or np.any(choice >= width)
                        or not np.all(mask[np.arange(len(select)), choice])):
                    raise ValueError("Selector returned an illegal task")
                next_job[multi] = choice
        lane, job = free[accepted], next_job[accepted]
        active[lane] = job
        busy_until[lane] = finish[accepted, job]
        started[lane, job] = now
        dispatches[lane] += 1

    if np.any(active >= 0) or not np.array_equal(completed, dispatches):
        raise AssertionError("All accepted tasks must complete by the terminal frame")
    return dict(completed=completed, reward=reward, dispatches=dispatches, blocked=blocked,
                started_at=started, finished_at=finished)
