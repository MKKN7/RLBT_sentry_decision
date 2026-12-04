"""Bound a shadow confirmation wait by public time and route geometry."""
from collections.abc import Callable
from dataclasses import dataclass, field

from rl_bt.uc_return_value import OUTPOST_RATE, QUANTIZATION_MILLI, RESET_MS
from rl_bt.uc_utility_shadow import MIN_CONFIRM_MS, UtilityShadow

REPORT_PERIOD_MS = 1100  # a reference setting, never read from the replay generator
REPORT_SLACK_MS = 250
MAX_WAIT_MS = 3000


def arrival_margin(frame, arrival_ms, depart_ms):
    """Same public ledger forecast as return_forecast, at another known ETA."""
    reset = depart_ms + RESET_MS
    resumed = arrival_ms + RESET_MS if arrival_ms >= reset else reset
    end = frame["at_ms"] + frame["remaining_ms"]
    return frame["blocked_margin_milli"] + OUTPOST_RATE*max(0, end-resumed)


def window(frame, schedule, depart_ms, reserve, *, link_aware):
    """Return the predicted report-ready time and latest useful geometric checkpoint."""
    at = frame["at_ms"]
    eligible = [t for t, arrival in schedule if at+MIN_CONFIRM_MS <= t <= at+MAX_WAIT_MS
                and arrival_margin(frame, arrival, depart_ms) > QUANTIZATION_MILLI+reserve]
    ready = at+MIN_CONFIRM_MS
    if link_aware:
        # Current sample and completed XY receipt; no future cadence or delay is read.
        ready = max(ready, frame["received_motion_ms"] + REPORT_PERIOD_MS + REPORT_SLACK_MS)
    return ready, max(eligible, default=None)


@dataclass
class BudgetShadow:
    schedule: tuple[tuple[int, int], ...]  # precomputed (checkpoint time, return arrival)
    depart_ms: int
    reserve: int
    blend: float = 0.
    link_aware: bool = True
    timeout_return: bool = True
    wait_gate: Callable | None = None
    _base: UtilityShadow = field(init=False)
    _pending: tuple[int, int, int, int] | None = field(init=False, default=None)
    # pending: epoch, first positive time, first sample, immutable expiry

    def __post_init__(self):
        if (self.reserve < 0 or any(t <= self.depart_ms or arrival <= t for t, arrival in self.schedule)
                or any(b[0] <= a[0] for a, b in zip(self.schedule, self.schedule[1:]))):
            raise ValueError("Expected a nonnegative reserve and an ordered route schedule")
        self._base = UtilityShadow(self.blend, adaptive=True)

    def step(self, frame, learned, *, ttl_ms):
        decision = self._base.step(frame, learned, ttl_ms=ttl_ms)
        if not decision["raw"]:
            self._pending = None
            return decision
        at, stamp, epoch = (frame[k] for k in ("at_ms", "sampled_motion_ms", "radio_epoch_ms"))
        ready, latest = window(frame, self.schedule, self.depart_ms, self.reserve, link_aware=self.link_aware)
        decision.update(ready_ms=ready, latest_ms=latest)

        def finish(take, reason):
            self._pending = None
            return dict(decision, take=take, reason=reason)

        if self._pending is not None:
            ep, started, first, deadline = self._pending
            if ep != epoch:
                self._pending = None
            elif stamp > first and at-started >= MIN_CONFIRM_MS:
                return finish(True, "budget_confirmed")
            elif at >= deadline or latest is None or decision["reason"] == "urgent_window":
                return finish(self.timeout_return, "budget_expired" if self.timeout_return else "budget_unconfirmed")
            else:
                return dict(decision, take=False, reason="budget_pending", deadline_ms=deadline)

        if decision["reason"] == "urgent_window" or frame["corroborating_count"] >= 2:
            return finish(True, "urgent_window" if decision["reason"] == "urgent_window" else "already_confirmed")
        if latest is None or ready > latest:
            return finish(True, "budget_insufficient")
        if self.wait_gate is not None:
            allowed, evidence = self.wait_gate(frame, ready, latest)
            decision["wait_evidence"] = evidence
            if not allowed:
                return finish(True, "confirmation_unlikely")
        self._pending = (epoch, at, stamp, latest)
        return dict(decision, take=False, reason="budget_started", deadline_ms=latest)
