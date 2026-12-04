"""Score an offline UC continue/return choice without owning dispatch or gates."""
from dataclasses import dataclass
from math import isfinite, tanh

from rl_bt.uc_return_value import QUANTIZATION_MILLI

MARGIN_WEIGHT = .20
SWITCH_MARGIN = .08
MIN_CONFIRM_MS = 500
FRESHNESS_FULL_MS = 500


def estimate_rule(frame):
    """Expected terminal gain under the two public forecasts for staying."""
    blocked, clear, now = (frame[k] for k in ("blocked_margin_milli", "clear_margin_milli",
                                             "immediate_margin_milli"))
    # Fixed reference assumptions, not estimates of the hidden true dwell time.
    risk = .80 if frame["corroborating_count"] >= 2 else .55

    def against(margin):
        return .5*(tanh(now/1500)-tanh(margin/1500)) + MARGIN_WEIGHT*tanh((now-margin)/20_000)

    return risk*against(blocked)+(1-risk)*against(clear)


def information_quality(frame, ttl_ms):
    """Coverage of distinct local reports and age of the newest complete pair."""
    if frame is None:
        return 0.
    age = frame["at_ms"] - frame["sampled_motion_ms"]
    if age < 0 or ttl_ms <= FRESHNESS_FULL_MS:
        raise ValueError("Expected a causal report and a valid TTL")
    coverage = min(2, frame["corroborating_count"])/2
    freshness = max(0., min(1., (ttl_ms-age)/(ttl_ms-FRESHNESS_FULL_MS)))
    return coverage*freshness


@dataclass
class UtilityShadow:
    blend: float = 0.
    adaptive: bool = False
    hysteresis: bool = False
    pending: tuple[int, int, int] | None = None  # epoch, first positive checkpoint, first sample

    def __post_init__(self):
        if not 0 <= self.blend <= 1:
            raise ValueError("Blend must be in [0, 1]")

    def step(self, frame, learned, *, ttl_ms):
        """A missing frame represents a gate denial or unavailable observation."""
        if frame is None:
            self.pending = None
            return dict(take=False, raw=False, reason="unavailable", blend=0.)
        at, sample, epoch = (frame[key] for key in ("at_ms", "sampled_motion_ms", "radio_epoch_ms"))
        if epoch is None or not epoch <= sample <= frame["received_motion_ms"] <= at:
            raise ValueError("Only current-epoch samples may influence arbitration")
        rule = estimate_rule(frame)
        quality = information_quality(frame, ttl_ms)
        mix = self.blend*(quality if self.adaptive else 1.) if learned is not None and isfinite(learned) else 0.
        score = rule*(1-mix) + (mix*learned if mix else 0.)
        raw = score > SWITCH_MARGIN
        urgent = (raw and rule > SWITCH_MARGIN and frame["blocked_margin_milli"] <= -QUANTIZATION_MILLI
                  and frame["immediate_margin_milli"] > QUANTIZATION_MILLI >= frame["next_margin_milli"])
        reason = "below_margin"
        take = raw
        if not raw:
            self.pending = None
        elif not self.hysteresis or urgent:
            reason = "urgent_window" if urgent else "above_margin"
        else:
            if self.pending is None or self.pending[0] != epoch:
                self.pending = (epoch, at, sample)
            _, started, first_sample = self.pending
            take = at-started >= MIN_CONFIRM_MS and sample > first_sample
            reason = "confirmed" if take else "confirming"
        return dict(take=take, raw=raw, reason=reason, blend=mix, quality=quality, rule=rule, score=score)
