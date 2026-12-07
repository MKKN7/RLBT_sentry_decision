"""Offline match telemetry and scoring contracts, separate from policy training."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

from rl_bt.match_observation import ObservationSchema
from rl_bt.match_timeline import Frame, ROUND_PROFILES, Sample, TimedField, replay
from rl_bt.ul_rules import ul_match_outcome

ROSTERS = MappingProxyType({"ul": (1, 3, 7), "uc": (1, 3, 4, 7)})
RUNE_OPPORTUNITIES_MS = (("small", (0, 90_000)), ("large", (180_000, 255_000, 330_000)))
STRUCTURES = ("ally_base_hp", "other_base_hp", "outpost_r_hp", "outpost_b_hp")
UC_POSITION_FIELDS = ("r_outpost_position_control", "b_outpost_position_control",
                      "r_base_position_control", "b_base_position_control")
RUNE_FIELDS = ("own_small_rune_state", "own_large_rune_state", "own_rune_available")
COMMON_FIELDS = ("phase", "remaining_s", "own_hp", "own_max_hp", "ally_control", "other_control", "damage_diff")


@dataclass(frozen=True, slots=True)
class Outcome:
    done: bool
    winner: int | None  # 0 red, 1 blue, None if unresolved or a draw
    reason: str


def _pair(values):
    a = tuple(values)
    if len(a) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in a):
        raise ValueError("Require two nonnegative integer team values")
    return a


def scoreboard(profile, *, elapsed_ms, control, damage, remaining_hp, base_hp=None):
    """Official ordering only; callers supply authoritative settlement totals."""
    p = ROUND_PROFILES[profile]
    if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, Integral) or not 0 <= elapsed_ms <= p.duration_ms:
        raise ValueError("Elapsed time outside the round")
    left = p.duration_ms - elapsed_ms
    control, damage, remaining_hp = map(_pair, (control, damage, remaining_hp))
    if profile == "ul":
        if base_hp is not None:
            raise ValueError("UL does not settle UC base HP")
        out = ul_match_outcome(remaining_s=left/1000., control=control,
                               team_attack_damage=damage, team_remaining_hp=remaining_hp)
        return Outcome(out.done, out.winner, out.reason)
    if base_hp is None:
        raise ValueError("UC outcome requires both base HP values")
    hp = _pair(base_hp)
    if 0 in hp:
        if hp[0] == hp[1]:
            return Outcome(True, None, "simultaneous_base_zero_requires_referee_reconciliation")
        return Outcome(True, int(hp[1] > hp[0]), "base_destroyed")
    if left:
        return Outcome(False, None, "running")
    for name, totals in (("control", control), ("damage", damage), ("remaining_hp", remaining_hp)):
        if totals[0] != totals[1]:
            return Outcome(True, int(totals[1] > totals[0]), name)
    return Outcome(True, None, "draw")


def rune_opportunities(elapsed_ms):
    """Cumulative opportunities GRANTED by the clock (§5.6.3), not attempts left."""
    if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, Integral) or not 0 <= elapsed_ms <= 420_000:
        raise ValueError("Expected elapsed UC round milliseconds")
    return tuple(bisect_right(boundaries, elapsed_ms) for _, boundaries in RUNE_OPPORTUNITIES_MS)


def fields(profile):
    roster = ROSTERS[profile]
    common = COMMON_FIELDS + tuple(f"ally_{slot}_hp" for slot in roster)
    if profile == "ul":
        return common + ("own_supply_active", "r_highland_control", "b_highland_control", "center_control"), ()
    pos = tuple(f"ally_{slot}_{axis}" for slot in roster if slot != 7 for axis in ("x", "y"))
    radio = tuple(f"other_{slot}_{key}" for slot in roster for key in ("x", "y", "hp"))
    return common + pos + STRUCTURES + UC_POSITION_FIELDS + RUNE_FIELDS, radio


def match_frames(profile, regular: Iterable[TimedField], *, radio=(), lock_events=(),
                 regular_ttl_ms: Mapping[str, int], radio_ttl_ms=None, snapshot_times_ms=None):
    """Project explicitly sourced telemetry with separate normal/radio visibility.

    Lock events are normalized receiver observations, not a decode or RF model.
    All sample times must use the same round clock. Losing lock invalidates
    the whole prior radio epoch; a new epoch needs newly sampled reports.
    """
    p = ROUND_PROFILES[profile]
    regular_keys, radio_keys = fields(profile)
    core, external, link = tuple(regular), tuple(radio), tuple(lock_events)
    if any(e.name not in regular_keys for e in core) or any(e.name not in radio_keys for e in external):
        raise ValueError("Field is not allowed for this source or profile")
    if profile == "ul" and (external or link or radio_ttl_ms is not None):
        raise ValueError("UL has no UC information-wave feed")
    if set(regular_ttl_ms) - set(regular_keys) or any(e.name not in regular_ttl_ms for e in core):
        raise ValueError("Set an explicit sample-age limit for every regular field used")
    times = None if snapshot_times_ms is None else tuple(snapshot_times_ms)
    sample = replay(p, core, ttl_ms=regular_ttl_ms, snapshot_times_ms=times)
    if profile == "ul":
        return sample
    if external and (type(radio_ttl_ms) is not int or radio_ttl_ms <= 0):
        raise ValueError("Radio sample-age limit is required and must be positive")
    if any(e.name != "radio_locked" or type(e.value) is not bool or e.source_ms != e.at_ms for e in link):
        raise ValueError("Lock transitions must be local, timestamped receiver events")
    lock_times = [e.at_ms for e in link]
    if any(b <= a for a, b in zip(lock_times, lock_times[1:])):
        raise ValueError("Lock transitions must have unique increasing timestamps")
    epochs = []
    previous = None
    start = None
    for t, e in zip(lock_times, link, strict=True):
        if e.value and previous is not True:
            start = t
        if not e.value:
            start = None
        epochs.append(start)
        previous = e.value

    def epoch(now):
        k = bisect_right(lock_times, now)-1
        return None if k < 0 else epochs[k]

    accepted = tuple(e for e in external if (start := epoch(e.at_ms)) is not None and e.source_ms >= start)
    broadcast = replay(p, accepted, ttl_ms={k: radio_ttl_ms for k in radio_keys} if external else {},
                       snapshot_times_ms=times)
    results = []
    for normal, decoded in zip(sample, broadcast, strict=True):
        now = normal.at_ms
        k = bisect_right(lock_times, now)-1
        start = epoch(now)
        visible = dict(normal.fields)
        if k >= 0:
            visible["radio_locked"] = Sample(link[k].value, link[k].source_ms, link[k].at_ms)
        if start is not None:
            visible.update({key: v for key, v in decoded.fields.items() if v.source_ms >= start})
        small, large = rune_opportunities(now)
        for name, value in (("small_opportunities_granted", small), ("large_opportunities_granted", large)):
            visible[name] = Sample(value, now, now)
        results.append(Frame(now, normal.kind, normal.remaining_ms, MappingProxyType(visible)))
    return tuple(results)


def observation_schema(profile):
    regular, radio = fields(profile)
    if profile == "ul":
        return ObservationSchema(regular)
    return ObservationSchema(regular + ("small_opportunities_granted", "large_opportunities_granted",
                                         "radio_locked") + radio)
