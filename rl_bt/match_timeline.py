"""Offline public-field replay on an integer round clock, without a physics loop."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType


def _ms(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer number of milliseconds")
    return int(value)


def _field_name(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a nonempty field name")
    return name


@dataclass(frozen=True, slots=True)
class RoundProfile:
    duration_ms: int
    decision_period_ms: int = 500

    def __post_init__(self):
        for attr in ("duration_ms", "decision_period_ms"):
            value = _ms(getattr(self, attr), attr)
            if value == 0:
                raise ValueError(f"{attr} must be positive")
            object.__setattr__(self, attr, value)


# Match-phase duration from the saved Chinese V1.0.0 manuals, excluding setup.
ROUND_PROFILES = MappingProxyType({"ul": RoundProfile(300_000), "uc": RoundProfile(420_000)})


@dataclass(frozen=True, slots=True)
class TimedField:
    """One public observation; callers supply immutable values and a common clock."""

    at_ms: int
    name: str
    value: object
    source_ms: int | None = None

    def __post_init__(self):
        receipt = _ms(self.at_ms, "at_ms")
        _field_name(self.name)
        source = receipt if self.source_ms is None else _ms(self.source_ms, "source_ms")
        if source > receipt:
            raise ValueError("source_ms cannot be after receipt")
        object.__setattr__(self, "at_ms", receipt)
        object.__setattr__(self, "source_ms", source)


@dataclass(frozen=True, slots=True)
class Sample:
    value: object
    source_ms: int
    received_ms: int


@dataclass(frozen=True, slots=True)
class Frame:
    at_ms: int
    kind: str
    remaining_ms: int
    fields: Mapping[str, Sample]


def replay(profile: RoundProfile, events: Iterable[TimedField], *,
           ttl_ms: Mapping[str, int] | None = None, snapshot_times_ms=None) -> tuple[Frame, ...]:
    """Emit decision frames plus one terminal snapshot, without intervening ticks.

    Public updates at a timestamp precede its snapshot. Within equal receipt
    times, process earlier samples first; the freshest survives per field.
    Stale data remains in the watermark even when absent from the snapshot.
    The terminal snapshot includes same-time receipts and no further decision.
    """
    if not isinstance(profile, RoundProfile):
        raise TypeError("Expected a RoundProfile")
    if ttl_ms is not None and not isinstance(ttl_ms, Mapping):
        raise ValueError("ttl_ms must map field names to age limits")
    ages = {_field_name(k): _ms(v, "ttl_ms") for k, v in (ttl_ms or {}).items()}
    pending = tuple(events)
    if any(not isinstance(event, TimedField) for event in pending):
        raise TypeError("Expected TimedField events")
    ordered = iter(sorted(pending, key=lambda e: (e.at_ms, e.source_ms)))
    upcoming = next(ordered, None)
    recent: dict[str, Sample] = {}
    frames = []

    def snapshot(now, kind):
        nonlocal upcoming
        while upcoming is not None and upcoming.at_ms <= now:
            event = upcoming
            upcoming = next(ordered, None)
            previous = recent.get(event.name)
            if previous is not None:
                if event.source_ms < previous.source_ms:
                    continue
                if event.source_ms == previous.source_ms:
                    if event.value != previous.value:
                        raise ValueError(f"Conflicting sample for {event.name!r} at {event.source_ms} ms")
                    continue
            recent[event.name] = Sample(event.value, event.source_ms, event.at_ms)
        fields = {key: value for key, value in sorted(recent.items())
                  if key not in ages or now - value.source_ms <= ages[key]}
        return Frame(now, kind, profile.duration_ms - now, MappingProxyType(fields))

    times = (range(0, profile.duration_ms, profile.decision_period_ms) if snapshot_times_ms is None else
             sorted({_ms(t, "snapshot time") for t in snapshot_times_ms}))
    if any(t >= profile.duration_ms for t in times):
        raise ValueError("Extra snapshots must precede the nominal terminal time")
    for now in times:
        frames.append(snapshot(now, "decision"))
    frames.append(snapshot(profile.duration_ms, "terminal"))
    return tuple(frames)
