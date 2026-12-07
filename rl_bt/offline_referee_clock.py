"""Expose only the V1.0.0 match clock in a single-session offline replay."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

from rl_bt.match_referee_adapter import game_status_events
from rl_bt.match_timeline import Frame, ROUND_PROFILES, replay
from rl_bt.referee_protocol import PROTOCOL_VERSION, SUPPORTED_PAYLOAD_LENGTHS


FIELDS = ("game_type", "game_progress", "stage_remaining_s")
DEFAULT_MAX_AGE_MS = 1500


def _nonnegative_ms(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _session(value):
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True, slots=True)
class ClockReceipt:
    """One upstream-verified 0x0001 payload with externally aligned times.

    A missing sampled_ms denotes unavailable alignment, even when the packet
    has nonzero raw NTP bytes. Neither receipt time nor NTP fills that gap.
    """

    session_id: str
    payload: bytes
    received_ms: int
    sampled_ms: int | None

    def __post_init__(self):
        if not _session(self.session_id):
            raise ValueError("Expected a nonempty session ID")
        if not isinstance(self.payload, bytes) or len(self.payload) != SUPPORTED_PAYLOAD_LENGTHS[0x0001]:
            raise ValueError("Expected 11 immutable bytes from a verified 0x0001 payload")
        if not _nonnegative_ms(self.received_ms):
            raise ValueError("Expected nonnegative received_ms")
        if self.sampled_ms is not None and (
            not _nonnegative_ms(self.sampled_ms) or self.sampled_ms > self.received_ms
        ):
            raise ValueError("Expected sampled_ms no later than receipt")


def replay_clock(receipts: Iterable[ClockReceipt], *, profile: str, session_id: str,
                 protocol_version: str, byte_order: str,
                 max_age_ms: int = DEFAULT_MAX_AGE_MS) -> tuple[Frame, ...]:
    """Replay the approved trio, expiring all fields from the same sample time."""
    if not isinstance(profile, str) or profile not in ROUND_PROFILES:
        raise ValueError("Expected an explicit ul or uc profile")
    if not _session(session_id):
        raise ValueError("Expected a nonempty session ID")
    if protocol_version != PROTOCOL_VERSION:
        raise ValueError("Unsupported protocol version for offline clock")
    if byte_order not in ("little", "big"):
        raise ValueError("Expected an explicit validated byte_order")
    if not _nonnegative_ms(max_age_ms):
        raise ValueError("Expected nonnegative max_age_ms")
    events = []
    for row in receipts:
        if not isinstance(row, ClockReceipt):
            raise TypeError("Expected ClockReceipt records from a verified archive")
        if row.session_id != session_id:
            raise ValueError("Clock receipt belongs to a different session")
        if row.sampled_ms is None:
            continue
        events.extend(game_status_events(row.payload, profile=profile, byte_order=byte_order,
                                        received_ms=row.received_ms, sampled_ms=row.sampled_ms))
    return replay(ROUND_PROFILES[profile], events, ttl_ms=dict.fromkeys(FIELDS, max_age_ms))


def observe_clock(frame: Frame) -> dict:
    """Project a replay frame without substituting the synthetic round clock."""
    if not isinstance(frame, Frame):
        raise TypeError("Expected an offline replay Frame")
    samples = tuple(frame.fields.get(k) for k in FIELDS)
    if any(s is not None for s in samples) and (
        any(s is None for s in samples) or len({(s.source_ms, s.received_ms) for s in samples}) != 1
    ):
        raise ValueError("Clock fields must come from one complete packet")
    sample = samples[0]
    return dict(at_ms=frame.at_ms, kind=frame.kind, replay_remaining_ms=frame.remaining_ms,
                **{k: s.value if s is not None else None for k, s in zip(FIELDS, samples, strict=True)},
                known={k: sample is not None for k in FIELDS},
                sampled_ms=sample.source_ms if sample is not None else None,
                age_ms=frame.at_ms - sample.source_ms if sample is not None else None)
