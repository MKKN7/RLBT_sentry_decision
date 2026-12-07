"""Synthetic 0x0001 receipts for neutral inspection dispatch comparisons."""
from __future__ import annotations

from dataclasses import replace
from struct import Struct
from types import MappingProxyType

from rl_bt.match_timeline import ROUND_PROFILES, Frame, Sample
from rl_bt.offline_referee_clock import ClockReceipt, DEFAULT_MAX_AGE_MS, replay_clock
from rl_bt.referee_protocol import PROTOCOL_VERSION


_MODES = ("healthy", "release_outage", "idle_outage")
_FORMAT = {"ul": (4, "little"), "uc": (1, "big")}
_WAVES = ((2, -1_000), (6, 2_000))
_IDLE_OFFSET_MS = 20_000
_PUBLISH_MS = 1_000
_OUTAGE_MS = 12_000
_DELAY_MS = (0, 120, 250, 300, 100)


def _inspection_phase(frame: Frame) -> Frame:
    """Adapt the public phase to the existing neutral simulator's start gate."""
    sample = frame.fields.get("game_progress")
    if sample is None:
        return frame
    phase = Sample(int(sample.value == 4), sample.source_ms, sample.received_ms)
    return replace(frame, fields=MappingProxyType({**frame.fields, "phase": phase}))


def make_clock(profile: str, mode: str) -> tuple[tuple[Frame, ...], dict]:
    """Build a deterministic byte fixture and return the decoded replay frames.

    The two fault modes omit equal numbers of nominal packets around the same
    wave indices. During each omission, a duplicate, an older sample, and an
    unaligned packet arrive; none can extend the last observed sample's life.
    """
    if not isinstance(profile, str) or profile not in _FORMAT:
        raise ValueError("Expected an explicit ul or uc inspection profile")
    if mode not in _MODES:
        raise ValueError("Unknown inspection clock mode")
    duration = ROUND_PROFILES[profile].duration_ms
    game_type, byte_order = _FORMAT[profile]
    session = f"inspection-{profile}-{mode}"
    pack = Struct(("<" if byte_order == "little" else ">") + "BHQ").pack

    def receipt(received, sampled, *, phase=4, remaining=None, ntp=0):
        if remaining is None:
            remaining = (duration - sampled) // _PUBLISH_MS
        return ClockReceipt(session, pack(phase << 4 | game_type, remaining, ntp), received, sampled)

    offset = _IDLE_OFFSET_MS if mode == "idle_outage" else 0
    suppressed = []
    if mode != "healthy":
        for index, onset in _WAVES:
            start = duration * index // 8 + offset + onset
            suppressed.append((start, start + _OUTAGE_MS))
    records = [receipt(t + _DELAY_MS[(t // _PUBLISH_MS) % len(_DELAY_MS)], t)
               for t in range(0, duration, _PUBLISH_MS)
               if not any(start <= t < end for start, end in suppressed)]
    nominal_count = len(records)
    anomalies = []
    for start, _ in suppressed:
        primary = start - _PUBLISH_MS
        duplicate = receipt(start + 4_000, primary)
        delayed = receipt(start + 6_000, primary - _PUBLISH_MS)
        unaligned = receipt(start + 8_000, None, remaining=(duration - start) // _PUBLISH_MS, ntp=1760000000)
        for kind, row in (("duplicate", duplicate), ("delayed_older", delayed), ("unaligned", unaligned)):
            records.append(row)
            anomalies.append(dict(kind=kind, received_ms=row.received_ms, sampled_ms=row.sampled_ms))
    records.append(receipt(duration, duration, phase=5, remaining=0))
    public = replay_clock(records, profile=profile, session_id=session, protocol_version=PROTOCOL_VERSION,
                          byte_order=byte_order)
    audit = dict(session_id=session, protocol_version=PROTOCOL_VERSION, game_type=game_type,
                 byte_order_fixture=byte_order, nominal_publish_period_ms=_PUBLISH_MS,
                 nominal_delay_cycle_ms=_DELAY_MS,
                 max_sample_age_ms=DEFAULT_MAX_AGE_MS, nominal_running_receipts=nominal_count,
                 packet_omissions_ms=suppressed, anomaly_receipts=anomalies, total_receipts=len(records))
    return tuple(map(_inspection_phase, public)), audit
