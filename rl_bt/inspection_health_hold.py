"""Offline hold/rearm gate for neutral inspection equipment health."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from rl_bt.match_timeline import Sample, _ms


def health_hold(frames, *, confirm_ms, max_age_ms):
    """Gate new tasks until distinct fresh all-clear samples span confirm_ms.

    The optional health field contains a bool from the equipment monitor. Its
    absence, expiration, or reported fault holds dispatch. A newer fault or a
    gap resets the clear interval. Public health and phase evidence are kept;
    only the derived dispatch bit may be suppressed. This is an offline choice
    gate with no motion commands and no authority to cancel in-flight tasks.
    """
    confirm_ms = _ms(confirm_ms, "confirmation interval")
    max_age_ms = _ms(max_age_ms, "health validity")
    first_clear = last_source = last_frame = None
    last_sample = None
    for frame in frames:
        now = frame.at_ms
        if last_frame is not None and now <= last_frame:
            raise ValueError("Expected increasing replay time")
        last_frame = now
        sample = frame.fields.get("equipment_clear")
        if sample is not None:
            if (not isinstance(sample, Sample) or type(sample.value) is not bool
                    or not 0 <= sample.source_ms <= sample.received_ms <= now):
                raise ValueError("Expected an aligned equipment health sample with a Boolean value")
            if last_sample is not None and (sample.source_ms < last_sample.source_ms or (
                    sample.source_ms == last_sample.source_ms and sample != last_sample)):
                raise ValueError("Equipment health stream has a stale or conflicting sample")
            last_sample = sample
        fresh_clear = (frame.kind == "decision" and sample is not None and sample.value
                       and now - sample.source_ms <= max_age_ms)
        if not fresh_clear:
            first_clear = last_source = None
        else:
            stamp = sample.source_ms
            if last_source is None or stamp - last_source > max_age_ms:
                first_clear = stamp
            last_source = stamp
        phase = frame.fields.get("phase")
        if (frame.kind == "decision" and phase is not None and phase.value == 1
                and (first_clear is None or last_source - first_clear < confirm_ms)):
            fields = {key: value for key, value in frame.fields.items() if key != "phase"}
            yield replace(frame, fields=MappingProxyType(fields))
        else:
            yield frame
