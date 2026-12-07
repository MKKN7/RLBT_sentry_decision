"""Confirm an offline inspection dispatch reopening without editing clock evidence."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from rl_bt.offline_referee_clock import DEFAULT_MAX_AGE_MS


def confirm_recovery(frames, *, required_samples=2):
    """Suppress the dispatch bit until distinct fresh samples confirm recovery.

    Consume the accepted phase projection of one complete clock replay in order.
    A known-open first frame keeps the existing startup behavior. Missing or
    closed phase disarms immediately. A retained sample counts once, and an
    excessive source-time gap starts a new recovery attempt. The public clock
    fields and any already committed work are outside this gate's authority.
    """
    if type(required_samples) is not int or required_samples < 1:
        raise ValueError("Expected a positive count of recovery samples")
    armed = True
    previous, streak = None, 0
    for frame in frames:
        phase = frame.fields.get("phase")
        if frame.kind != "decision" or phase is None or phase.value != 1:
            armed, previous, streak = False, None, 0
            yield frame
            continue
        if not armed:
            sample = phase.source_ms
            if previous is None or sample - previous > DEFAULT_MAX_AGE_MS:
                previous, streak = sample, 1
            elif sample > previous:
                previous, streak = sample, streak + 1
            armed = streak >= required_samples
        if armed:
            yield frame
        else:
            fields = {name: value for name, value in frame.fields.items() if name != "phase"}
            yield replace(frame, fields=MappingProxyType(fields))
