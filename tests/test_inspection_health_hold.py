from dataclasses import replace

import pytest

from rl_bt.inspection_health_hold import health_hold
from rl_bt.match_timeline import RoundProfile, TimedField, replay


def fixture(events):
    phase = [TimedField(0, "phase", 1), TimedField(5500, "phase", 0)]
    return replay(RoundProfile(5500), [*phase, *events], ttl_ms={"equipment_clear": 1000})


def test_fault_blocks_at_receipt_and_clear_requires_a_contiguous_sampled_interval():
    events = [TimedField(0, "equipment_clear", True), TimedField(1000, "equipment_clear", False),
              TimedField(1500, "equipment_clear", True), TimedField(2500, "equipment_clear", True, 1500),
              TimedField(3000, "equipment_clear", True), TimedField(4000, "equipment_clear", True),
              TimedField(5000, "equipment_clear", True)]
    frames = fixture(events)
    immediate, held = (tuple(health_hold(frames, confirm_ms=t, max_age_ms=1000)) for t in (0, 2000))
    immediate_starts = {f.at_ms for f in immediate if f.fields.get("phase") and f.fields["phase"].value == 1}
    held_starts = {f.at_ms for f in held if f.fields.get("phase") and f.fields["phase"].value == 1}

    assert immediate_starts == {0, 500, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000}
    assert held_starts == {5000}
    assert all(f.fields.get("equipment_clear") == g.fields.get("equipment_clear")
               for f, g in zip(frames, held, strict=True))


def test_clear_with_a_gap_longer_than_freshness_cannot_confirm_between_ticks():
    events = [TimedField(0, "equipment_clear", True), TimedField(1500, "equipment_clear", True)]
    frames = fixture(events)
    result = tuple(health_hold(frames, confirm_ms=1000, max_age_ms=1000))

    assert all("phase" not in f.fields for f in result[:-1])


def test_invalid_replay_fields_cannot_be_treated_as_clear():
    frames = fixture([TimedField(0, "equipment_clear", 1)])

    with pytest.raises(ValueError, match="Boolean"):
        tuple(health_hold(frames, confirm_ms=0, max_age_ms=1000))
    with pytest.raises(ValueError, match="increasing"):
        tuple(health_hold((replace(frames[1], fields={}), replace(frames[1], fields={})),
                          confirm_ms=0, max_age_ms=1000))
