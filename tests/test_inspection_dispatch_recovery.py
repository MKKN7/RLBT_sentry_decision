from types import MappingProxyType

import pytest

from rl_bt.inspection_dispatch_recovery import confirm_recovery
from rl_bt.inspection_referee_replay import make_clock
from rl_bt.inspection_round_batch import Course, simulate
from rl_bt.match_timeline import Frame, ROUND_PROFILES, Sample
from scripts.evaluate_inspection_dispatch_recovery import intermittent_clock, opened


def frame(at, *, phase=None, sample=None, payload=None):
    values = {} if phase is None else {"phase": Sample(phase, sample, sample)}
    if payload is not None:
        values["visible"] = Sample(payload, at, at)
    return Frame(at, "decision", 100_000 - at, MappingProxyType(values))


def test_known_open_start_is_preserved_until_a_closure():
    source = [frame(0, phase=1, sample=0, payload="startup"),
              frame(500, phase=1, sample=0),
              frame(1000, phase=0, sample=1000),
              frame(1500, phase=1, sample=1500),
              frame(2000, phase=1, sample=2000)]
    result = tuple(confirm_recovery(source))

    assert "phase" in result[0].fields
    assert "phase" in result[1].fields
    assert result[2] is source[2]
    assert "phase" not in result[3].fields
    assert "phase" in result[4].fields
    assert result[0].fields["visible"].value == "startup"


def test_two_distinct_fresh_open_samples_rearm_but_retained_sample_counts_once():
    source = [frame(0), frame(500, phase=1, sample=500), frame(1000, phase=1, sample=500),
              frame(1500, phase=1, sample=1500), frame(2000, phase=1, sample=1500),
              frame(2500, phase=1, sample=2500)]
    result = tuple(confirm_recovery(source))

    assert ["phase" in item.fields for item in result] == [False, False, False, True, True, True]


def test_missing_closed_or_long_gap_evidence_resets_confirmation():
    source = [frame(0), frame(500, phase=1, sample=500), frame(1000),
              frame(1500, phase=1, sample=1500), frame(3000, phase=1, sample=1500),
              frame(3500, phase=1, sample=3500), frame(4000, phase=1, sample=4000),
              frame(4500, phase=0, sample=4500), frame(5000, phase=1, sample=5000)]
    result = tuple(confirm_recovery(source))

    assert opened(result).tolist() == [False, False, False, False, False, False, True, False, False]


def test_gate_preserves_other_fields_and_terminal_or_unknown_closes():
    source = [frame(0), frame(500, phase=1, sample=500, payload="kept"),
              frame(1000, phase=1, sample=1000, payload="preserved"),
              Frame(1500, "terminal", 0, MappingProxyType({"phase": Sample(0, 1500, 1500)}))]
    result = tuple(confirm_recovery(source))

    assert result[0].fields == {}
    assert result[1].fields == {"visible": source[1].fields["visible"]}
    assert result[2].fields["visible"].value == "preserved"
    assert result[3].fields["phase"].value == 0


def test_three_sample_variant_waits_through_two_distinct_receipts_and_duplicate_snapshots():
    source = [frame(0), frame(500, phase=1, sample=500), frame(1000, phase=1, sample=500),
              frame(1500, phase=1, sample=1500), frame(2000, phase=1, sample=1500),
              frame(2500, phase=1, sample=2500)]

    assert opened(tuple(confirm_recovery(source, required_samples=1))).tolist() == [0, 1, 1, 1, 1, 1]
    assert opened(tuple(confirm_recovery(source, required_samples=3))).tolist() == [0, 0, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="positive count"):
        tuple(confirm_recovery(source, required_samples=0))


def test_neutral_next_task_uses_the_completed_first_station():
    frames, _ = make_clock("ul", "healthy")
    course = Course(origin=[0], tasks=[[1, 2, 0, 1]], release_ms=[[0, 0, 500, 500]],
                    deadline_ms=[[1000, 1000, 2000, 2000]], reward=[[1, 2, 3, 4]],
                    travel_ms=[[0, 500, 500], [500, 0, 500], [500, 500, 0]])
    calls = []

    def choose(_lanes, at, position, sites, _release, _deadline, _reward, legal):
        calls.append((at, position.item(), sites[legal].tolist()))
        return [1 if at == 0 else 3]

    result = simulate(ROUND_PROFILES["ul"], frames, course, choose=choose)

    assert calls == [(0, 0, [1, 2]), (1000, 2, [0, 1])]
    assert result["started_at"].tolist() == [[-1, 0, -1, 1000]]
    assert result["finished_at"].tolist() == [[-1, 1000, -1, 2000]]


@pytest.mark.parametrize("scene", ("ul", "uc"))
def test_interrupted_dispatch_keeps_started_task_and_ignores_transient_or_unaligned_packet(scene):
    stable, audit = make_clock(scene, "release_outage")
    raw, pulses = intermittent_clock(scene, audit)
    gated = tuple(confirm_recovery(raw))
    period = ROUND_PROFILES[scene].decision_period_ms
    first_unknown = next(f.at_ms for f in stable if "phase" not in f.fields)
    first_pulse = next(f for f in raw if "phase" in f.fields and f.fields["phase"].source_ms == pulses[0])
    retained = raw[first_pulse.at_ms // period + 1].fields["phase"]
    assert retained == first_pulse.fields["phase"]  # Includes a retransmit on that interval.
    first_resume = next(f.at_ms for f in gated if f.at_ms > first_unknown and "phase" in f.fields)
    course = Course(origin=[0], tasks=[[1, 1, 1]], travel_ms=[[0, 1000], [1000, 0]],
                    release_ms=[[first_unknown - period, first_unknown, first_unknown]],
                    deadline_ms=[[first_unknown + 2000, first_pulse.at_ms + period, first_resume + period]],
                    reward=[[2, 3, 5]])

    immediate = simulate(ROUND_PROFILES[scene], raw, course)
    confirmed = simulate(ROUND_PROFILES[scene], gated, course)

    assert immediate["started_at"][0, 1] == first_pulse.at_ms
    assert confirmed["started_at"].tolist() == [[first_unknown - period, -1, first_resume]]
    assert confirmed["finished_at"][0, 0] == immediate["finished_at"][0, 0] == first_unknown + 1000
    for f, g in zip(raw, gated, strict=True):
        assert f.fields.get("game_progress") == g.fields.get("game_progress")
