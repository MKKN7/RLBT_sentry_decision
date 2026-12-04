from dataclasses import asdict, replace
import json

import pytest

from rl_bt.team_rendezvous_shadow import (FEATURES, HOLD, Frame, FrozenLinear, PeerReport, Route, Scene, Stamp,
                                         Status, features, from_record, observe)


def example():
    model = FrozenLinear((.7, -1., *([0.]*(len(FEATURES)-1))), .04)
    scene = Scene("ul", "map-digest", "map", "route-digest", 2, frozenset({(0, 1), (0, 2), (0, 3)}), model)
    clear = Status(Stamp(49_800, 50_000), True)
    routes = tuple(Route(goal, eta, clear, ((None,)*4,)*2, True) for goal, eta in ((1, 4200), (2, 2700), (3, 2400)))
    return scene, Frame("ul", "map-digest", "map", "route-digest", "session", "checkin", 1,
                        50_000, 70_000, 46_000, 0, clear, True, "station_01", routes)


def test_frozen_linear_is_a_shadow_suggestion_even_when_it_disagrees():
    scene, frame = example()
    loaded = from_record(json.loads(json.dumps(asdict(frame))))
    result = observe(loaded, scene, artifact_sha256="model")
    assert loaded == frame
    assert result["bt_selected"] == "station_01" and result["shadow_suggestion"] == "station_03"
    assert result["reason"] == "alternative_scored_higher" and result["execution_authorized"] is False
    denied = replace(frame, routes=(*frame.routes[:2], replace(frame.routes[-1], bt_admitted=False)))
    result = observe(denied, scene, artifact_sha256="model")
    assert result["shadow_suggestion"] == "station_02" and "station_03" not in result["scores"]
    close = replace(scene, model=replace(scene.model, margin=.07))
    same = observe(frame, close, artifact_sha256="model")
    assert same["reason"] == "below_margin" and same["shadow_suggestion"] is None


def test_gate_withholds_suggestion_on_cross_scene_unknown_epoch_and_closed_routes():
    scene, frame = example()
    cases = [(replace(frame, scene="uc"), "profile_or_route_mismatch"),
             (replace(frame, recovery_ms=None), "invalid_clock_or_unknown_recovery"),
             (replace(frame, phase=Status(Stamp(45_999, 50_000), True)), "phase_before_recovery"),
             (replace(frame, deadline_ms=150_000), "outside_calibrated_time_window")]
    for candidate, reason in cases:
        decision = observe(candidate, scene, artifact_sha256="model")
        assert decision["reason"] == reason and decision["shadow_suggestion"] is None
    a, b, c = frame.routes
    late = Status(Stamp(49_000, 50_001), True)
    blocked = replace(frame, routes=(replace(a, clearance=late), replace(b, eta_ms=18_501), replace(c, goal=11)))
    decision = observe(blocked, scene, artifact_sha256="model")
    assert decision["scores"] == {HOLD: 0.}
    assert [r["reason"] for r in decision["candidates"].values()] == [
        "clearance_invalid_time", "deadline", "ordinary_route_unavailable"]
    assert decision["reason"] == "bt_outside_admission" and decision["shadow_suggestion"] is None


def test_pre_recovery_future_and_duplicate_reports_never_count_as_new_forecasts():
    _, frame = example()
    before = PeerReport(Stamp(45_999, 47_000), True, 1)
    history = PeerReport(Stamp(48_500, 48_500), True, 1)
    duplicate = PeerReport(Stamp(48_500, 49_700), True, 1)
    future = PeerReport(Stamp(49_900, 50_001), True, 1)
    route = replace(frame.routes[0], peers=((None, before, history, duplicate), (None, None, None, future)))
    values = dict(zip(FEATURES, features(route, 50_000, 70_000, 46_000, 2), strict=True))
    assert values["current_reports/peers"] == 0
    assert values["history_coverage"] == .125
    assert values["ready_fraction"] == pytest.approx(2/3)
    assert values["nominal_coverage"] == 0
    zero = PeerReport(Stamp(49_000, 49_800), False, 0)
    route = replace(route, peers=(route.peers[0], (None, None, None, zero)))
    values = dict(zip(FEATURES, features(route, 50_000, 70_000, 46_000, 2), strict=True))
    assert values["current_reports/peers"] == .5 and values["min_forecast_s/30"] == 0
    assert values["nominal_coverage"] == .5
