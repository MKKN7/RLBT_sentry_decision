from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from rl_bt.inspection_planner_bridge import (InspectionSnapshot, InspectionTarget, MapIdentity, OrdinaryRoute,
                                             PlannedInspection, SnapshotKey)
from rl_bt.match_decision_replay import (ASSIST_LARGE_RUNE, HOLD, RuneAssistRequest, decisions_before_terminal, prepare_decision, rank_shadow,
                                         settlement_public_sample)
from rl_bt.match_settlement import AttackDamage, UCPosition, UCStructureHP, ULActivation, settle_round
from rl_bt.match_state_replay import match_frames, observation_schema
from rl_bt.match_timeline import Frame, Sample
from scripts.replay_match_decisions import BUNDLES, replay


def _snapshot():
    key = SnapshotKey(MapIdentity("uc", "test-map", "hash", "map"), "test", 0)
    route = OrdinaryRoute(1., 2., ((0., 0.), (1., 0.)))
    rows = tuple(PlannedInspection(InspectionTarget(name, (1., 0.), deadline), route if reachable else None)
                 for name, deadline, reachable in (("one", 10., True), ("two", 11., True),
                    ("recovery", 10., True), ("blocked", 10., False), ("expired", 1., True)))
    return InspectionSnapshot(key, 0., 1., rows)


def _frame(hp=410, max_hp=410):
    values = {"phase": 4, "own_hp": hp, "own_max_hp": max_hp, "hidden_enemy_state": 99}
    return Frame(500, "decision", 419500, MappingProxyType({k: Sample(v, 0, 0) for k, v in values.items()
                                                           if v is not None}))


def test_common_actor_state_and_route_mask_constrain_shadow_to_peers():
    snap = _snapshot()
    prep = prepare_decision("uc", _frame(), snap, expected_key=snap.key, recovery_ids=("recovery",))
    assert prep.actor.legal == (True, True, False, False, False, True)
    assert prep.bt_action == "one"
    assert [row.known for row in prep.actor.routes] == [True, True, True, False, True]
    assert prep.actor.routes[-1].finish_slack_s < 0
    assert 99 not in prep.actor.as_vector()  # no unlisted frame field reaches the actor

    def score(actor):
        assert actor is prep.actor
        return (0, 1, 99, 99, 99, 99)

    assert rank_shadow(prep, score).suggested == "two"
    assert rank_shadow(prep, lambda _: (0,) * 6).suggested == prep.bt_action
    assert rank_shadow(prep, lambda _: (0, float("nan"), 0, 0, 0, 0)).reason == "scorer_unavailable"
    assert prep.bt_action == "one"


def test_large_rune_is_assistance_only_and_expires_before_commitment():
    old = _snapshot()
    route = old.proposals[0].ordinary
    names = ("rune",ASSIST_LARGE_RUNE,"recovery","other")
    proposals = tuple(PlannedInspection(InspectionTarget(k,(1.,0.),420.),route) for k in names)
    snap = replace(old,proposals=proposals,generated_at_s=194.)
    frame = replace(_frame(),at_ms=194_000,remaining_ms=226_000)
    request = RuneAssistRequest(snap.key.map,3,"unable_to_complete",193_500,194_000,199_000)

    def legal(req=None, *, hp=410):
        prep = prepare_decision("uc",replace(frame,fields=_frame(hp).fields),snap,
                                expected_key=snap.key,recovery_ids=("recovery",),rune_assist=req)
        return prep.actor.legal

    assert legal() == (False,False,False,True,True)
    assert legal(request) == legal(replace(request,reason="under_pressure")) == (False,True,False,True,True)
    for invalid in (replace(request,reason="normal"), replace(request,source_ms=192_000),
                    replace(request,received_ms=194_500), replace(request,need_until_ms=196_000),
                    replace(request,teammate_slot=7),replace(request,map=replace(snap.key.map,map_hash="old"))):
        assert legal(invalid) == legal()
    assert legal(request,hp=100) == (False,False,True,False,True)


@pytest.mark.parametrize(("hp", "cap", "action", "gate"), [
    (None, 410, HOLD, "missing_or_invalid_status"), (400, None, HOLD, "missing_or_invalid_status"),
    (500, 410, HOLD, "missing_or_invalid_status"), (0, 410, HOLD, "own_hp_zero"),
    (123, 410, "recovery", "recovery_only"),
])
def test_status_gate_excludes_primary_candidates(hp, cap, action, gate):
    snap = _snapshot()
    prep = prepare_decision("uc", _frame(hp, cap), snap, expected_key=snap.key, recovery_ids=("recovery",))
    assert (prep.bt_action, prep.gate) == (action, gate)
    assert prep.actor.legal == (False, False, action == "recovery", False, False, True)
    assert rank_shadow(prep, lambda _: pytest.fail("Scorer was called without peers")).reason == "no_peer_pool"


@pytest.mark.parametrize("mismatch", ["future", "stale", "sequence", "map"])
def test_bad_snapshot_cannot_supply_route_numbers_or_legal_actions(mismatch):
    snap = _snapshot()
    key = snap.key
    if mismatch in ("future", "stale"):
        snap = replace(snap, generated_at_s=1.) if mismatch == "future" else replace(snap, valid_for_s=.25)
    elif mismatch == "sequence":
        key = replace(key, sequence=1)
    else:
        key = replace(key, map=replace(key.map, map_hash="different"))
    prep = prepare_decision("uc", _frame(), snap, expected_key=key)
    assert prep.bt_action == HOLD and prep.actor.legal.count(True) == 1
    assert all(not row.known and row.length_m == row.eta_s == row.finish_slack_s == 0. for row in prep.actor.routes)


def test_coordinates_require_registration_per_source_and_keep_independent_hp():
    snap = _snapshot()
    base = _frame()
    frame = replace(base, fields=MappingProxyType(dict(base.fields, ally_1_x=Sample(0., 0, 0),
                    other_1_x=Sample(4., 0, 0), other_1_hp=Sample(200, 0, 0), radio_locked=Sample(True, 0, 0))))
    registered = snap.key.map
    wrong_map = replace(registered, map_hash="different")
    names = observation_schema("uc").fields

    def visible(ally, radio):
        obs = prepare_decision("uc", frame, snap, expected_key=snap.key,
                               teammate_map=ally, radio_map=radio).actor.telemetry
        return {name: value for name, value, known in zip(names, obs.values, obs.known, strict=True) if known}

    mixed = visible(registered, wrong_map)
    assert mixed["ally_1_x"] == 0. and "other_1_x" not in mixed
    assert mixed["other_1_hp"] == 200. and mixed["radio_locked"] == 1.
    reverse = visible(None, registered)
    assert "ally_1_x" not in reverse and reverse["other_1_x"] == 4.


def test_public_projection_respects_relative_team_and_absolute_facility_side():
    hp = ((401, 300, 301, 410), (201, 200, 199, 220))
    states = settle_round("uc", hp, [UCPosition(0, "outpost", 0, 1, False),
                                    UCStructureHP(0, "outpost", 0, 900),
                                    UCStructureHP(0, "base", 0, 9800), AttackDamage(0, 1, 200)])
    red, blue = ({p.name: p.value for p in settlement_public_sample(states[0], team=team, received_ms=250)}
                 for team in (0, 1))
    assert red["ally_1_hp"] == 401 and blue["ally_1_hp"] == 201
    assert red["ally_base_hp"] == blue["other_base_hp"] == 9800
    assert red["damage_diff"] == -blue["damage_diff"] == -200
    assert red["outpost_r_hp"] == blue["outpost_r_hp"] == 900
    assert (red["r_outpost_position_control"], blue["r_outpost_position_control"]) == (2, 1)
    assert not any(k.startswith("other_") and k != "other_base_hp" and k != "other_control" for k in red)
    assert "own_max_hp" not in red


def test_ul_capture_observation_is_team_relative_without_uc_fields():
    states = settle_round("ul", ((400, 300, 410),) * 2, [ULActivation(0, "center", False, True)])
    red, blue = ({p.name: p.value for p in settlement_public_sample(states[10], team=team, received_ms=5250)}
                 for team in (0, 1))
    assert red["center_control"] == 2 and blue["center_control"] == 1
    assert "own_supply_active" not in blue and "ally_base_hp" not in red


def test_off_grid_termination_never_enters_actor_or_backdates_remaining_time():
    states = settle_round("uc", ((400, 300, 300, 410),) * 2, [UCStructureHP(751, "base", 0, 0)])
    snapshots = settlement_public_sample(states[0], team=0, received_ms=0, own_max_hp=410)
    fields = match_frames("uc", snapshots, regular_ttl_ms={p.name: 1000 for p in snapshots})
    frames = decisions_before_terminal(fields, states[-1], "uc")
    assert tuple(f.at_ms for f in frames) == (0, 500)
    assert frames[1].remaining_ms == 419500 and frames[1].fields["remaining_s"].value == 420.
    with pytest.raises(ValueError, match="live round"):
        settlement_public_sample(states[-1], team=0, received_ms=751)


@pytest.mark.parametrize(("profile", "count", "width"), [("ul", 600, 53), ("uc", 411, 111)])
def test_current_bundle_roundtrip_keeps_map_and_information_boundaries(profile, count, width):
    if not (BUNDLES[profile] / "map_bundle.json").is_file():
        pytest.skip("Current workbench bundle is a local run artifact")
    report, rows = replay(BUNDLES[profile], profile)
    assert rows["actor"].shape == (count, width) and np.isfinite(rows["actor"]).all()
    assert rows["at_ms"][-1] < report["terminal_ms"] and report["hidden_hp_noninterference"]
    assert not report["execution_authorized"]
    assert report["route_snapshot"]["key"]["map"] == report["map_identity"]
    sample = {f["at_ms"]: f for f in report["samples"]}
    assert all(not frame["legal"][3] for frame in sample.values())  # no ordinary route
    assert sample[2500]["bt"] == "site_2" and sample[8500]["bt"] == HOLD
    assert sample[10_000]["gate"] == "primary_only"
    if profile == "uc":
        assert [sample[t]["opponent_position_slots"] for t in (4000, 4500, 5500, 6500, 7000, 7500)] == [0, 4, 0, 0, 0, 4]
        assert all(f"ally_{slot}_x" in sample[500]["public"] for slot in (1, 3, 4))
        assert sample[5000]["public"]["r_outpost_position_control"] == 2
        assert sample[10_000]["public"]["ally_base_hp"] == 9850
        assert sample[180500]["public"]["own_large_rune_state"] == 2
        assert sample[190500]["public"]["own_large_rune_state"] == 1
    else:
        assert all(frame["opponent_position_slots"] == 0 for frame in sample.values())
