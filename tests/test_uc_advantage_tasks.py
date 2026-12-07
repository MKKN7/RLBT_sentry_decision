import struct
from dataclasses import replace

import pytest

from rl_bt.match_decision_replay import HOLD, ActorInput, PreparedDecision, RouteFeatures
from rl_bt.match_observation import MaskedObservation
from rl_bt.match_timeline import Frame, Sample
from rl_bt.referee_protocol import RobotBuff, decode_payload
from rl_bt.uc_advantage_tasks import PRESSURE, PUSH, BaseStatus, base_samples, choose, incoming_multiplier


def fixture():
    actor = ActorInput("uc", 5000, MaskedObservation((), ()),
                       tuple(RouteFeatures(k, False, 3., 6., 60., True) for k in (PRESSURE, PUSH)),
                       (True, True, True))
    fields = dict(phase=4, own_hp=360, own_max_hp=410, ally_control=50, other_control=20,
                  own_vulnerability_pct=15, own_defense_pct=25, enemy_base_status=2, other_base_hp=6000)
    fields.update({f"{PRESSURE}_clear": True, f"{PUSH}_clear": True})
    return PreparedDecision(actor, PUSH, "primary_only"), Frame(5000, "decision", 415_000,
                                                               {k: Sample(v, 5000, 5000) for k, v in fields.items()})


def test_buff_packet_matches_wire_offsets_and_rule_composition():
    raw = struct.pack("<BHBBH", 8, 130, 50, 15, 200)
    assert decode_payload(0x0204, raw, byte_order="little") == RobotBuff(8, 130, 50, 15, 200)
    with pytest.raises(ValueError):
        decode_payload(0x0204, raw[:-1], byte_order="little")
    assert incoming_multiplier((25, 50), (15,)) == .65
    assert incoming_multiplier((25,), (100, 15)) == 1.75


def test_base_status_zero_is_protected_and_absent_is_unknown():
    known = base_samples(status=BaseStatus.PROTECTED, hp=None, at_ms=5000, source_ms=4500)
    assert len(known) == 1 and known[0].value == 0
    assert not base_samples(status=None, hp=None, at_ms=5000, source_ms=4500)
    prepared, open_frame = fixture()
    assert choose(prepared, open_frame, ttl_ms=1500).action == PUSH
    for status, source, reason in ((0, 5000, "base_protected"), (1, 5000, "base_armor_closed"),
                                   (2, 3000, "base_status_unknown")):
        changed = replace(open_frame, fields=open_frame.fields | {"enemy_base_status": Sample(status, source, 5000)})
        result = choose(prepared, changed, ttl_ms=1500)
        assert result.action == PRESSURE and result.push_reason == reason


def test_vulnerability_and_route_mask_block_advanced_tasks():
    prepared, frame = fixture()
    vulnerable = replace(frame, fields=frame.fields | {"own_vulnerability_pct": Sample(100, 5000, 5000)})
    assert choose(prepared, vulnerable, ttl_ms=1500).action == HOLD
    no_push_route = replace(prepared, actor=replace(prepared.actor, legal=(True, False, True)))
    assert choose(no_push_route, frame, ttl_ms=1500).action == PRESSURE
    stale_hp = replace(frame, fields=frame.fields | {"own_hp": Sample(360, 3000, 5000)})
    assert choose(prepared, stale_hp, ttl_ms=1500).action == HOLD
    no_lead = replace(frame, fields=frame.fields | {"ally_control": Sample(20, 5000, 5000)})
    assert choose(prepared, no_lead, ttl_ms=1500).action == PUSH
    assert choose(prepared, no_lead, ttl_ms=1500).pressure_reason == "no_control_lead"
    assert choose(prepared, no_lead, ttl_ms=1500, require_push_control_lead=True).push_reason == "no_control_lead"
    unknown_control = replace(frame, fields={k: v for k,v in frame.fields.items() if k not in ("ally_control","other_control")})
    assert choose(prepared, unknown_control, ttl_ms=1500).action == PUSH
    no_open = replace(unknown_control, fields=unknown_control.fields | {"enemy_base_status": Sample(0,5000,5000)})
    assert choose(prepared, no_open, ttl_ms=1500).action == HOLD
