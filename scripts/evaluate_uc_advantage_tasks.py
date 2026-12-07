"""Replay UC high-ground and base candidate permissions against public telemetry."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.match_area_replan import ORIGIN, prepare_arrived_frame
from rl_bt.match_decision_replay import HOLD, settlement_public_sample
from rl_bt.match_settlement import RobotHP, UCPosition, settle_round
from rl_bt.match_timeline import ROUND_PROFILES, TimedField, replay
from rl_bt.referee_protocol import RobotBuff
from rl_bt.uc_advantage_tasks import PRESSURE, PUSH, BaseStatus, base_samples, buff_samples, choose
from scripts.replay_inspection_planner_bridge import ROOT, load_bundle
from scripts.report_inspection_round_batch import write
from scripts.run_cad_web import BUNDLES
from scripts.train_uc_switch_pressure import compile_layouts

TICK = 220_000
TTL = 1500
# name, expected, change to the nominal delivered observation or game state
CASES = (
    ("leading_open", PUSH, {}),
    ("protected_again", PRESSURE, {"protected_again": True}),
    ("shield_down_armor_closed", PRESSURE, {"armor_open": False}),
    ("protection_missing", PRESSURE, {"missing": True}),
    ("protection_stale", PRESSURE, {"stale": True}),
    ("vulnerable", HOLD, {"vulnerability": 100, "defense": 25}),
    ("vulnerability_offset_by_defense", PUSH, {"vulnerability": 100, "defense": 50}),
    ("buff_missing", HOLD, {"buff": False}),
    ("level_score", HOLD, {"lead": False}),
    ("behind_but_open", PUSH, {"behind": True}),
    ("low_hp", HOLD, {"hp": 95}),
    ("base_approach_unclear", PRESSURE, {"base_clear": False}),
    ("highland_route_unverified", HOLD, {"highland_witness": False, "protected_again": True}),
)


def trial(bench, options):
    """Compare public decisions; armor-open is an explicit fixture flag."""
    enemy_outpost = UCPosition(190_000, "outpost", 1, 0, False)
    restored = UCPosition(TICK, "outpost", 1, 1, True)
    events = [enemy_outpost] if options.get("lead", True) else []
    if options.get("behind"):
        events.extend((UCPosition(90_000,"outpost",0,1,False), UCPosition(150_000,"outpost",0,0,True)))
    if options.get("protected_again", False):
        events.append(restored)
    events.append(RobotHP(TICK, 0, 7, options.get("hp", 410)))
    state, _ = settle_round("uc", ((400, 300, 300, 410),)*2, events, snapshot_times_ms=(TICK,))
    protection = (BaseStatus.PROTECTED if state.uc.base_defense_from_position[1]
                  else BaseStatus.ARMOR_OPEN if options.get("armor_open", True) else BaseStatus.ARMOR_CLOSED)
    regular = [e for e in settlement_public_sample(state, team=0, received_ms=TICK, own_max_hp=410)
               if e.name != "other_base_hp"]
    source = TICK-2000 if options.get("stale") else TICK
    status = None if options.get("missing") else protection
    regular.extend(base_samples(status=status, hp=state.uc.base_hp[1], at_ms=TICK, source_ms=source))
    if options.get("buff", True):
        buff = RobotBuff(0, 20, options.get("defense", 25), options.get("vulnerability", 15), 0)
        regular.extend(buff_samples(buff, at_ms=TICK, source_ms=TICK))
    regular.extend((TimedField(TICK, f"{PRESSURE}_clear", True),
                    TimedField(TICK, f"{PUSH}_clear", options.get("base_clear", True))))
    frame, _ = replay(ROUND_PROFILES["uc"], regular, ttl_ms=dict.fromkeys((e.name for e in regular), TTL),
                      snapshot_times_ms=(TICK,))
    ordinary = bench.bank[ORIGIN]
    # Same CAD route witnesses as the preceding benchmark; these are task-binding
    # fixtures, not an assertion that either endpoint is a real buff zone.
    routes = tuple(replace(p, target=replace(p.target, task_id=name),
                           ordinary=p.ordinary if name != PRESSURE or options.get("highland_witness", True) else None)
                   for p, name in zip(ordinary.proposals, (PRESSURE, PUSH), strict=True))
    prepared = prepare_arrived_frame("uc", frame, original=replace(ordinary, proposals=routes))
    result = choose(prepared, frame, ttl_ms=TTL)
    return dict(action=result.action, pressure_reason=result.pressure_reason, push_reason=result.push_reason,
                incoming_multiple=result.incoming_multiplier, published_base_status=(
                    frame.fields["enemy_base_status"].value if "enemy_base_status" in frame.fields else None),
                ally_control=frame.fields["ally_control"].value, other_control=frame.fields["other_control"].value)


def run(bundle):
    field, provenance = load_bundle(bundle, "uc")
    layouts, manifest, _ = compile_layouts(field)
    results = {}
    for name, expected, options in CASES:
        rows = [trial(bench, options) for _, bench in layouts["test"]]
        if not all(r == rows[0] and r["action"] == expected for r in rows):
            raise AssertionError(f"Unexpected action or provenance for {name}: {rows}")
        results[name] = rows[0] | {"layout_count": len(rows)}
    if any(sha256(ROOT / r["path"]) != r["sha256"] for r in provenance.values()):
        raise ValueError("Input map changed")
    return dict(schema="uc_advantage_admission_v1", scope="offline synthetic admission only",
                assignments="CAD-backed synthetic candidates; no semantic registration of the UC high ground or base",
                control_lead_for_pressure=10, push_requires_control_lead=False, ttl_ms=TTL,
                max_incoming_pct=150, map_provenance=provenance,
                layouts={k: v for k, v in manifest.items() if v["split"] == "test"},
                cases=results, total_cases=sum(r["layout_count"] for r in results.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--uc-bundle", type=Path, default=BUNDLES["uc"])
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out, run(a.uc_bundle.resolve()))


if __name__ == "__main__":
    main()
