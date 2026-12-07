"""Replay a shared BT/learned-scorer input on current UL/UC CAD bundles."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_planner_bridge import InspectionTarget, SnapshotKey
from rl_bt.match_decision_replay import (HOLD, decisions_before_terminal, prepare_decision, rank_shadow,
                                         settlement_public_sample)
from rl_bt.match_settlement import (AttackDamage, RobotHP, RuneStart, RuneSuccess, UCPosition,
                                    UCStructureHP, ULActivation, settle_round)
from rl_bt.match_state_replay import ROSTERS, fields, match_frames, observation_schema
from rl_bt.match_timeline import ROUND_PROFILES, TimedField
from scripts.replay_inspection_planner_bridge import FIXTURES, ROOT, load_bundle
from scripts.report_inspection_round_batch import write
from scripts.run_cad_web import BUNDLES


SELECTED_MS = (0, 500, 2000, 2500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000,
               8500, 9000, 9500, 10_000, 180_500, 190_500, 204_500, 205_000)


def _settle(profile, *, hidden_variant):
    own = (400, 300, 410) if profile == "ul" else (400, 300, 300, 410)
    other = tuple(hp - 11 for hp in own) if hidden_variant else own
    events = [RobotHP(2000, 0, 7, 95), AttackDamage(2000, 1, 315), RobotHP(6000, 0, 7, 400)]
    if profile == "ul":
        events.append(ULActivation(0, "center", False, True))
    else:
        events.extend((RuneStart(0, 0, "small"), RuneSuccess(4000, 0, "small"),
                       UCPosition(4500, "outpost", 0, 1, False), UCStructureHP(5000, "outpost", 0, 900),
                       UCStructureHP(9500, "base", 0, 9850), RuneStart(180_000, 0, "large"),
                       RuneSuccess(190_000, 0, "large", 7), UCStructureHP(205_250, "base", 0, 0)))
    return settle_round(profile, (own, other), events)


def _public_frames(profile, states, points):
    regular = []
    for state in states[:-1]:
        if 8000 <= state.at_ms < 9500:  # intentional regular-link outage
            continue
        receipt = state.at_ms + 250
        regular.extend(settlement_public_sample(state, team=0, received_ms=receipt, own_max_hp=410))
        if profile == "uc":
            regular.extend(TimedField(receipt, f"ally_{slot}_{axis}", xy[i], state.at_ms)
                           for slot, xy in zip((1, 3, 4), points[:3], strict=True)
                           for i, axis in enumerate(("x", "y")))
    extra = {}
    if profile == "uc":
        radio = [TimedField(at, f"other_{slot}_{key}", value, source)
                 for at, source in ((4500, 4300), (7000, 4400), (7500, 7200))
                 for slot, xy in zip(ROSTERS[profile], points, strict=True)
                 for key, value in zip(("x", "y", "hp"), (*xy, 180 + slot), strict=True)]
        locks = [TimedField(t, "radio_locked", value) for t, value in ((4000, True), (6000, False), (6500, True))]
        extra = dict(radio=radio, lock_events=locks, radio_ttl_ms=1100)
    regular_keys, _ = fields(profile)
    frames = match_frames(profile, regular, regular_ttl_ms=dict.fromkeys(regular_keys, 850), **extra)
    return decisions_before_terminal(frames, states[-1], profile)


def _fixture_scorer(actor):
    # Intentionally likes the later peer and gives illegal slots higher raw scores.
    # It is a callback witness, with no weights or assertion of policy quality.
    return tuple(float(i) + (100. if not legal else 0.) for i, legal in enumerate(actor.legal))


def replay(bundle, profile):
    field, provenance = load_bundle(bundle, profile)
    nominal = ROUND_PROFILES[profile].duration_ms / 1000
    origin, targets_from_map = FIXTURES[profile]
    targets = tuple(InspectionTarget(f"site_{i}", point, nominal, .35)
                    for i, (point, _) in enumerate(targets_from_map))
    points = (origin, *(target.goal_xy_m for target in targets[:3]))
    key = SnapshotKey(field.identity, f"{profile}:stationary-replay", 0)
    template, _ = field.snapshot(key, start_xy_m=origin, targets=targets, generated_at_s=0., valid_for_s=.5,
                                 compare_managed=False)
    states = _settle(profile, hidden_variant=False)
    frames = _public_frames(profile, states, points)
    altered = _settle(profile, hidden_variant=True)
    if states[0].robot_hp[1] == altered[0].robot_hp[1] or frames != _public_frames(profile, altered, points):
        raise AssertionError("Hidden opponent HP affected replay observations")
    names = observation_schema(profile).fields
    tables = []
    samples = []
    gates = {}
    changes = 0
    for i, frame in enumerate(frames):
        # The fixture supplies the same stationary public pose on every decision.
        # Only map routes are cached; the clock and telemetry refresh independently.
        snapshot_key = replace(key, sequence=i)
        snapshot = replace(template, key=snapshot_key, generated_at_s=frame.at_ms / 1000)
        prepared = prepare_decision(profile, frame, snapshot, expected_key=snapshot_key, recovery_ids=("site_2",),
                                    teammate_map=field.identity, radio_map=field.identity)
        actor = prepared.actor
        shadow = rank_shadow(prepared, _fixture_scorer)
        tables.append(actor.as_vector())
        gates[prepared.gate] = gates.get(prepared.gate, 0) + 1
        changes += int(shadow.suggested is not None and shadow.suggested != prepared.bt_action)
        if frame.at_ms in SELECTED_MS:
            visible = {name: value for name, value, known in zip(names, actor.telemetry.values,
                                                                 actor.telemetry.known, strict=True) if known}
            samples.append(dict(at_ms=frame.at_ms, gate=prepared.gate, bt=prepared.bt_action,
                                shadow=asdict(shadow), legal=actor.legal, public=visible,
                                opponent_position_slots=sum(all(f"other_{slot}_{a}" in visible for a in ("x", "y"))
                                                            for slot in ROSTERS[profile])))
    terminal = states[-1]
    metadata = dict(map_identity=asdict(field.identity), map_provenance=provenance, origin_xy_m=origin,
                    public_fields=names, candidate_fields=("recovery", "length_m", "eta_s", "slack_s", "route_known"),
                    action_ids=tuple(t.task_id for t in targets) + (HOLD,), route_snapshot=asdict(template),
                    decision_frames=len(frames), terminal_ms=terminal.at_ms, terminal_outcome=asdict(terminal.outcome),
                    gate_counts=gates, scorer_differs_from_bt=changes, hidden_hp_noninterference=True,
                    execution_authorized=False, samples=samples)
    arrays = dict(at_ms=np.array([f.at_ms for f in frames], dtype=np.int32), actor=np.array(tables, dtype=np.float32))
    metadata["vector_width"] = arrays["actor"].shape[1]
    for record in provenance.values():
        if sha256(ROOT / record["path"]) != record["sha256"]:
            raise ValueError("Map source changed during the replay")
    return metadata, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for profile, bundle in BUNDLES.items():
        parser.add_argument(f"--{profile}-bundle", type=Path, default=bundle)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    profiles = {}
    for profile in BUNDLES:
        metadata, arrays = replay(getattr(args, f"{profile}_bundle").resolve(), profile)
        archive = args.out / f"{profile}_actor.npz"
        np.savez_compressed(archive, **arrays)
        metadata["actor_archive_sha256"] = sha256(archive)
        profiles[profile] = metadata
    write(args.out / "summary.json", dict(schema="match_decisions_offline_v1", profiles=profiles,
                                          scope="stationary synthetic telemetry; no causal action labels or model training"))


if __name__ == "__main__":
    main()
