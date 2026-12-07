"""Join offline match telemetry and ordinary CAD routes for a shared actor input."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from types import MappingProxyType

from rl_bt.inspection_planner_bridge import InspectionSnapshot, MapIdentity, rank_by_eta
from rl_bt.match_observation import MaskedObservation
from rl_bt.match_settlement import RoundState
from rl_bt.match_state_replay import UC_POSITION_FIELDS, observation_schema
from rl_bt.match_timeline import Frame, ROUND_PROFILES, TimedField

HOLD = "HOLD"
ASSIST_LARGE_RUNE = "assist_large_rune"
SOLO_LARGE_RUNE = frozenset(("rune", "large_rune", "start_large_rune"))
UL_CONTROL_FIELDS = ("r_highland_control", "b_highland_control", "center_control")
RUNE_STATE = {"idle": 0, "active": 1, "activating": 2}


def settlement_public_sample(state: RoundState, *, team: int, received_ms: int, own_max_hp=None):
    """Simulated regular telemetry; never copy opponent robot state or outcome.

    The caller controls sampling, delay and outage. Own maximum HP is supplied
    by the simulated robot status feed, because the settlement only has HP.
    """
    if type(team) is not int or team not in (0, 1) or state.outcome.done:
        raise ValueError("Expected a team and a live round snapshot")
    other = 1 - team
    duration = ROUND_PROFILES[state.profile].duration_ms
    ally = {f"ally_{slot}_hp": hp for slot, hp in zip(state.roster, state.robot_hp[team], strict=True)}
    values = dict(**ally, phase=4, remaining_s=(duration - state.at_ms) / 1000,
                  own_hp=ally["ally_7_hp"], ally_control=state.control_milli[team] // 1000,
                  other_control=state.control_milli[other] // 1000,
                  damage_diff=state.attack_damage[team] - state.attack_damage[other])
    if own_max_hp is not None:
        if type(own_max_hp) is not int or own_max_hp <= 0 or own_max_hp < values["own_hp"]:
            raise ValueError("Expected own maximum HP from the same robot status sample")
        values["own_max_hp"] = own_max_hp
    if state.profile == "ul":
        values.update((name, 0 if z.owner is None else 1 if z.owner == team else 2)
                      for name, z in zip(UL_CONTROL_FIELDS, state.ul_zones, strict=True))
    else:
        uc = state.uc
        small, large = uc.runes[team]
        values.update(ally_base_hp=uc.base_hp[team], other_base_hp=uc.base_hp[other],
                      outpost_r_hp=uc.outpost_hp[0], outpost_b_hp=uc.outpost_hp[1],
                      own_small_rune_state=RUNE_STATE[small.status], own_large_rune_state=RUNE_STATE[large.status],
                      own_rune_available=int(small.can_start or large.can_start))
        values.update((name, (0 if p.complete else 1) if p.owner == team else 2)
                      for name, p in zip(UC_POSITION_FIELDS, uc.outpost_positions + uc.base_positions, strict=True))
    return tuple(TimedField(received_ms, name, value, state.at_ms) for name, value in sorted(values.items()))


def decisions_before_terminal(frames, terminal: RoundState, profile):
    """Trim at actual end, including an off-grid finish; no future end time enters input."""
    if terminal.profile != profile or not terminal.outcome.done:
        raise ValueError("Expected a settled terminal for this profile")
    p = ROUND_PROFILES[profile]
    frames = tuple(frames)
    expected = tuple((ms, "decision") for ms in range(0, p.duration_ms, p.decision_period_ms))
    if tuple((f.at_ms, f.kind) for f in frames) != (*expected, (p.duration_ms, "terminal")):
        raise ValueError("Public replay clock does not match settlement profile")
    return tuple(f for f in frames if f.at_ms < terminal.at_ms)


@dataclass(frozen=True, slots=True)
class RouteFeatures:
    task_id: str
    recovery: bool
    length_m: float
    eta_s: float
    finish_slack_s: float
    known: bool


@dataclass(frozen=True, slots=True)
class ActorInput:
    """Immutable observation and BT-admitted action mask; no settlement totals beyond the feed."""
    profile: str
    at_ms: int
    telemetry: MaskedObservation
    routes: tuple[RouteFeatures, ...]
    legal: tuple[bool, ...]  # final slot is HOLD

    def as_vector(self):
        return (*self.telemetry.as_vector(),
                *(value for row in self.routes for value in (float(row.recovery), row.length_m, row.eta_s,
                                                               row.finish_slack_s, float(row.known))),
                *map(float, self.legal))


@dataclass(frozen=True, slots=True)
class PreparedDecision:
    actor: ActorInput
    bt_action: str
    gate: str


@dataclass(frozen=True, slots=True)
class RuneAssistRequest:
    """A teammate task receipt, scoped to one map and a limited time window."""
    map: MapIdentity
    teammate_slot: int
    reason: str
    source_ms: int
    received_ms: int
    need_until_ms: int

    def supports(self, key, now_ms, eta_s):
        return (self.map == key.map and type(self.teammate_slot) is int and self.teammate_slot in (1, 3, 4)
                and self.reason in ("under_pressure", "unable_to_complete")
                and all(type(v) is int for v in (self.source_ms,self.received_ms,self.need_until_ms))
                and 180_000 <= self.source_ms <= self.received_ms <= now_ms
                and now_ms-self.source_ms <= 1500
                and now_ms+math.ceil(eta_s*1000) < self.need_until_ms <= ROUND_PROFILES["uc"].duration_ms)


def prepare_decision(profile, frame: Frame, snapshot: InspectionSnapshot, *, expected_key,
                     recovery_ids=(), low_hp_fraction=.3, recovery_requested=False,
                     teammate_map: MapIdentity | None = None, radio_map: MapIdentity | None = None,
                     rune_assist: RuneAssistRequest | None = None):
    if frame.kind != "decision" or not 0 <= frame.at_ms < ROUND_PROFILES[profile].duration_ms:
        raise ValueError("Only live decision frames can enter an actor")
    if (type(recovery_requested) is not bool or not math.isfinite(low_hp_fraction) or not 0 < low_hp_fraction < 1
            or snapshot.key.map.scene != profile or expected_key.map.scene != profile):
        raise ValueError("Expected valid health threshold and matching map profile")
    recovery = frozenset(recovery_ids)
    ids = tuple(p.target.task_id for p in snapshot.proposals)
    if (HOLD in ids or len(set(ids)) != len(ids) or not recovery.issubset(ids)
            or recovery & (SOLO_LARGE_RUNE | {ASSIST_LARGE_RUNE})):
        raise ValueError("Expected unique route IDs and registered recovery candidates")
    schema = observation_schema(profile)
    # Protocol positions in an unregistered coordinate frame must not mix
    # with CAD routes. HP and receiver status do not depend on registration.
    unregistered = tuple(prefix for prefix, identity in (("ally_", teammate_map), ("other_", radio_map))
                         if identity != expected_key.map)
    if unregistered:
        public_fields = {k: v for k, v in frame.fields.items()
                         if not (k.startswith(unregistered) and k.endswith(("_x", "_y")))}
        frame = replace(frame, fields=MappingProxyType(public_fields))
    obs = schema.project(frame)
    public = {name: val for name, val, known in zip(schema.fields, obs.values, obs.known, strict=True) if known}
    now = frame.at_ms / 1000
    ranked = rank_by_eta(snapshot, expected_key=expected_key, now_s=now)
    valid_snapshot = ranked.reason in ("shadow_ranked", "no_feasible_task")
    routes = []
    for proposal in snapshot.proposals:
        task, route = proposal.target, proposal.ordinary if valid_snapshot else None
        if route is None:
            routes.append(RouteFeatures(task.task_id, task.task_id in recovery, 0., 0., 0., False))
        else:
            values = (route.length_m, route.eta_s, task.deadline_s - now - route.eta_s - task.service_s)
            if any(not math.isfinite(v) for v in values) or min(values[:2]) < 0:
                raise ValueError("Route observation has invalid length, ETA or slack")
            routes.append(RouteFeatures(task.task_id, task.task_id in recovery, *values, True))

    hp, max_hp = public.get("own_hp"), public.get("own_max_hp")
    permitted = ()
    if not valid_snapshot:
        gate = ranked.reason
    elif public.get("phase") != 4 or hp is None or max_hp is None or not 0 <= hp <= max_hp or max_hp == 0:
        gate = "missing_or_invalid_status"
    elif hp == 0:
        gate = "own_hp_zero"
    elif recovery_requested or hp / max_hp <= low_hp_fraction:
        gate = "recovery_only"
        permitted = tuple(key for key in ranked.ordered_task_ids if key in recovery)
    else:
        gate = "primary_only"
        by_id = {r.task_id:r for r in routes}
        permitted = tuple(key for key in ranked.ordered_task_ids if key not in recovery
                          and (profile != "uc" or key not in SOLO_LARGE_RUNE)
                          and (key != ASSIST_LARGE_RUNE or (profile == "uc" and isinstance(rune_assist,RuneAssistRequest)
                               and rune_assist.supports(expected_key,frame.at_ms,by_id[key].eta_s))))
    legal = (*(key in permitted for key in ids), True)
    actor = ActorInput(profile, frame.at_ms, obs, tuple(routes), legal)
    return PreparedDecision(actor, permitted[0] if permitted else HOLD, gate)


@dataclass(frozen=True, slots=True)
class ShadowRank:
    suggested: str | None
    reason: str


def rank_shadow(prepared: PreparedDecision, score=None):
    """Optionally score the same input within BT's peer pool; never select an execution action."""
    if score is None:
        return ShadowRank(None, "no_scorer")
    obs = prepared.actor
    peer = tuple(i for i in range(len(obs.routes)) if obs.legal[i])
    if len(peer) < 2:
        return ShadowRank(None, "no_peer_pool")
    try:
        logits = tuple(score(obs))
        if len(logits) != len(obs.legal) or any(not math.isfinite(logits[i]) for i in peer):
            raise ValueError("Expected one score per slot with finite peer scores")
        selected = max(peer, key=lambda i: (logits[i], obs.routes[i].task_id == prepared.bt_action, -i))
    except Exception:
        return ShadowRank(None, "scorer_unavailable")
    return ShadowRank(obs.routes[selected].task_id, "ranked")
