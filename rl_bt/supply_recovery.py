"""BT-side recovery intent selection. No ROS publishing or healing inference."""
from dataclasses import dataclass, replace
from math import isfinite

from rl_bt.contracts import TaskIntent
from rl_bt.inspection_planner_bridge import MapIdentity
from rl_bt.match_decision_replay import HOLD, PreparedDecision, prepare_decision
from rl_bt.match_timeline import Sample


OWN_SUPPLY = "own_supply"


@dataclass(frozen=True, slots=True)
class SupplyBinding:
    map: MapIdentity
    team: int
    task_id: str
    goal_xy_m: tuple[float, float]
    source: str  # registered_supply or explicitly simulation-only engineering_fixture

    def __post_init__(self):
        if (type(self.team) is not int or self.team not in (0, 1)
                or self.task_id != OWN_SUPPLY or len(self.goal_xy_m) != 2
                or not all(isfinite(v) for v in self.goal_xy_m)
                or self.source not in ("registered_supply", "engineering_fixture")):
            raise ValueError("Supply requires an explicit team, map, goal, and provenance")


@dataclass(frozen=True, slots=True)
class RecoveryDirective:
    prepared: PreparedDecision
    reason: str
    latched: bool
    # A request ceiling, never a required speed or an independent cmd_vel.
    speed_profile: str | None = None
    requested_cap_mps: float | None = None
    nav_override: bool = False


class SupplyRecoveryBT:
    """A round-local supervisor with a hysteresis band and strict retreat admission."""
    def __init__(self, *, profile, team, simulation=False, enter=.30, resume=.70, ttl_ms=1500):
        if (profile not in ("uc", "ul") or type(team) is not int or team not in (0, 1)
                or type(simulation) is not bool or not 0 < enter < resume <= 1
                or type(ttl_ms) is not int or ttl_ms <= 0):
            raise ValueError("Expected a valid team, profile, TTL, and recovery band")
        self.profile, self.team, self.simulation = profile, team, simulation
        self.enter, self.resume, self.ttl_ms = enter, resume, ttl_ms
        self.latched = False
        self.last_ms = -1
        self._last_health = None

    def choose(self, frame, snapshot, *, expected_key, supply=None, settled_supply_task=None,
               supply_confirmed=None, open_ordinary=False, distance_to_supply_m=None, rune_assist=None):
        if frame.at_ms < self.last_ms:
            raise ValueError("Recovery samples must follow the current round clock")
        if (type(open_ordinary) is not bool or (supply_confirmed is not None and
                (not isinstance(supply_confirmed, Sample) or type(supply_confirmed.value) is not bool))):
            raise ValueError("Explicit clearance and supply confirmations required")
        if (distance_to_supply_m is not None and
                (not isfinite(distance_to_supply_m) or distance_to_supply_m < 0)):
            raise ValueError("Expected nonnegative finite supply distance")
        self.last_ms = frame.at_ms

        def fresh(s):
            return 0 <= s.source_ms <= s.received_ms <= frame.at_ms and frame.at_ms-s.source_ms <= self.ttl_ms

        fields = {k: s for k, s in frame.fields.items() if
                  k not in ("own_hp", "own_max_hp", "phase") or (fresh(s) and type(s.value) is int)}
        hp, max_hp, phase = (fields.get(k) for k in ("own_hp", "own_max_hp", "phase"))
        if hp is None or max_hp is None or hp.source_ms != max_hp.source_ms:
            fields.pop("own_hp", None)
            fields.pop("own_max_hp", None)
            hp = max_hp = None
        if hp is not None and 0 <= hp.value <= max_hp.value:
            reading = (hp.source_ms, hp.value, max_hp.value)
            if self._last_health is not None and (reading[0] < self._last_health[0] or
                    (reading[0] == self._last_health[0] and reading != self._last_health)):
                fields.pop("own_hp")
                fields.pop("own_max_hp")
                hp = max_hp = None
            else:
                self._last_health = reading
        if (phase and phase.value == 4 and hp and max_hp and type(hp.value) is int
                and type(max_hp.value) is int and 0 < hp.value <= max_hp.value):
            fraction = hp.value/max_hp.value
            self.latched = fraction < self.resume if self.latched else fraction <= self.enter

        valid_binding = (supply is not None and supply.map == expected_key.map and supply.team == self.team
                         and (self.simulation or supply.source == "registered_supply") and
                         any(p.target.task_id == supply.task_id and p.target.goal_xy_m == supply.goal_xy_m
                             for p in snapshot.proposals))
        recovery_ids = (supply.task_id,) if valid_binding else ()
        # Never let a tagged supply entry become a normal RL candidate when its
        # registration fails. Keep the snapshot layout, but remove its route.
        if not valid_binding:
            snapshot = replace(snapshot, proposals=tuple(
                replace(p, ordinary=None) if p.target.task_id == OWN_SUPPLY else p
                for p in snapshot.proposals))
        prepared = prepare_decision(self.profile, replace(frame, fields=fields), snapshot,
                                    expected_key=expected_key, recovery_ids=recovery_ids,
                                    low_hp_fraction=self.enter, recovery_requested=self.latched, rune_assist=rune_assist)

        def hold(reason, *, override=True):
            actor = replace(prepared.actor, legal=(False,)*len(prepared.actor.routes)+(True,))
            return RecoveryDirective(replace(prepared, actor=actor, bt_action=HOLD), reason,
                                     self.latched, nav_override=override)

        if prepared.gate not in ("recovery_only", "primary_only"):
            return hold(prepared.gate)
        if not self.latched and prepared.gate == "primary_only":
            return RecoveryDirective(prepared, "normal", False)
        if not valid_binding:
            return hold("supply_unregistered")
        if settled_supply_task == supply.task_id:
            entitled = supply_confirmed is not None and fresh(supply_confirmed) and supply_confirmed.value
            return hold("recover_at_supply" if entitled else "await_supply_confirmation")
        if prepared.bt_action != supply.task_id:
            return hold("no_admitted_supply_route")
        open_cruise = (open_ordinary and distance_to_supply_m is not None and distance_to_supply_m > 1.40)
        # The drive adapter must still intersect this cap with local safety,
        # obstacle, power, and lateral limits. It is not a speed floor.
        return RecoveryDirective(prepared, "return_to_supply", True,
                                 "ordinary_cruise" if open_cruise else "precise_approach",
                                 1.35 if open_cruise else .50, True)


def submit_recovery(directive, executor, candidates, *, supply, candidate_id, sequence, health):
    """Use the existing cancel/terminal/replace protocol for a BT override.

    The adapter supplies a fresh navigation snapshot and, after cancel
    terminates, asks BT again before attempting to submit the replacement.
    """
    if not directive.nav_override:
        return None
    now = directive.prepared.actor.at_ms/1000
    if not all(health[k] for k in ("alive", "pose_valid", "frame_ready")):
        return executor.watchdog(now_s=now, **health)
    if directive.prepared.bt_action == HOLD:
        return executor.stop(now_s=now, reason=directive.reason)
    candidate = next((c for c in candidates.candidates if c.candidate_id == candidate_id), None)
    if (supply is None or directive.prepared.bt_action != supply.task_id
            or (candidates.map_id, candidates.map_hash, candidates.frame_id) !=
               (supply.map.map_id, supply.map.map_hash, supply.map.frame_id)
            or candidate is None or candidate.kind != "navigate" or candidate.task_type != OWN_SUPPLY
               or candidate.goal_xyzyaw[:2] != supply.goal_xy_m or not candidate.legal or not candidate.reachable):
        return executor.stop(now_s=now, reason="supply_navigation_candidate_mismatch")
    if executor.active is not None and executor.active.candidate != candidate:
        # Do not queue this intent behind the cancel. The adapter must read new
        # HP and route status at the next BT tick before it may submit a goal.
        return executor.stop(now_s=now, reason="return_to_supply_wait_for_terminal")
    intent = TaskIntent(candidate_id, sequence, candidates.version, now)
    return executor.propose(intent, candidates, now_s=now, **health)
