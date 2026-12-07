"""Deterministic UL/UC settlement of normalized offline events.

This is a truth ledger: its snapshots are not policy observations. It does
not generate positioning, hits, or radio data, or consume raw referee packets.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from rl_bt.match_state_replay import Outcome, ROSTERS, rune_opportunities, scoreboard
from rl_bt.match_timeline import ROUND_PROFILES
from rl_bt.uc_rules import rule_facts
from rl_bt.ul_rules import ULControlZone, ul_control_score_delta, ul_facts

UL_ZONES = ("red_highland", "blue_highland", "center")
RUNE_KINDS = ("small", "large")
_LARGE_EFFECT_MS = (30_000, 35_000, 40_000, 45_000, 50_000, 60_000)


@dataclass(frozen=True, slots=True)
class _Event:
    at_ms: int


@dataclass(frozen=True, slots=True)
class RobotHP(_Event):
    team: int
    slot: int
    hp: int
    died: bool = False  # referee-confirmed death; zero HP alone is not a cause


@dataclass(frozen=True, slots=True)
class AttackDamage(_Event):
    team: int
    amount: int  # confirmed, already attributed to the attacking team


@dataclass(frozen=True, slots=True)
class ULActivation(_Event):
    zone: str
    red: bool
    blue: bool


@dataclass(frozen=True, slots=True)
class UCPosition(_Event):
    kind: str  # base or outpost
    side: int  # which physical position, by initial side
    owner: int
    complete: bool


@dataclass(frozen=True, slots=True)
class UCStructureHP(_Event):
    kind: str
    side: int
    hp: int
    rebuilt_for: int | None = None  # confirmed destruction-triggered rebuild, not inferred from HP


@dataclass(frozen=True, slots=True)
class UCAerialStructureLoss(_Event):
    """Already awarded UC structure loss, after any referee modifiers."""
    team: int
    kind: str
    side: int
    hp_lost: int


@dataclass(frozen=True, slots=True)
class RuneStart(_Event):
    team: int
    kind: str


@dataclass(frozen=True, slots=True)
class RuneSuccess(_Event):
    team: int
    kind: str
    arms: int | None = None  # only needed for the large rune


@dataclass(frozen=True, slots=True)
class UCFinalTeamHP(_Event):
    red: int
    blue: int  # all surviving robots, not merely the four ground slots


@dataclass(frozen=True, slots=True)
class ULZoneState:
    owner: int | None
    progress_ms: tuple[int, int]


@dataclass(frozen=True, slots=True)
class UCPositionState:
    owner: int
    complete: bool


@dataclass(frozen=True, slots=True)
class RuneState:
    status: str
    until_ms: int | None
    granted: int
    started: int
    can_start: bool


@dataclass(frozen=True, slots=True)
class UCState:
    base_hp: tuple[int, int]
    outpost_hp: tuple[int, int]
    outpost_last_owner: tuple[int, int]
    base_positions: tuple[UCPositionState, UCPositionState]
    outpost_positions: tuple[UCPositionState, UCPositionState]
    base_defense_from_position: tuple[bool, bool]
    runes: tuple[tuple[RuneState, RuneState], tuple[RuneState, RuneState]]  # team, then kind


@dataclass(frozen=True, slots=True)
class RoundState:
    at_ms: int
    profile: str
    roster: tuple[int, ...]
    robot_hp: tuple[tuple[int, ...], tuple[int, ...]]
    deaths: tuple[int, int]
    control_milli: tuple[int, int]  # 1000 = one control point; exact across samples
    attack_damage: tuple[int, int]
    outcome: Outcome
    ul_zones: tuple[ULZoneState, ...] = ()
    uc: UCState | None = None


def _integer(value, name, maximum=None):
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _side(value):
    return _integer(value, "team or side", 1)


def _kind(value, options):
    if value not in options:
        raise ValueError(f"Expected one of {options}, got {value!r}")
    return value


def _batch_key(profile, event):
    if type(event) is RobotHP:
        return RobotHP, _side(event.team), _kind(_integer(event.slot, "slot"), ROSTERS[profile])
    if type(event) is AttackDamage:
        return AttackDamage, _side(event.team)
    if profile == "ul" and type(event) is ULActivation:
        return ULActivation, _kind(event.zone, UL_ZONES)
    if profile == "uc":
        if type(event) in (UCPosition, UCStructureHP):
            return type(event), _kind(event.kind, ("base", "outpost")), _side(event.side)
        if type(event) is UCAerialStructureLoss:
            _side(event.team)
            return UCStructureHP, _kind(event.kind, ("base", "outpost")), _side(event.side)
        if type(event) in (RuneStart, RuneSuccess):
            return RuneState, _side(event.team), _kind(event.kind, RUNE_KINDS)
        if type(event) is UCFinalTeamHP:
            return UCFinalTeamHP,
    raise ValueError(f"{type(event).__name__} is not an event for {profile}")


class _Ledger:
    def __init__(self, profile, initial_robot_hp):
        self.profile = profile
        self.roster = ROSTERS[profile]
        self.hp = [list(side) for side in initial_robot_hp]
        if len(self.hp) != 2 or any(len(side) != len(self.roster) for side in self.hp):
            raise ValueError("Initial HP must cover both rosters in slot order")
        for team in self.hp:
            for hp in team:
                _integer(hp, "initial robot HP")
        self.at_ms = 0
        self.deaths = [0, 0]
        self.damage = [0, 0]
        self.final_hp = None
        if profile == "ul":
            self.control = [1000 * ul_facts()["initial_control_score"]["value"]] * 2
            self.zones = [ULControlZone() for _ in UL_ZONES]
            self.activations = [(False, False)] * len(UL_ZONES)
        else:
            self.control = [0, 0]
            facts = rule_facts()
            self.structure_limits = {kind: facts[f"{kind}_initial_hp"]["value"] for kind in ("base", "outpost")}
            self.structures = {kind: [cap, cap] for kind, cap in self.structure_limits.items()}
            self.outpost_owner = [0, 1]
            self.positions = {kind: [UCPositionState(0, True), UCPositionState(1, True)]
                              for kind in self.structures}
            self.rates = {kind: facts[f"both_{kind}_positions_control_rate"]["value"] for kind in self.structures}
            self.rune_windows = {}
            self.rune_starts = {}

    def _ul_interval(self, duration):
        zones = [ULControlZone(list(zone.progress), zone.owner) for zone in self.zones]
        if not duration:
            return zones, self.control.copy()
        controlled = [0., 0.]
        for zone, (red, blue) in zip(zones, self.activations, strict=True):
            elapsed = zone.advance(duration_s=duration / 1000, red_active=red, blue_active=blue)
            for i, seconds in enumerate(elapsed):
                controlled[i] += seconds
            # Keep the reused continuous-time zone state on our exact ms grid.
            zone.progress = [round(p * 1000) / 1000 for p in zone.progress]
        delta = ul_control_score_delta(controlled_seconds_by_team=controlled, deaths_by_team=(0, 0))
        return zones, [max(0, prev + round(change * 1000)) for prev, change in zip(self.control, delta, strict=True)]

    def advance(self, target_ms):
        duration = target_ms - self.at_ms
        if self.profile == "ul":
            zones, totals = self._ul_interval(duration)
            if duration and 0 in totals:
                # In an interval without new events control cannot increase.
                # Find the first ms whose ledger reaches zero, before any later events.
                lo, hi = 1, duration
                while lo < hi:
                    mid = (lo + hi) // 2
                    if 0 in self._ul_interval(mid)[1]:
                        hi = mid
                    else:
                        lo = mid + 1
                duration = lo
                zones, totals = self._ul_interval(duration)
            self.zones, self.control = zones, totals
        else:
            for kind, (left, right) in self.positions.items():
                if left.owner == right.owner:
                    self.control[left.owner] += duration * self.rates[kind]
        self.at_ms += duration

    def _rune(self, team, kind, *, terminal=False):
        index = RUNE_KINDS.index(kind)
        granted = rune_opportunities(self.at_ms)[index]
        key = team, kind
        started = self.rune_starts.get(key, 0)
        status, until = self.rune_windows.get(key, ("idle", None))
        if until is not None and self.at_ms >= until:
            status, until = "idle", None
        in_phase = kind == ("small" if self.at_ms < 180_000 else "large")
        return RuneState(status, until, granted, started,
                         not terminal and in_phase and status == "idle" and started < granted)

    def apply(self, events):
        keys = [_batch_key(self.profile, e) for e in events]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Conflicting events for the same state at {self.at_ms} ms")
        aerial_teams = {e.team for e in events if type(e) is UCAerialStructureLoss}
        if aerial_teams & {e.team for e in events if type(e) is AttackDamage}:
            raise ValueError("Reconcile aggregate attack damage overlapping an aerial event")
        # Confirmed position state is installed before validating a confirmed rebuild.
        for e in events:
            if isinstance(e, UCPosition):
                if type(e.complete) is not bool:
                    raise ValueError("Position control needs an explicit completeness flag")
                owner = _side(e.owner)
                if e.kind == "base" and e.complete and owner != e.side:
                    raise ValueError("Only the initial side can fully control a base position")
                self.positions[e.kind][e.side] = UCPositionState(owner, e.complete)
        deaths = [0, 0]
        for e in events:
            if isinstance(e, RobotHP):
                slot = self.roster.index(e.slot)
                value = _integer(e.hp, "robot HP")
                if type(e.died) is not bool or (e.died and (value != 0 or self.hp[e.team][slot] <= 0)):
                    raise ValueError("Confirmed death requires HP to drop from positive to zero")
                deaths[e.team] += int(e.died)
                self.hp[e.team][slot] = value
            elif isinstance(e, AttackDamage):
                self.damage[e.team] += _integer(e.amount, "attack damage")
            elif isinstance(e, ULActivation):
                if type(e.red) is not bool or type(e.blue) is not bool:
                    raise ValueError("Activation needs explicit booleans")
                self.activations[UL_ZONES.index(e.zone)] = (e.red, e.blue)
            elif isinstance(e, UCStructureHP):
                hp = _integer(e.hp, "structure HP", self.structure_limits[e.kind])
                if e.rebuilt_for is not None:
                    team = _side(e.rebuilt_for)
                    if (e.kind != "outpost" or hp != 500 or team == self.outpost_owner[e.side]
                            or self.positions["outpost"][e.side] != UCPositionState(team, True)):
                        raise ValueError("Rebuild requires a confirmed outpost transfer to a new full owner at 500 HP")
                    self.outpost_owner[e.side] = team
                elif e.kind == "outpost" and self.structures[e.kind][e.side] == 0 and hp:
                    raise ValueError("Outpost HP recovery from zero requires a confirmed rebuild")
                self.structures[e.kind][e.side] = hp
            elif isinstance(e, UCAerialStructureLoss):
                previous = self.structures[e.kind][e.side]
                loss = _integer(e.hp_lost, "confirmed structure HP loss", previous)
                owner = e.side if e.kind == "base" else self.outpost_owner[e.side]
                if not loss or e.team == owner:
                    raise ValueError("Expected confirmed HP loss on an opposing structure")
                self.structures[e.kind][e.side] -= loss
                self.damage[e.team] += loss
            elif isinstance(e, RuneStart):
                state = self._rune(e.team, e.kind, terminal=self.at_ms == ROUND_PROFILES["uc"].duration_ms)
                if not state.can_start:
                    raise ValueError("No available rune start in this state or phase")
                key = e.team, e.kind
                self.rune_starts[key] = state.started + 1
                self.rune_windows[key] = "activating", self.at_ms + 20_000
            elif isinstance(e, RuneSuccess):
                if e.kind == "small" and self.at_ms >= 180_000:
                    raise ValueError("Small rune success at or after phase boundary requires reconciliation")
                if self._rune(e.team, e.kind).status != "activating":
                    raise ValueError("Rune success requires an unexpired activation window")
                if e.kind == "small":
                    if e.arms is not None:
                        raise ValueError("Small rune success does not use the large rune arm count")
                    duration = 45_000
                else:
                    arms = _integer(e.arms, "large rune arm count", 10)
                    if arms < 5:
                        raise ValueError("Large rune needs 5 to 10 activated arms")
                    duration = _LARGE_EFFECT_MS[arms - 5]
                self.rune_windows[e.team, e.kind] = "active", self.at_ms + duration
            elif isinstance(e, UCFinalTeamHP):
                if self.at_ms != ROUND_PROFILES["uc"].duration_ms:
                    raise ValueError("Whole-team HP reconciliation is only used at timeout")
                self.final_hp = _integer(e.red, "red final team HP"), _integer(e.blue, "blue final team HP")
        for i, count in enumerate(deaths):
            self.deaths[i] += count
        if self.profile == "ul":
            delta = ul_control_score_delta(controlled_seconds_by_team=(0, 0), deaths_by_team=deaths)
            self.control = [max(0, c + round(d * 1000)) for c, d in zip(self.control, delta, strict=True)]

    def snapshot(self):
        ul = self.profile == "ul"
        ground_hp = tuple(map(sum, self.hp))
        result = scoreboard(self.profile, elapsed_ms=self.at_ms, control=self.control, damage=self.damage,
                            remaining_hp=ground_hp if ul else self.final_hp or (0, 0),
                            base_hp=None if ul else self.structures["base"])
        if result.reason == "draw" and not ul and self.final_hp is None:
            result = Outcome(True, None, "remaining_hp_requires_referee_reconciliation")
        zones = ()
        uc = None
        if ul:
            zones = tuple(ULZoneState(z.owner, tuple(round(p * 1000) for p in z.progress)) for z in self.zones)
        else:
            outposts = tuple(self.positions["outpost"])
            uc = UCState(tuple(self.structures["base"]), tuple(self.structures["outpost"]), tuple(self.outpost_owner),
                         tuple(self.positions["base"]), outposts,
                         tuple(p == UCPositionState(i, True) for i, p in enumerate(outposts)),
                         tuple(tuple(self._rune(i, k, terminal=result.done) for k in RUNE_KINDS) for i in range(2)))
        return RoundState(self.at_ms, self.profile, self.roster, tuple(map(tuple, self.hp)), tuple(self.deaths),
                          tuple(self.control), tuple(self.damage), result, zones, uc)


def settle_round(profile, initial_robot_hp, events=(), *, sample_period_ms=500, snapshot_times_ms=None):
    """Return regular snapshots and exactly one terminal snapshot.

    All events at a timestamp form one batch, applied after integrating the
    preceding interval and before scoring that timestamp. Changes to the same
    state key need caller reconciliation. Events after an early end are ignored.
    """
    duration = ROUND_PROFILES[profile].duration_ms
    period = _integer(sample_period_ms, "sample period")
    if not period:
        raise ValueError("Sample period must be positive")
    pending = {}
    for event in events:
        if not isinstance(event, _Event):
            raise TypeError("Expected normalized settlement events")
        at = _integer(event.at_ms, "event time", duration)
        pending.setdefault(at, []).append(event)
    sample_times = (set(range(0, duration, period)) if snapshot_times_ms is None else
                    {_integer(t, "snapshot time", duration-1) for t in snapshot_times_ms})
    ledger = _Ledger(profile, initial_robot_hp)
    result = []
    for t in sorted(sample_times | pending.keys() | {duration}):
        ledger.advance(t)
        if ledger.at_ms == t:
            ledger.apply(pending.get(t, ()))
        frame = ledger.snapshot()
        if frame.outcome.done:
            return (*result, frame)
        if t in sample_times:
            result.append(frame)
    raise RuntimeError("The nominal deadline did not settle the round")
