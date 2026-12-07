"""One permitted replan using expiring public area samples and cached CAD routes."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, dist
from types import MappingProxyType

from rl_bt.match_area_replay import AreaLayout, Presence, interaction_events
from rl_bt.match_decision_replay import HOLD, prepare_decision, settlement_public_sample
from rl_bt.match_settlement import RoundState, UCAerialStructureLoss, UCFinalTeamHP, settle_round
from rl_bt.match_timeline import Frame, ROUND_PROFILES, Sample, TimedField, replay
from rl_bt.uc_aerial_clearance import AerialClearance
from rl_bt.uc_rules import rule_facts

ORIGIN = "origin"
POLICIES = ("eta_fixed", "public_fixed", "public_replan")


@dataclass(frozen=True, slots=True)
class Leg:
    source: str
    target: str
    depart_ms: int
    arrive_ms: int


@dataclass(frozen=True, slots=True)
class ReplayResult:
    initial_choice: str
    initial_cues: tuple[tuple[str, bool | None], ...]
    legs: tuple[Leg, ...]
    switch_cues: tuple[tuple[str, bool | None], ...]
    own_presence: tuple[Presence, ...]
    terminal: RoundState
    opening_clearance: tuple[tuple[str, bool | None], ...] = ()
    switch_clearance: tuple[tuple[str, bool | None], ...] = ()


def area_observations(profile, layout, reports, *, ttl_ms, snapshot_times_ms=None):
    """Local confirmed occupancy, analogous to a sensor, not referee truth.

    False requires positive evidence of coverage. Missing, delayed past TTL or
    unsampled areas are unknown. No inference from a missing opponent track.
    """
    names = {site.task_id for site in layout.sites if site.area is not None}
    packets = tuple(reports)
    if type(ttl_ms) is not int or ttl_ms <= 0 or any(
            e.name not in names or type(e.value) is not bool for e in packets):
        raise ValueError("Expected timestamped Boolean reports for bound sites and a positive TTL")
    return replay(ROUND_PROFILES[profile], packets, ttl_ms=dict.fromkeys(names, ttl_ms),
                  snapshot_times_ms=snapshot_times_ms)


def _route_bank(profile, layout: AreaLayout, route_bank, origin_xy):
    if profile != layout.map.scene:
        raise ValueError("Area layout and replay profile differ")
    sites = {s.task_id: s for s in layout.sites}
    if len(sites) != len(layout.sites) or ORIGIN in sites or set(route_bank) != {ORIGIN, *sites}:
        raise ValueError("Route bank must cover the origin and each distinct site")
    for source, snap in route_bank.items():
        if snap.key.map != layout.map or {p.target.task_id for p in snap.proposals} != set(sites):
            raise ValueError("Route bank identity or candidate set differs from area layout")
        start = origin_xy if source == ORIGIN else sites[source].goal_xy_m
        for p in snap.proposals:
            if p.target.goal_xy_m != sites[p.target.task_id].goal_xy_m:
                raise ValueError("Route endpoint differs from area layout")
            path = p.ordinary.path_xy_m if p.ordinary is not None else None
            if path is not None and (not path or dist(path[0], start) > 1e-8
                                     or dist(path[-1], p.target.goal_xy_m) > 1e-8):
                raise ValueError("Route witness does not start at its declared source and end at target")
    return sites


def _public_choice(actor, cues, rates, duration, current, minimum_gain_milli):
    """Heuristic ranker; only compare sites supported by current observations."""
    visible = dict(cues)
    choices = []
    current_value = 0
    for row, legal in zip(actor.routes, actor.legal[:-1], strict=True):
        key = row.task_id
        if not legal or (rates[key] and visible[key] is not False):
            continue
        finish = actor.at_ms + ceil(row.eta_s * 1000) + (5000 if rates[key] else 0)
        value = rates[key] * max(0, duration - finish)
        choices.append((value, -finish, key))
        if current == key:
            current_value = value
    if not choices:
        return None
    value, _, selected = max(choices)
    if current != ORIGIN and value < current_value + minimum_gain_milli:
        return None
    return selected if value > 0 else None


def prepare_arrived_decision(state, *, team, max_hp, original):
    """Build the same public input for a settled state at a known route origin."""
    profile = state.profile
    p = ROUND_PROFILES[profile]
    samples = settlement_public_sample(state, team=team, received_ms=state.at_ms, own_max_hp=max_hp or None)
    frame = Frame(state.at_ms, "decision", p.duration_ms - state.at_ms,
                  MappingProxyType({e.name: Sample(e.value, e.source_ms, e.at_ms) for e in samples}))
    return prepare_arrived_frame(profile, frame, original=original)


def prepare_arrived_frame(profile, frame, *, original, radio_map=None):
    """Refresh the cached route snapshot for a decision using delivered telemetry."""
    p = ROUND_PROFILES[profile]
    key = replace(original.key, sequence=frame.at_ms // p.decision_period_ms)
    current = replace(original, key=key, generated_at_s=frame.at_ms / 1000)
    return prepare_decision(profile, frame, current, expected_key=key, radio_map=radio_map)


def replay_policies(profile, *, layout, route_bank, origin_xy, initial_robot_hp, team,
                    reports=(), background=(), ttl_ms=1500, minimum_gain_milli=10_000,
                    uc_final_team_hp=None, aerial_clearance: AerialClearance | None = None,
                    confirmed_aerial_losses=(), own_max_hp=None):
    """Run an ETA baseline and the same public scorer with/without a second leg.

    All policies share the settlement and reports. A second dispatch can only
    occur on a 2 Hz tick after arrival, and leaves from the arrived position.
    Arrival only changes occupancy; transit never grants any area effect.
    """
    if type(team) is not int or team not in (0, 1) or type(minimum_gain_milli) is not int or minimum_gain_milli < 0:
        raise ValueError("Expected valid team and minimum score gain")
    sites = _route_bank(profile, layout, route_bank, origin_xy)
    p = ROUND_PROFILES[profile]
    cues = area_observations(profile, layout, reports, ttl_ms=ttl_ms)
    losses = tuple(confirmed_aerial_losses)
    if losses and (profile != "uc" or any(type(e) is not UCAerialStructureLoss for e in losses)):
        raise ValueError("Only confirmed UC aerial structure losses belong in this replay")
    clearance = None
    if aerial_clearance is not None:
        slots = {(source, row.target.task_id) for source, snap in route_bank.items()
                 for row in snap.proposals if row.ordinary is not None and source != row.target.task_id}
        clearance = aerial_clearance.frames(profile, layout.map, slots)
    background = tuple(background)
    facts = rule_facts() if profile == "uc" else None
    rates = {name: 0 if s.area is None or s.area.side == team else 1 if profile == "ul" else
             facts[f"both_{s.area.kind}_positions_control_rate"]["value"] for name, s in sites.items()}
    if uc_final_team_hp is not None and profile != "uc":
        raise ValueError("Final whole-team HP is for UC only")
    final = () if uc_final_team_hp is None else (UCFinalTeamHP(p.duration_ms, *uc_final_team_hp),)
    # A scenario can start injured; the capacity comes from its status feed.
    max_hp = initial_robot_hp[team][-1] if own_max_hp is None else own_max_hp

    def settle(legs):
        own = []
        for i, leg in enumerate(legs):
            end = legs[i+1].depart_ms if i+1 < len(legs) else p.duration_ms
            area = sites[leg.target].area
            if area is not None and leg.arrive_ms < end:
                own.append(Presence(area, team, leg.arrive_ms, end))
        events = interaction_events(profile, (*background, *own))
        states = settle_round(profile, initial_robot_hp, (*events, *losses, *final))
        stop = states[-1].at_ms
        return states, tuple(replace(w, end_ms=min(w.end_ms, stop)) for w in own if w.start_ms < stop)

    def decision(state, source):
        i = state.at_ms // p.decision_period_ms
        prepared = prepare_arrived_decision(state, team=team, max_hp=max_hp, original=route_bank[source])
        public = tuple((name, cues[i].fields[name].value if name in cues[i].fields else None) for name in sites)
        checks = ()
        if clearance is not None:
            prepared, checks = aerial_clearance.admit(prepared, source, clearance[i])
        return prepared, public, checks

    def leg(actor, here, target):
        if target in (here, HOLD, None):
            return None
        row = next(r for r, ok in zip(actor.routes, actor.legal[:-1], strict=True) if r.task_id == target and ok)
        return Leg(here, target, actor.at_ms, actor.at_ms + ceil(row.eta_s * 1000))

    initial, _ = settle(())
    if initial[0].outcome.done:
        return {policy: ReplayResult(HOLD, (), (), (), (), initial[0]) for policy in POLICIES}
    prepared, opening, opening_clearance = decision(initial[0], ORIGIN)
    outputs = {}
    for policy in POLICIES:
        choice = prepared.bt_action if policy == "eta_fixed" else (
            _public_choice(prepared.actor, opening, rates, p.duration_ms, ORIGIN, minimum_gain_milli)
            or prepared.bt_action)
        first = leg(prepared.actor, ORIGIN, choice)
        legs = (first,) if first is not None else ()
        states, own = settle(legs) if legs else (initial, ())
        used = ()
        switch_clearance = ()
        if policy == "public_replan":
            for state in states[1:-1]:
                if first is not None and state.at_ms < first.arrive_ms:
                    continue
                evidence = cues[state.at_ms // p.decision_period_ms].fields
                if not evidence:
                    continue
                here = first.target if first is not None else ORIGIN
                d, public, checks = decision(state, here)
                target = _public_choice(d.actor, public, rates, p.duration_ms, here, minimum_gain_milli)
                second = leg(d.actor, here, target)
                if second is not None:
                    legs = (*legs, second)
                    states, own = settle(legs)
                    used = public
                    switch_clearance = checks
                    break
        outputs[policy] = ReplayResult(choice, opening, legs, used, own, states[-1], opening_clearance,
                                       switch_clearance)
    return outputs
