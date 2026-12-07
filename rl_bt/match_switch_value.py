"""Single-decision UC offline action values with shared BT admission."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from rl_bt.match_area_replan import ORIGIN, _public_choice, _route_bank, area_observations, prepare_arrived_decision
from rl_bt.match_area_replay import Presence, interaction_events
from rl_bt.match_settlement import RobotHP, RoundState, UCAerialStructureLoss, UCFinalTeamHP, settle_round
from rl_bt.match_state_replay import observation_schema
from rl_bt.match_timeline import ROUND_PROFILES

DURATION = ROUND_PROFILES["uc"].duration_ms
TICK = ROUND_PROFILES["uc"].decision_period_ms
HISTORY_MS = (11_000, 7_000, 3_000)
FEATURES = ("remaining_fraction", "eta_fraction_40s", "hp_fraction", "control_margin_fraction",
            "own_outpost_hp_fraction", "own_outpost_complete", "incumbent_complete_or_temporary",
            "incumbent_observed_occupied", "incumbent_occupancy_known", "target_age_fraction",
            *(f"target_lag_{lag}_{kind}" for lag in HISTORY_MS for kind in ("occupied", "known")))
INCUMBENT_HISTORY = tuple(f"incumbent_lag_{lag}_{kind}" for lag in HISTORY_MS for kind in ("occupied", "known"))


@dataclass(frozen=True, slots=True)
class SwitchPair:
    at_ms: int
    permitted: bool
    features: tuple[float, ...]
    keep: RoundState
    switch: RoundState | None


def return_components(state):
    """Win/draw/loss and control margin; no reward for speed or movement."""
    if not state.outcome.done or (state.outcome.winner is None and state.outcome.reason != "draw"):
        raise ValueError("An unresolved terminal cannot label training")
    result = 0 if state.outcome.winner is None else 1 if state.outcome.winner == 0 else -1
    margin = (state.control_milli[0] - state.control_milli[1]) / 1000
    return result, margin


def objective(result, margin):
    return result + .25 * margin / 1680.  # max nominal control = (1+3)*420


class UCSwitchBenchmark:
    """Reproduce a near commitment, then compare remaining there with one legal switch."""

    def __init__(self, layout, route_bank, origin_xy):
        self.layout = layout
        self.bank = route_bank
        self.sites = _route_bank("uc", layout, route_bank, origin_xy)
        if set(self.sites) != {"near", "far"} or any(self.sites[n].area is None for n in self.sites):
            raise ValueError("Expected a two-site UC region benchmark")
        self.arrival = self._travel(ORIGIN, "near")
        self.transfer = self._travel("near", "far")
        self.slots = {(source, r.target.task_id) for source, snap in route_bank.items() for r in snap.proposals
                      if r.ordinary is not None and source != r.target.task_id}

    def _travel(self, source, target):
        route = next(p.ordinary for p in self.bank[source].proposals if p.target.task_id == target)
        if route is None:
            raise ValueError("Missing ordinary route for switch benchmark")
        return ceil(route.eta_s * 1000)

    def compare(self, *, at_ms, ground_reports, clearance, background, own_hp=410, aerial_losses=(),
                incumbent_history=False, hp_update_ms=None):
        if type(at_ms) is not int or at_ms % TICK or not max(self.arrival, max(HISTORY_MS)) <= at_ms < DURATION:
            raise ValueError("Decision time must be a live tick after arrival")
        aerial_losses = tuple(aerial_losses)
        if any(type(e) is not UCAerialStructureLoss for e in aerial_losses):
            raise ValueError("Expected confirmed UC structure events")
        if ("near", "far") not in clearance.monitored:
            raise ValueError("Switch must use the monitored directed route")
        hp = ((400, 300, 300, 410),) * 2
        # An unrelated confirmed HP update exercises the same health gate in both branches.
        update = at_ms if hp_update_ms is None else hp_update_ms
        if type(update) is not int or not 0 <= update <= at_ms:
            raise ValueError("HP update must already have happened at the decision tick")
        fixed = (*aerial_losses, RobotHP(update, 0, 7, own_hp), UCFinalTeamHP(DURATION, 1000 + own_hp, 1410))
        background = tuple(background)

        def settle(*own):
            events = interaction_events("uc", (*background, *own))
            return settle_round("uc", hp, (*events, *fixed), sample_period_ms=at_ms)

        near, far = self.sites["near"].area, self.sites["far"].area
        keep = settle(Presence(near, 0, self.arrival, DURATION))
        current = next((s for s in keep if s.at_ms == at_ms and not s.outcome.done), None)
        if current is None:
            return SwitchPair(at_ms, False, (), keep[-1], None)
        frames = area_observations("uc", self.layout, ground_reports, ttl_ms=1500)
        clear = clearance.frames("uc", self.layout.map, self.slots)
        now = frames[at_ms // TICK]
        prepared = prepare_arrived_decision(current, team=0, max_hp=410, original=self.bank["near"])
        prepared, _ = clearance.admit(prepared, "near", clear[at_ms // TICK])
        got = tuple((name, now.fields[name].value if name in now.fields else None) for name in self.sites)
        eligible = _public_choice(prepared.actor, got, {"near": 1, "far": 3}, DURATION, "near", 10_000) == "far"
        if not eligible:
            return SwitchPair(at_ms, False, (), keep[-1], None)
        f = prepared.actor.telemetry
        public = {n: v for n, v, k in zip(observation_schema("uc").fields, f.values, f.known, strict=True) if k}
        oldest = []
        for name in (("far", "near") if incumbent_history else ("far",)):
            for lag in HISTORY_MS:
                sample = frames[(at_ms - lag) // TICK].fields.get(name)
                oldest.extend((float(sample is not None and sample.value), float(sample is not None)))
        features = ((DURATION-at_ms)/DURATION, self.transfer/40_000., public["own_hp"]/410,
                    (public["ally_control"]-public["other_control"])/1680., public["outpost_r_hp"]/1000.,
                    float(public["r_outpost_position_control"] == 0), float(public["b_outpost_position_control"] != 2),
                    float(dict(got)["near"] is True), float(dict(got)["near"] is not None),
                    (at_ms-now.fields["far"].source_ms)/1500., *oldest)
        arrived = at_ms + self.transfer
        prior = (Presence(near, 0, self.arrival, at_ms),) if self.arrival < at_ms else ()
        if arrived >= DURATION:
            raise AssertionError("Rule proposed an arrival beyond the match")
        switched = settle(*prior, Presence(far, 0, arrived, DURATION))
        before = next(s for s in switched if s.at_ms == at_ms)
        if before != current:
            raise AssertionError("Paired futures changed state before dispatch")
        return SwitchPair(at_ms, True, features, keep[-1], switched[-1])
