"""Seeded late-round UC decision fixture on registered engineering approaches."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from types import MappingProxyType

import numpy as np

from rl_bt.match_area_replan import prepare_arrived_frame
from rl_bt.match_decision_replay import HOLD
from rl_bt.match_settlement import AttackDamage, RobotHP, UCFinalTeamHP, UCPosition, UCStructureHP, settle_round
from rl_bt.match_state_replay import ROSTERS
from rl_bt.match_switch_value import DURATION, return_components
from rl_bt.match_timeline import Frame, Sample
from rl_bt.uc_advantage_tasks import (BASE_FIELDS, BUFF_FIELDS, PRESSURE, PUSH, BaseStatus, FortressArmor,
                                     choose, incoming_multiplier)

ACTIONS = (HOLD, PRESSURE, PUSH)
STEP_MS = 1000
START_MS = 220_000
HORIZON = 24
TTL_MS = 1500
HP = ((400, 300, 300, 410),)*2
# Deliberately abstract styles: location pressure and dwell, not weapon control.
ROLE_STYLES = (
    ("highland_hold", "base_hold", "outpost_hold"),
    ("highland_hold", "base_hold", "rotate"),
    ("highland_hold", "base_hold", "rotate"),
    ("base_hold", "outpost_hold", "rotate"),
)
# Distinct pressure compositions. Shift is reserved for evaluation.
FOLDS = ("train", "validation", "test", "shift")
SITES = ("staging", PRESSURE, PUSH, "outpost")
WEIGHT = (2, 1, 1, 1)
PACKETS = ("regular", "base", "buff", "clear")


@dataclass(frozen=True, slots=True)
class World:
    side: int
    own_hp: int
    base_hp: int
    flipped_time: int | None
    retake_tick: int
    styles: tuple[str, ...]
    sites: tuple[tuple[str, ...], ...]   # ticks × UC roster (1, 3, 4, 7)
    armor: tuple[BaseStatus, ...]
    buffs: tuple[tuple[int, ...], ...]  # units of RobotBuff, attack is an effective % in this fixture
    delivery: tuple[tuple[int, ...], ...]  # -1 no receipt; else age in ticks
    pressure_noise: tuple[int, ...]
    ally_outpost_lost_tick: int = HORIZON+1
    prior_other_control: int = 0


@dataclass(frozen=True, slots=True)
class Step:
    tick: int
    at_site: str
    selected: str
    admissible: tuple[bool, ...]
    status: BaseStatus
    enemy_base_hp: int
    own_hp: int
    base_loss: int
    cancelled: bool


def draw_world(rng, fold, side, *, base_hp_pool=None):
    enemy = 1 - side
    if fold not in FOLDS or enemy not in (0, 1):
        raise ValueError("Unknown fold or side")
    flips = bool(rng.random() < .83)
    flipped = START_MS - int(rng.integers(12, 61))*STEP_MS if flips else None
    start_fortress = int(rng.integers(-19, -6))
    role_styles = tuple(str(rng.choice(options)) for options in ROLE_STYLES)
    # Independent role styles stay fixed through the episode. A separate
    # holdout changes timing/correlation without exposing the regime to the actor.
    phase = rng.integers(0, 9, size=len(ROSTERS["uc"]))
    dwell = (3 if fold == "shift" else 6)
    nominal = {"highland_hold": PRESSURE, "base_hold": PUSH, "outpost_hold": "outpost"}
    def positions(t):
        return tuple((SITES[(t//dwell+int(phase[i])) % len(SITES)] if style == "rotate"
                      else ("staging" if (t+int(phase[i])) % 11 < 2 else nominal[style]))
                     for i, style in enumerate(role_styles))
    sites = tuple(positions(t) for t in range(HORIZON))
    p_retake = (.46 if fold == "shift" else .23) + .08 * role_styles.count("outpost_hold")
    retake = int(rng.integers(4, 21)) if flips and rng.random() < p_retake else HORIZON+1
    interrupted = rng.random() < .35
    gap = int(rng.integers(2, 6))
    radar = bool(rng.random() < .35)
    buff_start = int(rng.integers(2, 15))
    attack = int(rng.choice((100, 125, 150)))
    defense = int(rng.choice((0, 25, 50)))
    vulnerability = int(rng.choice((0, 25, 75, 100)))
    recovery = int(rng.choice((0, 0, 0, 3)))
    cooling = int(rng.choice((0, 0, 10, 25)))
    armor, buffs = [], []
    clock = FortressArmor()
    for t in range(-20, HORIZON):
        now = START_MS + t*STEP_MS
        owned = (flipped is not None and now >= flipped and t < retake)
        active = start_fortress <= t < 8 and (not interrupted or not -5 <= t < -5+gap)
        # This RFID activation event is provided by a separate ally fixture;
        # reaching the approach or occupying high ground cannot supply it.
        clock.step(now, opponent_outpost_ours=owned, confirmed_activation=active)
        if t < 0:
            continue
        armor.append(clock.status(has_full_base_defense=not owned))
        # Short, independent sources. Rate changes are visible only if delivered.
        # The 100% fortress vulnerability is used by the ally clock, not
        # incorrectly attributed to the sentry approaching from outside.
        current_vuln = max(vulnerability if t < buff_start else vulnerability//2, 15 if radar and 5 <= t < 15 else 0)
        buffs.append((recovery if t < 6 else 0, cooling, defense, current_vuln, attack if t < 12 else 100))
    dropout = (.23 if fold == "shift" else .10)
    outage = int(rng.integers(3, 13)) if rng.random() < (.45 if fold == "shift" else .25) else -5
    delivery = tuple(tuple(-1 if rng.random() < dropout or (k in (0, 1) and outage <= t < outage+3)
                           else int(rng.choice((0, 1, 2), p=(.77, .20, .03)))
                           for k in range(len(PACKETS))) for t in range(HORIZON))
    own_hp = int(rng.choice((95, 240, 300, 410), p=(.06, .22, .24, .48)))
    base_hp = int(rng.choice((220, 430, 680, 1000, 2300) if base_hp_pool is None else base_hp_pool))
    noise = tuple(map(int, rng.integers(0, 4, HORIZON)))
    # A scripted off-screen outpost loss can let the opposing team score
    # after its recapture. The actor sees only the delivered score so far.
    loss = (int(rng.integers(6, 22)) if rng.random() < (.38 if fold == "shift" else .23)
            + .16*role_styles.count("outpost_hold") else HORIZON+1)
    prior = int(rng.choice((0, 0, 15, 40, 65))) if base_hp_pool is not None else 0
    return World(side, own_hp, base_hp, flipped, retake, role_styles, sites, tuple(armor), tuple(buffs),
                 delivery, noise, loss, prior)


def opening_events(world):
    enemy = 1-world.side
    prior = ()
    if world.prior_other_control:
        t_end = 100_000
        prior = (UCPosition(t_end-world.prior_other_control*STEP_MS, "outpost", world.side, enemy, False),
                 UCPosition(t_end, "outpost", world.side, world.side, True))
    if world.flipped_time is None:
        return prior
    return (*prior, UCPosition(world.flipped_time, "outpost", enemy, world.side, False))


def public_frame(world, history, recent, tick):
    """Deliver only source-time samples, keep each field's monotonic watermark."""
    now = START_MS + STEP_MS*tick
    for index, age in enumerate(world.delivery[tick]):
        origin = tick-age
        if age < 0 or origin < 0:
            continue
        at = START_MS + STEP_MS*origin
        for key, value in history[origin][index].items():
            if key not in recent or recent[key].source_ms < at:
                recent[key] = Sample(value, at, now)
    fresh = {k: v for k, v in recent.items() if now-v.source_ms <= TTL_MS}
    return Frame(now, "decision", DURATION-now, MappingProxyType(fresh))


def sample_groups(world, tick, health, base_hp):
    now = START_MS + STEP_MS*tick
    control_until = min(now, START_MS+min(world.retake_tick, world.ally_outpost_lost_tick)*STEP_MS)
    points = (control_until-world.flipped_time)//1000 if world.flipped_time is not None else 0
    opposing_start = max(world.ally_outpost_lost_tick, world.retake_tick if world.flipped_time is not None else 0)
    opposing_points = world.prior_other_control+max(0, tick-opposing_start)
    visits = world.sites[tick]
    return (dict(phase=4, own_hp=health, own_max_hp=410, ally_control=points, other_control=opposing_points),
            dict(zip(BASE_FIELDS, (int(world.armor[tick]), base_hp), strict=True)),
            dict(zip(BUFF_FIELDS, world.buffs[tick], strict=True)),
            {f"{k}_clear": visits.count(k) < 2 for k in (PRESSURE, PUSH)})


def admission(snapshot, frame, *, legacy_gate=False):
    prepared = prepare_arrived_frame("uc", frame, original=snapshot)
    result = choose(prepared, frame, ttl_ms=TTL_MS, require_push_control_lead=legacy_gate)
    return result, (True, result.pressure_reason is None, result.push_reason is None)


def opening(snapshot, world, *, legacy_gate=False):
    now = START_MS
    data = [sample_groups(world, 0, world.own_hp, world.base_hp)]
    frame = public_frame(world, data, {}, 0)
    result, legal = admission(snapshot, frame, legacy_gate=legacy_gate)
    names = ("own_hp", "ally_control", "other_control", *BASE_FIELDS, *BUFF_FIELDS, *(f"{k}_clear" for k in ACTIONS[1:]))
    scales = (410, 90, 90, 2, 10_000, 10, 30, 100, 100, 150, 1, 1)
    values = [frame.fields[k].value/s if k in frame.fields else 0. for k,s in zip(names, scales, strict=True)]
    known = [float(k in frame.fields) for k in names]
    eta = [p.ordinary.eta_s/30 if p.ordinary else 0. for p in snapshot.proposals]
    if frame.at_ms != now:
        raise AssertionError("Invalid opening clock")
    return result, legal, (*values, *known, *eta)


def heat_and_nominal_effect(heat, cooling, attack):
    """Task-level resource proxy; no projectile or target tracking model."""
    heat = max(0, heat-(20+cooling))
    if heat+25 > 60:
        return heat, 0
    # The scenario supplies an effective attack multiplier (100 = nominal).
    return heat+25, (45*attack+50)//100


def rollout(snapshot, world, selected, *, legacy_gate=False, with_terminal=False, start_delay_ticks=0):
    """Run one commitment. Lost admission cancels it, without automatic replacement."""
    if type(start_delay_ticks) is not int or not 0<=start_delay_ticks<HORIZON or (selected==HOLD and start_delay_ticks):
        raise ValueError("Only a dispatched branch can have a bounded arrival delay")
    _, legal, _ = opening(snapshot, world, legacy_gate=legacy_gate)
    if selected not in ACTIONS or not legal[ACTIONS.index(selected)]:
        raise ValueError("Only a legal opening action can generate a branch")
    action = selected
    arrival = (start_delay_ticks+ceil(next(p.ordinary.eta_s for p in snapshot.proposals if p.target.task_id == selected))
               if selected != HOLD else HORIZON+1)
    side, enemy = world.side, 1-world.side
    events = [*opening_events(world), UCStructureHP(START_MS, "base", enemy, world.base_hp),
              RobotHP(START_MS, side, 7, world.own_hp)]
    if world.retake_tick < HORIZON and world.flipped_time is not None:
        events.append(UCPosition(START_MS+world.retake_tick*STEP_MS, "outpost", enemy, enemy, True))
    if world.ally_outpost_lost_tick < HORIZON:
        events.append(UCPosition(START_MS+world.ally_outpost_lost_tick*STEP_MS, "outpost", side, enemy, False))
    own, base, heat = world.own_hp, world.base_hp, 0
    history, recent, trace = [], {}, []
    for t in range(HORIZON):
        now = START_MS + t*STEP_MS
        history.append(sample_groups(world, t, own, base))
        frame = public_frame(world, history, recent, t)
        # Masks are refreshed at each script tick. HOLD never receives a new task.
        _, legal = admission(snapshot, frame, legacy_gate=legacy_gate)
        cancelled = action != HOLD and (not legal[ACTIONS.index(action)] or not own)
        if cancelled:
            action = HOLD
        site = action if action != HOLD and t >= arrival else "staging"
        d, loss = 0, 0
        if own:
            recovery, cooling, defense, vulnerability, attack = world.buffs[t]
            visitors = sum(w for s, w in zip(world.sites[t], WEIGHT, strict=True) if s == site)
            base_exposure = 3 if site == "staging" else 0 if site == PRESSURE else 4
            incoming = (2*visitors+base_exposure+world.pressure_noise[t])*incoming_multiplier((defense,), (vulnerability,))
            d = max(0, int(incoming+.5))
            own_next = max(0, min(410, own+(410*recovery+50)//100-d))
            if own_next != own:
                events.append(RobotHP(now+STEP_MS, side, 7, own_next, own_next == 0))
            # Truth-side veto is independent of potentially delayed public status.
            if site == PUSH and world.armor[t] == BaseStatus.ARMOR_OPEN and own_next > 0:
                heat, credit = heat_and_nominal_effect(heat, cooling, attack)
                loss = min(credit, base)
            else:
                heat = max(0, heat-20-cooling)
            own = own_next
        if loss:
            base -= loss
            events.extend((UCStructureHP(now+STEP_MS, "base", enemy, base), AttackDamage(now+STEP_MS, side, loss)))
        trace.append(Step(t, site, action, legal, world.armor[t], base, own, loss, cancelled))
        if base == 0:
            break
    ground_remaining = [sum(HP[0]), sum(HP[1])]
    ground_remaining[side] += own - 410
    events.append(UCFinalTeamHP(DURATION, *ground_remaining))
    terminal, = settle_round("uc", HP, events, snapshot_times_ms=())
    if base == 0 and (terminal.outcome.reason != "base_destroyed" or
                      terminal.at_ms != START_MS+(trace[-1].tick+1)*STEP_MS):
        raise ValueError("Confirmed base finish did not stop the match at the damage receipt")
    winner_component, margin = return_components(terminal)
    outcome = (winner_component if side == 0 else -winner_component, margin if side == 0 else -margin)
    return (outcome, tuple(trace), terminal) if with_terminal else (outcome, tuple(trace))
