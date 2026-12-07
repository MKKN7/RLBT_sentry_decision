"""420 s UC decision demo: synthetic cues, CAD grid travel, simulated referee ledger."""

from dataclasses import asdict, dataclass, replace
from math import ceil, dist

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra

from rl_bt.healing import HealingEligibility, settle_healing, uc_passive_healing_rate
from rl_bt.inspection_planner_bridge import InspectionSnapshot, InspectionTarget, OrdinaryRoute, PlannedInspection, SnapshotKey
from rl_bt.match_area_replay import Area, Presence, interaction_events
from rl_bt.match_decision_replay import HOLD, rank_shadow
from rl_bt.match_settlement import RobotHP, RuneStart, RuneSuccess, UCStructureHP, settle_round
from rl_bt.match_timeline import Frame, ROUND_PROFILES, Sample
from rl_bt.supply_recovery import OWN_SUPPLY, SupplyBinding, SupplyRecoveryBT
from rl_bt.tunnel_routing import _ordinary_graph


END = ROUND_PROFILES["uc"].duration_ms
TICK = ROUND_PROFILES["uc"].decision_period_ms
HP = ((400, 300, 300, 410),) * 2
LOW_AT, DOWN_AT, UP_AT = 254_000, 304_000, 316_000
CLEARANCE_M, SPEED, DOCK_SPEED, DOCK_M = .40, 1.35, .50, 1.4


@dataclass(frozen=True)
class Point:
    label: str
    xy: tuple[float, float]
    area: Area | None = None


POINTS = {
    OWN_SUPPLY: Point("红补给", (3.82, 8.86)),
    "guard": Point("红基地守点", (6.30, 6.00), Area("base", 0)),
    "out_r": Point("红前哨", (7.00, 10.00), Area("outpost", 0)),
    "wing_rn": Point("红北侧翼", (9.50, 11.20)),
    "wing_rs": Point("红南侧翼", (9.50, 4.80)),
    "mid_n": Point("中路北", (14.00, 11.50)),
    "mid_s": Point("中路南", (13.50, 4.32)),
    "rune": Point("大符协同", (13.00, 9.80)),
    "wing_bs": Point("蓝南侧翼", (16.40, 5.20)),
    "out_b": Point("蓝前哨", (19.54, 9.46), Area("outpost", 1)),
    "ridge": Point("蓝高地外沿", (22.50, 5.70)),
    "guard_b": Point("蓝基地前沿", (23.10, 8.00), Area("base", 1)),
}
SPAWN = (5.2, 7.3)


@dataclass(frozen=True)
class Cue:
    at: int
    name: str
    text: str
    values: tuple[tuple[str, float], ...]
    radar: tuple[float, float] | None = None


CUES = (
    Cue(0, "开局站位", "先接己方前哨，与队友展开分工。", (("out_r", 11), ("wing_rn", 7), ("guard", 5))),
    Cue(37_000, "中场展开", "己方北侧已有队友，中路南侧还有空位。", (("mid_s", 12), ("mid_n", 9), ("wing_rs", 7))),
    Cue(76_000, "前压机会", "前方协同窗口打开，比较蓝前哨和两个侧翼。", (("out_b", 14), ("wing_bs", 11), ("ridge", 9), ("guard_b", 16))),
    Cue(104_000, "前方态势更新", "新鲜雷达提示蓝前哨出现对手，目标改为南翼。", (("out_b", 14), ("wing_bs", 11), ("ridge", 9), ("guard_b", 16)), POINTS["out_b"].xy),
    Cue(132_000, "己方基地告警", "公开告警提高守家优先级，从前沿回防。", (("guard", 25), ("out_r", 14), ("wing_rn", 9))),
    Cue(178_000, "告警解除", "守家压力解除，重新选中区协同位置。", (("rune", 13), ("mid_n", 10), ("out_r", 7))),
    Cue(232_000, "二次前压", "协同窗口切回蓝侧，选择高地外沿。", (("ridge", 15), ("wing_bs", 10), ("out_b", 9), ("guard_b", 16))),
    Cue(254_000, "前沿低血", "确认掉到 110 HP，BT 收回普通候选并锁存回补。", (("ridge", 13), ("wing_bs", 11), ("mid_s", 9))),
    Cue(273_000, "恢复后的协同", "血量与停稳确认达标后，北侧中路成为新候选。", (("mid_n", 13), ("out_r", 8), ("wing_rn", 8))),
    Cue(300_000, "北线重新打开", "尝试新的前沿落点；随后裁判状态断流。", (("out_b", 15), ("rune", 10), ("mid_n", 9))),
    Cue(316_000, "裁判状态恢复", "拿到新鲜状态，按当前停车位置重算路线。", (("wing_rn", 13), ("mid_n", 10), ("out_b", 8))),
    Cue(341_000, "南侧接力", "队友接手北侧，哨兵轮转到中路南侧。", (("mid_s", 13), ("wing_rs", 9), ("rune", 9))),
    Cue(379_000, "末段守点", "接近终局，收缩到己方前哨并保持到结算。", (("out_r", 15), ("guard", 12), ("wing_rn", 9))),
)

# Seven scripted ground roles occupy only an explicitly bound area after arrival.
SUPPORT = (
    (0, "R1", (5.44, 7.75), [(9, "wing_rn"), (84, "rune"), (176, "out_r"), (286, "mid_n")]),
    (0, "R3", (5.33, 6.93), [(14, "wing_rs"), (99, "mid_s"), (222, "wing_bs"), (339, "guard")]),
    (0, "R4", (4.70, 9.22), [(24, "out_r"), (79, "mid_n"), (169, "wing_rn"), (206, "rune"), (352, "wing_rs")]),
    (1, "B1", (22.77, 8.95), [(17, "wing_bs"), (97, "out_b"), (134, "guard"), (166, "mid_s"), (315, "ridge")]),
    (1, "B3", (22.88, 7.45), [(24, "ridge"), (99, "out_b"), (145, "guard_b"), (242, "wing_bs"), (349, "out_b")]),
    (1, "B4", (23.63, 9.30), [(26, "mid_n"), (93, "rune"), (178, "wing_bs"), (312, "mid_s")]),
    (1, "B7", (24.10, 8.73), [(8, "guard_b"), (56, "wing_bs"), (119, "out_b"), (201, "ridge"), (302, "guard_b")]),
)


class Grid:
    """Decision-only disk proxy. Does not override the real planner's footprint or terrain limits."""
    def __init__(self, field, points=None):
        self.field = field
        self.points = POINTS if points is None else points
        self.res = field.resolution_m
        self.origin = np.array(field.origin_xy_m)
        free = field.occupancy_xy == 0
        clearance = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * self.res
        self.free = free & np.isfinite(field.support_z_xy_m) & (clearance >= CLEARANCE_M)
        self.graph = _ordinary_graph(self.free, self.res)

    def index(self, xy):
        ij = tuple(np.floor((np.array(xy)-self.origin)/self.res).astype(int))
        if not all(0 <= a < n for a, n in zip(ij, self.free.shape)) or not self.free[ij]:
            raise ValueError(f"Point outside the demo traversal proxy: {xy}")
        return int(np.ravel_multi_index(ij, self.free.shape))

    def routes(self, xy, targets):
        first = self.index(xy)
        costs, pred = dijkstra(self.graph, directed=False, indices=first, return_predecessors=True)
        out = {}
        for k in targets:
            target = self.points[k].xy
            j = self.index(target)
            if not np.isfinite(costs[j]):
                continue
            chain = [j]
            while j != first:
                j = int(pred[j]); chain.append(j)
            center = self.origin + (np.array(np.unravel_index(chain[::-1], self.free.shape)).T+.5)*self.res
            if len(center)>2:
                delta = np.diff(np.round(center/self.res, 5), axis=0).round(4)
                center = center[np.r_[True, np.any(delta[:-1]!=delta[1:], axis=1), True]]
            path = [xy] if xy == target else [xy, *map(tuple, center), target]
            result = tuple(p for i, p in enumerate(path) if i==0 or dist(p, path[i-1])>1e-8)
            length = sum(dist(a, b) for a, b in zip(result, result[1:]))
            dock = min(length, DOCK_M) if k==OWN_SUPPLY else 0.
            out[k] = OrdinaryRoute(length, (length-dock)/SPEED+dock/DOCK_SPEED, result)
        return out


class Runner:
    def __init__(self, grid, xy):
        self.grid, self.xy, self.site, self.since = grid, xy, None, 0
        self.leg, self.events, self.visits, self.history = None, [], [], [xy]

    def step(self, t):
        if self.leg is None:
            return
        start, goal, route, offsets, end = self.leg
        seconds = (t-start)/1000.
        if t>=end:
            self.site, self.since, self.leg = goal, end, None
            self.xy = self.grid.points[goal].xy
            self.events.append(dict(t=end, kind="arrive", target=goal))
        else:
            dock = min(route.length_m, DOCK_M) if goal==OWN_SUPPLY else 0.
            fast = route.length_m-dock
            travelled = min(fast, seconds*SPEED)+max(0., seconds-fast/SPEED)*DOCK_SPEED
            self.xy = tuple(float(np.interp(travelled, offsets, col)) for col in zip(*route.path_xy_m))

    def change(self, t, key, route=None):
        if self.leg:
            self.events.append(dict(t=t, kind="cancel", target=self.leg[1]))
        if self.site and t>self.since:
            self.visits.append((self.site, self.since, t))
        self.site, self.leg = None, None
        if key!=HOLD:
            self.events.append(dict(t=t, kind="dispatch", target=key, eta=route.eta_s, path=route.path_xy_m))
            if route.eta_s<=1e-9:
                self.site, self.since = key, t
            else:
                cumulative = np.r_[0., np.cumsum([dist(a,b) for a,b in zip(route.path_xy_m, route.path_xy_m[1:])])]
                self.leg = (t, key, route, cumulative, t+ceil(route.eta_s*1000))

    @property
    def target(self):
        return self.leg[1] if self.leg else self.site or HOLD

    def presence(self, team):
        visits = self.visits + ([(self.site,self.since,END)] if self.site and self.since<END else [])
        return [Presence(self.grid.points[k].area, team, start, end) for k,start,end in visits if self.grid.points[k].area]


def movie_replay(grid, *, omit_home_alert=False):
    background = [(team,name,Runner(grid,xy),dict((s*1000,k) for s,k in jobs)) for team,name,xy,jobs in SUPPORT]
    ego = Runner(grid, SPAWN)
    bt = SupplyRecoveryBT(profile="uc", team=0, simulation=True)
    binding = SupplyBinding(grid.field.identity, 0, OWN_SUPPLY, POINTS[OWN_SUPPLY].xy,"engineering_fixture")
    health = HP[0][-1]
    external = [RuneStart(196_000,0,"large"), RuneSuccess(210_000,0,"large",10),
                UCStructureHP(72_000,"outpost",1,870), UCStructureHP(146_000,"outpost",0,840),
                UCStructureHP(231_000,"outpost",1,690), UCStructureHP(348_000,"outpost",0,720)]
    frames, decisions = [], []
    last_condition = None
    cue = CUES[0]
    cue_by_time = {c.at:c for c in CUES if not (omit_home_alert and c.at==132_000)}
    last_fresh = -1
    hp_events = []
    for t in range(0,END+TICK,TICK):
        ego.step(t)
        for team,name,runner,jobs in background:
            runner.step(t)
            if t in jobs:
                key=jobs[t]; runner.change(t,key,grid.routes(runner.xy,[key])[key])
            runner.history.append(runner.xy)
        if t in cue_by_time:
            cue = cue_by_time[t]
        if t==LOW_AT:
            health = 110
            hp_events.append(RobotHP(t,0,7,health))
        station = ego.site==OWN_SUPPLY
        activation = station and t>=ego.since+TICK
        if activation and t>=ego.since+1000 and t%1000==0 and health<HP[0][-1]:
            rate = uc_passive_healing_rate(elapsed_s=t/1000,max_hp=HP[0][-1],own_base_hp_lost=0,
                    eligibility=HealingEligibility(own_supply_active=True,out_of_combat=t-LOW_AT>=6000))
            health = settle_healing(hp=health,max_hp=HP[0][-1],raw_heal_hp=rate.hp_per_s)
            hp_events.append(RobotHP(t,0,7,health))
        delivered = not DOWN_AT<=t<UP_AT
        if delivered:
            last_fresh=t
        fresh = t-last_fresh<=1500
        low = health<=.30*HP[0][-1] or bt.latched and health<.70*HP[0][-1]
        condition = (cue.at,fresh,low,station,activation)
        if t<END and condition!=last_condition:
            if not fresh:
                routes={}
            else:
                routes=grid.routes(ego.xy,POINTS)
            key=SnapshotKey(grid.field.identity,"UC demo (offline)",t//TICK)
            snapshot=InspectionSnapshot(key,t/1000,.5,tuple(PlannedInspection(InspectionTarget(k,v.xy,END/1000),
                    routes.get(k)) for k,v in POINTS.items()))
            samples={k:Sample(v,last_fresh,last_fresh) for k,v in (("phase",4),("own_hp",health),("own_max_hp",HP[0][-1]))} if fresh else {}
            directive=bt.choose(Frame(t,"decision",END-t,samples),snapshot,expected_key=key,supply=binding,
                settled_supply_task=OWN_SUPPLY if station else None,
                supply_confirmed=Sample(True,t,t) if activation and fresh else None,
                open_ordinary=True,distance_to_supply_m=routes[OWN_SUPPLY].length_m if OWN_SUPPLY in routes else None)
            actor=directive.prepared.actor
            previous=ego.target
            scores=[]
            values=dict(cue.values)
            legal=list(actor.legal)
            for i,r in enumerate(actor.routes):
                identity=r.task_id
                # The local abstract fixture preserves base protection unless this
                # run's public feed explicitly permits a front task. It never does.
                if identity=="guard_b":
                    legal[i]=False
                radar_penalty=0. if cue.radar is None else 9.*max(0.,1.-dist(POINTS[identity].xy,cue.radar)/4.)
                scores.append(values.get(identity,1.)-.10*r.eta_s-radar_penalty+.18*(identity==previous))
            view=replace(directive.prepared,actor=replace(actor,legal=tuple(legal)))
            choice=directive.prepared.bt_action if directive.nav_override else rank_shadow(view,lambda _:tuple(scores)+(.0,)).suggested or HOLD
            if choice!=previous and (choice!=HOLD or ego.leg):
                ego.change(t,choice,routes.get(choice))
            label,body=cue.name,cue.text
            if not fresh:
                label,body="裁判字段过期","不再下发新路线；在当前坐标暂停，等待新鲜字段。"
            elif directive.reason=="return_to_supply":
                label,body="低血强制回补","普通候选被 BT 屏蔽；保留补给路线，末段限速进站。"
            elif directive.reason in ("recover_at_supply","await_supply_confirmation"):
                label,body="停稳后回血","演示裁判确认补给激活；达到 70% 才交回普通排序。"
            elif t>LOW_AT and last_condition and last_condition[2] and not low:
                label,body="血量恢复，重新选点","恢复普通候选，从补给点重新比较全图路线。"
            options=[dict(key=r.task_id,eta=r.eta_s,score=scores[i],path=routes[r.task_id].path_xy_m)
                     for i,r in enumerate(actor.routes) if legal[i]]
            options.sort(key=lambda r:(r["key"]!=choice,-r["score"]))
            decisions.append(dict(t=t,old=previous,choice=choice,label=label,body=body,options=options,
                 reason=directive.reason,reachable=len(routes),origin=ego.xy,radar=cue.radar,health=health))
        last_condition=condition
        frames.append(dict(t=t,xy=ego.xy,leg=ego.leg is not None,site=ego.site,target=ego.target,
                           health=health,public_hp=health if fresh else None,age=t-last_fresh,
                           decision=len(decisions)-1,ts=ego.events[-1]["t"] if ego.events else 0))
    windows=[*ego.presence(0),*(p for team,_,r,_ in background for p in r.presence(team))]
    states=settle_round("uc",HP,(*external,*hp_events,*interaction_events("uc",windows)),sample_period_ms=TICK)
    if len(states)!=len(frames) or any(s.at_ms!=f["t"] or s.robot_hp[0][-1]!=f["health"] for s,f in zip(states,frames)):
        raise ValueError("Referee ledger and motion playback disagree")
    for frame, state in zip(frames,states,strict=True):
        frame.update(control=state.control_milli,base=state.uc.base_hp,outpost=state.uc.outpost_hp,
                     runes=[r[-1].status for r in state.uc.runes],owners=[p.owner for p in state.uc.outpost_positions+state.uc.base_positions])
    return dict(frames=frames,decisions=decisions,events=ego.events,outcome=asdict(states[-1].outcome),
                actors=[dict(team=team,name=name,xy=r.history[1:]) for team,name,r,_ in background],
                referee_events=[dict(type=type(e).__name__,**asdict(e)) for e in sorted((*external,*hp_events),key=lambda e:e.at_ms)])
