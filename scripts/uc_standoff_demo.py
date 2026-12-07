"""Decision-only UC game proxy: distinct structures, positions and public cues."""

from dataclasses import asdict, replace
from math import dist

import numpy as np

from rl_bt.healing import HealingEligibility, settle_healing, uc_passive_healing_rate
from rl_bt.inspection_planner_bridge import InspectionSnapshot, InspectionTarget, PlannedInspection, SnapshotKey
from rl_bt.match_area_replay import Area, interaction_events
from rl_bt.match_decision_replay import ASSIST_LARGE_RUNE, HOLD, RuneAssistRequest
from rl_bt.match_settlement import AttackDamage, RobotHP, RuneStart, RuneSuccess, UCStructureHP, settle_round
from rl_bt.match_timeline import Frame, Sample
from rl_bt.supply_recovery import OWN_SUPPLY, SupplyBinding, SupplyRecoveryBT
from scripts.uc_full_round_demo import END, HP, SPAWN, TICK, Grid, Point, Runner


# Fig. 4-5: 17.024 m from left, 3.600 m from upper playfield edge.
# The 15 m playfield is centred within the local 16.003 m CAD bounds.
STRUCTURES = {"red_outpost": (10.976, 4.102), "blue_outpost": (17.024, 11.901),
              "red_base": (2.411, 8.002), "blue_base": (25.589, 8.002)}
POINTS = {
    OWN_SUPPLY: Point("红补给", (3.82, 8.86)),
    "guard": Point("红基地外侧", (5.70, 8.50)),
    "base_b": Point("蓝基地外侧", (22.30, 7.50)),
    "out_r": Point("红前哨外侧", (8.45, 4.90)),
    "front_n": Point("蓝哨北侧低地", (19.55, 12.52)),
    "front_e": Point("蓝哨东侧低地", (20.30, 11.95)),
    "front_s": Point("蓝哨南侧低地", (19.55, 11.10)),
    "wing_rn": Point("红北掩体", (9.50, 11.20)),
    "wing_rs": Point("红南掩体", (9.50, 4.80)),
    "mid_n": Point("中路北", (14.00, 11.50)),
    "mid_s": Point("中路南", (13.50, 4.32)),
    "wing_bs": Point("蓝南掩体", (16.40, 5.20)),
    "ridge": Point("蓝高地外沿", (22.50, 5.70)),
    "access_r": Point("红侧上台通道", (11.90, 2.78)),
    "access_b": Point("蓝侧上台通道", (16.10, 13.23)),
    "high_r": Point("红方台面增益代理", (12.10, 4.80), Area("outpost", 0)),
    "high_b": Point("蓝方台面增益代理", (15.90, 11.20), Area("outpost", 1)),
    "ore_r": Point("红侧装配台", (13.20, 8.85)),
    "ore_b": Point("蓝侧装配台", (14.80, 7.15)),
    "rune": Point("大符协同", (13.00, 9.80)),
    ASSIST_LARGE_RUNE: Point("大符队友支援", (12.50, 9.85)),
}
PLATFORM = {"access_r", "access_b", "high_r", "high_b", "ore_r", "ore_b"}
FRONT = ("front_n", "front_e", "front_s")
STYLES = ("front", "hold", "rotate")
QUIET_MS = 4000
SWITCH_MS = 3500
MAX_HP = HP[0][-1]
DOWN, RECONNECT = 304_000, 316_000


def sight(grid, a, b):
    """Synthetic visibility over a flat blocker mask, independent of navigation clearance."""
    delta = np.subtract(b,a)
    samples = np.add(a,np.linspace(0.,1.,max(3,int(np.linalg.norm(delta)/.12)))[1:-1,None]*delta)
    ix,iy = np.floor((samples-grid.origin)/grid.res).astype(int).T
    return bool(np.all(grid.field.occupancy_xy[ix,iy]==0))


def structure_visible(grid, point, structure):
    """Coarse map proxy: ignore the structure's own footprint near the endpoint."""
    distance=dist(point,structure)
    if not 2.1<=distance<=4.0:
        return False
    stop=tuple(b+(a-b)*.62/distance for a,b in zip(point,structure))
    return sight(grid,point,stop)


def pick_team_tasks(team, role, style, rng):
    own = "r" if team==0 else "b"
    flank = "wing_rs" if team==0 else "wing_bs"
    home = "guard" if team==0 else "base_b"
    far = "base_b" if team==0 else "guard"
    if role=="heavy":
        opening = [(5,"access_"+own),(27,"ore_"+own)]
        pts=("ore_"+own, "high_"+own, home) if style!="front" else ("high_"+own,"mid_n",far)
    elif role=="step":
        opening=[(7,"access_"+own),(31,"high_"+own)]
        pts=("high_"+own,"rune",flank) if style!="hold" else ("high_"+own,home,"mid_s")
    else:
        opening=[(int(rng.integers(8,15)),flank)]
        pts=(flank,"mid_n",far) if style=="front" else (flank,home,"mid_s")
    return {int(t)*1000:k for t,k in (*opening, *((t,str(rng.choice(pts))) for t in range(65,END//1000,46)))}


def replay(field, seed, *, omit_home_alert=False, rune_help=()):
    rng = np.random.default_rng(seed)
    receipts_rng=np.random.default_rng(np.random.SeedSequence([seed,385]))
    damage_low=receipts_rng.integers(6,15,size=END//1000)
    damage_high=receipts_rng.integers(12,23,size=END//1000)
    structure_damage=receipts_rng.integers(115,176,size=END//1000)
    grid = Grid(field, POINTS)
    start = ((5.44,7.75),(5.33,6.93),(4.70,9.22),(22.77,8.95),(22.88,7.45),(23.63,9.30),(24.10,8.73))
    actors = []
    for idx, (name, role) in enumerate(zip(("R1","R3","R4","B1","B3","B4","B7"),
                                          ("heavy","step","line","heavy","step","line","line"),strict=True)):
        team = int(idx>=3)
        style = str(rng.choice(STYLES))
        actors.append((team,name,role,style,Runner(grid,start[idx]),pick_team_tasks(team,role,style,rng)))
    ego = Runner(grid, SPAWN)
    bt = SupplyRecoveryBT(profile="uc", team=0, simulation=True)
    binding = SupplyBinding(grid.field.identity,0,OWN_SUPPLY,POINTS[OWN_SUPPLY].xy,"engineering_fixture")
    events = [RuneStart(196_000,0,"large"),RuneSuccess(210_000,0,"large",10)]
    frames, decisions = [], []
    hp, outpost_hp = MAX_HP, 1000
    last_hit, last_public, spin = -100_000, 0, False
    public_hp, public_outpost_hp = MAX_HP, outpost_hp
    last_switch = -SWITCH_MS
    slot_routes={}
    valid_front = tuple(k for k in FRONT if structure_visible(grid,POINTS[k].xy,STRUCTURES["blue_outpost"]))
    if len(valid_front)<2:
        raise ValueError("Expected at least two visible outpost stand-off positions")
    lock_until, lock_id = -1, None
    alert_until, destroyed_at, last_choice_t = -1, None, -4000
    lock_began = []
    decision_key = None
    status_note = "开局前压"
    active_help = None
    if any(not isinstance(r,RuneAssistRequest) for r in rune_help):
        raise ValueError("Expected teammate task receipts")
    receipts = sorted(rune_help,key=lambda r:r.received_ms)
    for t in range(0,END+TICK,TICK):
        ego.step(t)
        for team,name,role,style,r,jobs in actors:
            r.step(t)
            if t in jobs:
                k=jobs[t]
                if r.target!=k:
                    r.change(t,k,grid.routes(r.xy,[k])[k])
            r.history.append(r.xy)
        # Simulated spotting and damage. Neither full-map positions nor the lock
        # timer are exposed as inputs to a deployed policy.
        enemies=[(dist(ego.xy,r.xy),name,r.xy) for team,name,_,_,r,_ in actors if team==1]
        seen=sorted(v for v in enemies if v[0]<=4.2 and sight(grid,ego.xy,v[2]))
        # A referee-side damage proxy persists briefly after simulated contact;
        # distance eligibility still applies and an occluded target isn't public.
        if seen:
            if t>=lock_until:
                lock_began.append(t)
            lock_id=seen[0][1]
            lock_until=t+2000
        in_contact=next((d for d,name,xy in enemies if name==lock_id and d<=4.8),None)
        previous_hp=hp
        hit=False
        if t<END and t%1000==0 and t<lock_until and in_contact is not None and hp>0 and ego.site!=OWN_SUPPLY:
            damage=int((damage_low if spin else damage_high)[t//1000])
            hp=max(0,hp-damage)
            last_hit=t
            hit=True
        arrived=ego.site==OWN_SUPPLY
        confirmed=arrived and t>=ego.since+TICK
        if t<END and confirmed and 0<hp<MAX_HP and t%1000==0 and t>=ego.since+1000:
            rate=uc_passive_healing_rate(elapsed_s=t/1000,max_hp=MAX_HP,own_base_hp_lost=0,
                eligibility=HealingEligibility(own_supply_active=True,out_of_combat=t-last_hit>=6000))
            hp=settle_healing(hp=hp,max_hp=MAX_HP,raw_heal_hp=rate.hp_per_s)
        if hp!=previous_hp:
            events.append(RobotHP(t,0,7,hp,died=hp==0))
            if hit:
                events.append(AttackDamage(t,1,previous_hp-hp))
        # One abstract pressure transaction, no aiming or fire/control outputs.
        if t<END and t%1000==0 and ego.site in valid_front and outpost_hp and not seen:
            previous_outpost=outpost_hp
            outpost_hp=max(0,outpost_hp-int(structure_damage[t//1000]))
            events.append(UCStructureHP(t,"outpost",1,outpost_hp))
            events.append(AttackDamage(t,0,previous_outpost-outpost_hp))
            if not outpost_hp:
                destroyed_at=t
        if not DOWN<=t<RECONNECT:
            last_public=t
            public_hp, public_outpost_hp = hp,outpost_hp
        fresh=t-last_public<=1500
        if fresh and not omit_home_alert and any(team==1 and r.target=="guard" and dist(r.xy,POINTS["guard"].xy)<4.1
                for team,name,role,style,r,jobs in actors) and t>=95_000:
            alert_until=t+4500
        # Same red/blue state and motion can receive or miss this synthetic
        # base alert; lane attacker schedule does not depend on the alert arm.
        alarm=t<alert_until
        if hp==0:
            spin=False
        elif last_public==t and hit:
            spin=True
        elif spin and fresh and not seen and t-last_hit>=QUIET_MS:
            spin=False
        low = public_hp/MAX_HP<=.30 or (bt.latched and public_hp/MAX_HP<.70)
        agenda="open" if t<100_000 and public_outpost_hp else "front" if t<278_000 else "late" if t>=350_000 else "reset"
        if not public_outpost_hp and destroyed_at is not None and 0<=t-destroyed_at<20_000:
            agenda="outpost_zero"
        threat=bool(seen)
        while receipts and receipts[0].received_ms<=t:
            active_help=receipts.pop(0)
        if active_help is not None and (t-active_help.source_ms>1500 or t>=active_help.need_until_ms):
            active_help=None
        key_sig=(agenda,fresh,alarm,spin,low,arrived,confirmed,threat,active_help)
        if t<END and (key_sig!=decision_key or t-last_choice_t>=4500 and ego.leg is None):
            allowed=tuple(k for k in POINTS if k not in PLATFORM and k!="rune" and (k not in FRONT or k in valid_front))
            if fresh:
                if ego.xy not in slot_routes:
                    slot_routes[ego.xy]=grid.routes(ego.xy,allowed)
                routes=slot_routes[ego.xy]
            else:
                routes={}
            key=SnapshotKey(field.identity,f"uc-standoff-{seed}",t//TICK)
            snapshot=InspectionSnapshot(key,t/1000,.5,tuple(PlannedInspection(InspectionTarget(k,POINTS[k].xy,END/1000),
                        routes.get(k)) for k in allowed))
            fields={k:Sample(v,last_public,last_public) for k,v in (("phase",4),("own_hp",public_hp),("own_max_hp",MAX_HP))} if fresh else {}
            save=bt.choose(Frame(t,"decision",END-t,fields),snapshot,expected_key=key,supply=binding,
                settled_supply_task=OWN_SUPPLY if arrived else None,
                supply_confirmed=Sample(True,t,t) if fresh and confirmed else None,
                open_ordinary=True,distance_to_supply_m=routes[OWN_SUPPLY].length_m if fresh else None,rune_assist=active_help)
            weights={k:1. for k in allowed}
            if agenda=="open":
                weights.update({k:15. for k in FRONT},mid_n=8.,wing_bs=7.)
                label,body="开局前压前哨","从中央高地外侧的多个低地候选里选，停车点与建筑分开。"
            elif agenda=="outpost_zero":
                weights.update(wing_bs=13.,mid_n=12.,out_r=10.)
                label,body="前哨归零 · 重新排序","原前哨任务失效，按当前站位改选侧翼或中路。"
            elif agenda=="front":
                weights.update(ridge=13.,wing_bs=12.,mid_n=9.,out_r=8.)
                label,body="前沿轮转","比较站位、路线长度与已公开的对手压力。"
            elif agenda=="reset":
                weights.update(mid_n=13.,wing_bs=10.,wing_rn=9.)
                label,body="中路重新接力","交会结束后，去中路接队友的下一段任务。"
            else:
                weights.update(out_r=13.,wing_rn=12.,mid_n=10.,guard=9.)
                label,body="末段收缩","保留己方前哨外侧、中路与基地外侧之间的轮转。"
            if active_help is not None:
                weights[ASSIST_LARGE_RUNE]=21.
            if alarm:
                weights.update(guard=32.,out_r=15.)
                label,body="己方基地告警","继续前压的分数不如回防；选择基地外围站位。"
            if spin and threat and not alarm:
                # Prefer a different reachable station when exposure is too close.
                # 'Contest' is a display/category label only; no aim or fire command.
                if public_hp>=.70*MAX_HP:
                    label,body="受击 · 小陀螺 + 保持站位","血量足够时，可保持已有站位，缩短无效换点。"
                else:
                    for k in ("mid_s","wing_rs","wing_rn","wing_bs","mid_n"):
                        weights[k]+=6.
                    label,body="受击 · 小陀螺 + 换位","姿态与移动分开，可保持小陀螺并继续改点。"
            rows=[]
            for i,feature in enumerate(save.prepared.actor.routes):
                k=feature.task_id
                if not save.prepared.actor.legal[i] or k=="base_b" or k in FRONT and not public_outpost_hp:
                    continue
                exposure=sum(max(0.,3.2-dist(POINTS[k].xy,p))*2.0 for _,_,p in seen)
                if spin and seen and not low:
                    # Exclude coincident close-range candidate poses, even if
                    # the stage's nominal utility is high.
                    if any(dist(POINTS[k].xy,p)<1.8 for _,_,p in seen):
                        continue
                score=weights[k]-.14*feature.eta_s-exposure+1.15*(ego.target==k)
                rows.append(dict(key=k,eta=feature.eta_s,score=score,path=routes[k].path_xy_m))
            rows.sort(key=lambda o:(-o["score"],o["key"]))
            choice=save.prepared.bt_action if save.nav_override else rows[0]["key"] if rows else HOLD
            keep=next((r for r in rows if r["key"]==ego.target),None)
            # Urgent supervision always wins; ordinary ranking needs a dwell
            # and score margin to avoid reversals when visibility flickers.
            if not save.nav_override and not alarm and keep and choice!=ego.target and (
                    t-last_switch<SWITCH_MS or rows[0]["score"]-keep["score"]<1.8):
                choice=ego.target
                rows=[keep,*[r for r in rows if r is not keep]]
            if save.reason=="return_to_supply":
                label,body="低血 · 小陀螺可并行回补","普通候选锁定；沿补给路线撤退，末段低速进站。"
            elif save.reason in ("recover_at_supply","await_supply_confirmation"):
                label,body="停靠补给 · 等待回血","裁判恢复后达到 70% 才放开普通候选。"
            elif not fresh:
                label,body="裁判断流 · 暂停","旧状态过期；当前路径取消，等待新鲜观测。"
            elif save.reason=="own_hp_zero":
                label,body="哨兵阵亡","本演示不模拟复活；禁止继续派发哨兵任务。"
            elif t==RECONNECT:
                label,body="裁判恢复 · 重排候选","从当前停车位置重新计算路线。"
            elif key_sig!=decision_key and decision_key and decision_key[4] and not low:
                label,body="回血完成 ·重新出站","恢复普通候选；回补目标退出可选集。"
            elif key_sig!=decision_key and decision_key and decision_key[3] and not spin:
                label,body="解除小陀螺","附近没有可见威胁，且连续数秒未再扣血。"
            elif choice==ASSIST_LARGE_RUNE:
                label,body="大符 · 支援队友","仅去支援站位；机关任务仍由队友负责。"
            if choice!=ego.target and (choice!=HOLD or ego.leg):
                ego.change(t,choice,routes.get(choice))
                last_switch=t
            status_note=label
            decisions.append(dict(t=t,choice=choice,label=label,body=body,options=rows,
                                  radar=seen[0][2] if seen else None,reason=save.reason,alarm=alarm))
            decision_key=key_sig
            last_choice_t=t
        frames.append(dict(t=t,xy=ego.xy,leg=ego.leg is not None,site=ego.site,target=ego.target,
                      health=hp,public_hp=public_hp if fresh else None,decision=len(decisions)-1,
                      spin=spin,hit=hit,visible=len(seen),contact=lock_id if in_contact is not None and t<lock_until else None,
                      outpost_fixture_hp=outpost_hp,label=status_note))
    windows=[*ego.presence(0),*(p for team,_,_,_,r,_ in actors for p in r.presence(team))]
    ledger=settle_round("uc",HP,(*events,*interaction_events("uc",windows)),sample_period_ms=TICK)
    if len(ledger)!=len(frames) or any(v.at_ms!=f["t"] or v.robot_hp[0][-1]!=f["health"] for f,v in zip(frames,ledger,strict=True)):
        raise ValueError("Decision frames disagree with the settlement ledger")
    for f,v in zip(frames,ledger,strict=True):
        f.update(control=v.control_milli,base=v.uc.base_hp,outpost=v.uc.outpost_hp,
                 runes=[x[-1].status for x in v.uc.runes],owners=[p.owner for p in v.uc.outpost_positions+v.uc.base_positions])
    return dict(seed=seed,frames=frames,decisions=decisions,events=ego.events,outcome=asdict(ledger[-1].outcome),
        outpost_destroyed_at=destroyed_at,lock_episodes=len(lock_began),
        actors=[dict(team=team,name=name,role=role,style=style,xy=r.history[1:],events=r.events) for team,name,role,style,r,_ in actors])
