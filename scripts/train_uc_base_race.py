"""Compare offline UC route value in paired attack–defense scenarios."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from math import ceil, dist
from pathlib import Path

import numpy as np
import torch

from rl_bt.cad_home_spawn import HOME
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_planner_bridge import InspectionSnapshot, InspectionTarget, PlannedInspection, SnapshotKey
from rl_bt.match_decision_replay import HOLD, prepare_decision
from rl_bt.match_settlement import AttackDamage, RobotHP, UCFinalTeamHP, UCPosition, UCStructureHP, settle_round
from rl_bt.match_timeline import Frame, Sample
from rl_bt.uc_advantage_episode import HP
from rl_bt.uc_advantage_tasks import PUSH, BaseStatus, choose
from scripts.replay_inspection_planner_bridge import ROOT, load_bundle
from scripts.run_cad_web import BUNDLES
from scripts.train_uc_advantage_episode import distance_to_polygon
from scripts.train_uc_switch_value import SEEDS, fit
from scripts.uc_full_round_demo import Grid, Point


AT, END, STEP = 374_000, 420_000, 1000
HORIZON=(END-AT)//STEP
ACTIONS=(HOLD,"direct","flank","home_guard")
TARGETS=((23.10,8.),(23.15,10.15),(6.30,6.))
STARTS=((22.86,9.06),(22.4,9.35),(22.70,9.65),(21.9,9.70),(18.7,11.),(23.0,7.5),
        (19.55,11.1),(21.2,10.3),(20.5,10.8),(23.1,9.4),(21.8,10.3),(22.5,10.5))
FOLDS={"train":(0,1,2,3,4,5),"validation":(6,7),"test":(8,9),"shift":(10,11)}
SEED=920_377


@dataclass(frozen=True, slots=True)
class World:
    context: int
    side: int
    own_robot: int
    own_base: int
    enemy_base: int
    allies_lead: int
    enemy_lead: int
    shield: int
    own_protected: bool
    home_contact_start: int
    home_contact_end: int
    home_damage: int
    lanes: tuple[tuple[int,...],tuple[int,...]]
    report_lane: tuple[int | None,int | None]
    report_home_damage: int | None
    report_age_ms: int
    clear: tuple[bool,bool,bool]
    attack_rate: int


def dense(path):
    return np.concatenate([np.linspace(a,b,max(2,ceil(dist(a,b)/.02)+1)) for a,b in zip(path,path[1:])])


def compile_bank(field):
    poly,span,_=HOME["uc"]
    homes=(np.array(poly),np.array(span)-poly)
    archived={}
    grids=[]
    for side in (0,1):
        def mirror(p): return tuple(np.asarray(span)-p) if side else p
        points={name:Point(name,mirror(xy)) for name,xy in zip(ACTIONS[1:],TARGETS,strict=True)}
        grids.append((Grid(field,points),points))
    for i,start in enumerate(STARTS):
        for side,(grid,points) in enumerate(grids):
            xy=tuple(np.asarray(span)-start) if side else start
            key=SnapshotKey(field.identity,f"base-race:{i}:{side}",0)
            front=tuple(InspectionTarget(k,points[k].xy,END/1000) for k in ACTIONS[1:3])
            planned,_=field.snapshot(key,start_xy_m=xy,targets=front,generated_at_s=0.,valid_for_s=.5,compare_managed=False)
            proof={}
            proposals=[]
            for p in planned.proposals:
                if p.ordinary is None:
                    raise ValueError(f"No CAD ordinary route: {i}/{side}/{p.target.task_id}")
                xy_path=dense(p.ordinary.path_xy_m)
                margin=min(float(distance_to_polygon(xy_path,h).min()) for h in homes)
                if margin<np.linalg.norm(field.box_lwh_m[:2])/2+field.resolution_m:
                    raise ValueError(f"Base footprint exclusion missing at {i}/{side}/{p.target.task_id}: {margin}")
                route=replace(p.ordinary,eta_s=p.ordinary.length_m/1.35+.75)
                proposals.append(replace(p,ordinary=route))
                proof[p.target.task_id]=dict(source="cad_ordinary_planner",path=route.path_xy_m,length_m=route.length_m,
                                             eta_s=route.eta_s,home_polygon_margin_m=margin)
            guard=grid.routes(xy,("home_guard",)).get("home_guard")
            if guard is None:
                raise ValueError("No decision-grid guard route")
            xy_grid=np.floor((dense(guard.path_xy_m)-grid.origin)/grid.res).astype(int)
            if not grid.free[tuple(xy_grid.T)].all():
                raise ValueError("Guard route leaves free cells in decision grid")
            guard=replace(guard,eta_s=guard.eta_s+1.)
            proposals.append(PlannedInspection(InspectionTarget("home_guard",points["home_guard"].xy,END/1000),guard))
            proof["home_guard"]=dict(source="cad_decision_grid_only",path=guard.path_xy_m,length_m=guard.length_m,eta_s=guard.eta_s)
            archived[i,side]=(replace(planned, proposals=tuple(proposals)),proof)
    return archived


def draw(rng, layout, side, shifted=False):
    n=HORIZON
    lane0=tuple(map(int,rng.choice((0,1,2,3),size=2,p=(.30,.29,.25,.16))))
    lanes=[]
    for level in lane0:
        lead=int(rng.integers(4,16)) if shifted else int(rng.integers(7,22))
        later=int(rng.integers(0,4))
        lanes.append(tuple(max(0,min(3,(level if t<lead else later)+(int(rng.random()<.14)))) for t in range(n)))
    age=int(rng.choice((0,500,1000,2000),p=(.32,.30,.28,.10)))
    # Sample a range of opening states; draw the future independently of how
    # well each branch later does, and never give future closure to the actor.
    close=int(rng.choice((0,6,9,13,19,27,38,46),p=(.10,.09,.12,.12,.13,.18,.14,.12)))
    if shifted and close>0:
        close=max(2,close-int(rng.integers(1,5)))
    friendly_closed=bool(rng.random()<.22)
    early=int(rng.choice((-3,-1,0,2,5,9,50),p=(.16,.15,.17,.16,.14,.10,.12)))
    away_damage=int(rng.choice((32,49,70,95,115,150)))+(14 if shifted else 0)
    away_end=early+int(rng.integers(17,42))
    notice=away_damage+int(rng.choice((-18,0,0,16))) if early<=0 and not friendly_closed and rng.random()<.9 else None
    observed_lane=tuple(None if rng.random()<(.23 if shifted else .09)
                        else max(0,min(3,x+int(rng.choice((-1,0,0,0,1))))) for x in lane0)
    return World(layout,side,int(rng.choice((110,220,300,410),p=(.06,.20,.30,.44))),
                 int(rng.choice((240,360,570,790,1100,1600,2400,5000))),
                 int(rng.choice((95,150,245,340,480,660,910,1350,2350))),
                 int(rng.integers(0,65)),int(rng.integers(0,65)),close,friendly_closed,
                 early,away_end,away_damage,tuple(lanes),observed_lane,notice,age,
                 tuple(map(bool,rng.random(3)>(.09 if shifted else .05))),int(rng.choice((35,45,55,65))))


def opening(snapshot, world, *, include_guard):
    phase=dict(phase=4,own_hp=world.own_robot,own_max_hp=410,ally_base_hp=world.own_base,
               other_base_hp=world.enemy_base,ally_control=world.allies_lead,other_control=world.enemy_lead,
               own_defense_pct=25,own_vulnerability_pct=0)
    fields={k:Sample(v,AT,AT) for k,v in phase.items()}
    # Status is a separate normalized packet; stale is unknown to learners.
    base_age=world.report_age_ms
    if base_age<=1500:
        fields["enemy_base_status"]=Sample(int(BaseStatus.ARMOR_OPEN if world.shield else BaseStatus.PROTECTED),AT-base_age,AT)
    legal=[True]
    for i, prop in enumerate(snapshot.proposals):
        name=PUSH if i<2 else "home_guard"
        current=replace(snapshot,proposals=(replace(prop,target=replace(prop.target,task_id=name)),),generated_at_s=AT/1000)
        data=fields | {f"{name}_clear":Sample(world.clear[i],AT,AT)}
        frame=Frame(AT,"decision",END-AT,data)
        prepared=prepare_decision("uc",frame,current,expected_key=current.key)
        allowed=(choose(prepared,frame,ttl_ms=1500).push_reason is None if i<2
                 else include_guard and world.clear[i] and prepared.actor.legal[0])
        legal.append(bool(allowed))
    lane=world.report_lane if base_age<=1500 else (None,None)
    notice=world.report_home_damage if base_age<=1500 else None
    eta=tuple(p.ordinary.eta_s for p in snapshot.proposals)
    # Only public readings, known bits, and actual candidate route features.
    actor_eta=eta if include_guard else (*eta[:2],0.)
    x=(world.own_robot/410,world.own_base/10_000,world.enemy_base/10_000,world.allies_lead/65,world.enemy_lead/65,
       world.attack_rate/65,*[(v or 0)/3 for v in lane],*[float(v is not None) for v in lane],
       (notice or 0)/180,float(notice is not None),min(base_age,2000)/2000,*[e/25 for e in actor_eta],*map(float,legal[1:]))
    return tuple(legal),x,(eta,lane,notice)


def prior_events(w):
    """Two earlier scoring intervals, plus state at the common decision clock."""
    us=w.side; other=1-us
    result=[]
    for team,length,start in ((us,w.allies_lead,100_000),(other,w.enemy_lead,220_000)):
        if length:
            victim=1-team
            result.extend((UCPosition(start,"outpost",victim,team,False),
                           UCPosition(start+length*1000,"outpost",victim,victim,True)))
    if w.shield:
        result.append(UCPosition(AT,"outpost",other,us,False))
        if w.shield<HORIZON:
            result.append(UCPosition(AT+w.shield*1000,"outpost",other,other,True))
    if not w.own_protected:
        result.append(UCPosition(AT,"outpost",us,other,False))
    return result


def branch(w, action, arrival):
    """Single task with common future pressure and independent referee settlement."""
    us,other=w.side,1-w.side
    base=[0,0]; base[us]=w.own_base; base[other]=w.enemy_base
    events=[*prior_events(w),RobotHP(AT,us,7,w.own_robot),*(UCStructureHP(AT,"base",i,v) for i,v in enumerate(base))]
    hp=w.own_robot
    exposure=0; done_at=END
    for t in range(HORIZON):
        now=AT+(t+1)*STEP
        # Motion does not grant any site effect; actual game adjudication is
        # synthetic, and only the frozen route ETA advances this fixture.
        front=action in (1,2) and arrival<=t and t<w.shield and hp>123
        guard=action==3 and arrival<=t and hp>123
        if front:
            pressure=w.lanes[action-1][t]
            amount=(3,8,14,21)[pressure]
            hp=max(0,hp-amount)
            exposure+=amount
            events.append(RobotHP(now,us,7,hp,hp==0))
        loss_enemy = min(base[other], int(w.attack_rate*(1.,.76,.40,.10)[pressure])) if front and hp>123 else 0
        loss_own = 0
        if not w.own_protected and w.home_contact_start<=t<w.home_contact_end:
            loss_own=min(base[us],int(w.home_damage*(.12 if guard else 1.)))
        for owner,loss in ((us,loss_own),(other,loss_enemy)):
            if loss:
                base[owner]-=loss
                events.extend((UCStructureHP(now,"base",owner,base[owner]),AttackDamage(now,1-owner,loss)))
        if 0 in base:
            done_at=now
            break
    totals=[sum(HP[0]),sum(HP[1])]; totals[us]+=hp-410
    events.append(UCFinalTeamHP(END,*totals))
    terminal,=settle_round("uc",HP,events,snapshot_times_ms=())
    if terminal.at_ms!=done_at or terminal.uc.base_hp!=tuple(base):
        raise ValueError("Branch clock or base HP differs from official ledger")
    win=1 if terminal.outcome.winner==us else -1 if terminal.outcome.winner==other else 0
    finish=win==1 and base[other]==0
    early=max(0,(END-done_at)/(END-AT)) if finish else 0.
    hp_edge=(base[us]-base[other])/10_000
    value=win+.12*finish+.08*early+.025*hp_edge
    return dict(win=win,finish=finish,at_ms=done_at,own_base=base[us],enemy_base=base[other],own_hp=hp,
                reason=terminal.outcome.reason,exposure=exposure,utility=value)


def rule(w, legal, public, *, check_guard_eta=True):
    eta,lanes,notice=public
    finishes=[(eta[k-1]+w.enemy_base/max(1,w.attack_rate*(1.,.76,.40,.10)[lanes[k-1] if lanes[k-1] is not None else 1]),k)
              for k in (1,2) if legal[k]]
    best=min(finishes,default=(float("inf"),0))
    if legal[3] and notice:
        remaining=w.own_base/notice
        if (not check_guard_eta or ceil(eta[2])<remaining) and remaining<min(HORIZON,best[0]+3.):
            return 3
    return best[1]


def pair(snapshot,w,include_guard):
    legal,x,public=opening(snapshot,w,include_guard=include_guard)
    eta,*_=public
    counterfactual=[branch(w,a,ceil(eta[a-1]) if a else 0) if ok else None for a,ok in enumerate(legal)]
    chosen=rule(w,legal,public)
    earlier_rule=rule(w,legal,public,check_guard_eta=False)
    fastest=min((k for k in (1,2) if legal[k]),key=lambda k:eta[k-1],default=3 if legal[3] else 0)
    return dict(x=x,legal=legal,bt=chosen,prior_bt=earlier_rule,fastest=fastest,branches=counterfactual,layout=w.context,side=w.side)


def fit_scores(rows,out):
    x=np.asarray([r["x"] for r in rows],np.float32)
    legal=np.asarray([r["legal"] for r in rows])
    fold=np.asarray([r["fold"] for r in rows])
    score=np.zeros(legal.shape,dtype=float); checkpoints={}
    for j,name in enumerate(ACTIONS[1:],1):
        train=(fold=="train")&legal[:,j]
        validation=(fold=="validation")&legal[:,j]
        if not legal[:,j].any():
            continue
        if min(train.sum(),validation.sum())<20:
            raise ValueError(f"Insufficient admission coverage for {name}")
        y=np.asarray([r["branches"][j]["utility"]-r["branches"][0]["utility"] if legal[i,j] else 0.
                      for i,r in enumerate(rows)])
        predictions=[]
        for seed in SEEDS:
            p,(mse,step,weights)=fit(x,y,train,validation,seed)
            path=out/f"{name}_{seed}.pt"
            torch.save(weights,path)
            predictions.append(p)
            checkpoints[path.name]=dict(sha256=sha256(path),validation_mse=mse,epoch=step)
        score[:,j]=np.mean(predictions,0)
    score[~legal]=-np.inf
    return score,checkpoints


def metrics(rows, picks):
    chosen=[r["branches"][int(j)] for r,j in zip(rows,picks,strict=True)]
    win=[a for a in chosen if a["win"]==1]
    finishes=[a for a in win if a["finish"]]
    baseline=[r["branches"][r["bt"]] for r in rows]
    shared_finish_delta=[(b["at_ms"]-a["at_ms"])/1000 for a,b in zip(chosen,baseline,strict=True)
                         if a["finish"] and b["finish"]]
    return dict(wins=len(win),wins_gained=sum(a["win"]==1 and b["win"]!=1 for a,b in zip(chosen,baseline,strict=True)),
                wins_lost=sum(a["win"]!=1 and b["win"]==1 for a,b in zip(chosen,baseline,strict=True)),
                base_finishes=len(finishes),own_base_destroyed=sum(a["own_base"]==0 for a in chosen),
                mean_winning_s=float(np.mean([a["at_ms"] for a in win])/1000) if win else None,
                mean_base_finish_s=float(np.mean([a["at_ms"] for a in finishes])/1000) if finishes else None,
                shared_base_finish_rounds=len(shared_finish_delta),
                shared_finish_mean_saved_s=float(np.mean(shared_finish_delta)) if shared_finish_delta else None,
                utility=float(np.mean([a["utility"] for a in chosen])),choices=np.bincount(picks,minlength=len(ACTIONS)).tolist())


def evaluate(rows,score):
    base=np.asarray([r["bt"] for r in rows]); peer=np.argmax(score,axis=1)
    delta=score[np.arange(len(rows)),peer]-score[np.arange(len(rows)),base]
    masks={k:np.asarray([r["fold"]==k for r in rows]) for k in FOLDS}
    def subset(mask): return [r for r,m in zip(rows,mask,strict=True) if m]
    val=masks["validation"]; vrows=subset(val)
    bt=metrics(vrows,base[val])
    cuts=(0.,.01,.03,.05,.08,.12,.2,.35,.6,float("inf"))
    def chosen(c): return np.where(delta>c,peer,base)
    stats=[(c,metrics(vrows,chosen(c)[val])) for c in cuts]
    # Do not buy an apparent increase in reward with fewer wins or more
    # losses of our base. Tune only on worlds with disjoint origin pairs.
    cut=max(stats,key=lambda d:(d[1]["wins"]>=bt["wins"] and d[1]["own_base_destroyed"]<=bt["own_base_destroyed"],
            d[1]["wins"],-d[1]["own_base_destroyed"],d[1]["base_finishes"],d[1]["utility"],d[0]))[0]
    table={}
    for fold,mask in masks.items():
        sample=subset(mask)
        learned=chosen(cut)[mask]
        paired=np.asarray([(r["branches"][int(a)]["win"]==1)-(r["branches"][int(b)]["win"]==1)
                           for r,a,b in zip(sample,learned,base[mask],strict=True)])
        rng=np.random.default_rng(SEED+29)
        # Each layout is a fixed held-out stratum. Resample independent
        # rounds inside each layout; no claim about unsampled maps/origins.
        groups=np.asarray([r["layout"] for r in sample])
        avg=np.zeros(2000)
        for g in np.unique(groups):
            runs=paired[groups==g]
            avg+=runs[rng.integers(len(runs),size=(len(avg),len(runs)))].sum(1)/len(sample)
        oracle=[max((a for a,v in enumerate(r["branches"]) if v is not None),key=lambda a:r["branches"][a]["utility"]) for r in sample]
        table[fold]=dict(rounds=len(sample),bt=metrics(sample,base[mask]),fastest=metrics(sample,[r["fastest"] for r in sample]),
                         prior_bt=metrics(sample,[r["prior_bt"] for r in sample]),learned=metrics(sample,learned),
                         unfiltered=metrics(sample,peer[mask]),oracle=metrics(sample,oracle),win_rate_delta_ci95=np.quantile(avg,(.025,.975)).tolist(),
                         multiple_routes=sum(sum(r["legal"][1:])>=2 for r in sample))
    return dict(cutoff=None if not np.isfinite(cut) else cut,results=table),chosen(cut)


def run(field,out,n,seed=SEED):
    torch.set_num_threads(1)
    bank=compile_bank(field)
    worlds=[]
    for fi,(fold,layouts) in enumerate(FOLDS.items()):
        for layout in layouts:
            for j in range(n):
                rng=np.random.default_rng(np.random.SeedSequence((seed,fi,layout,j)))
                w=draw(rng,layout,j%2,shifted=fold=="shift")
                worlds.append((fold,layout,j,w))
    results={}
    for mode in ("ordinary_front_only","with_grid_guard"):
        dst=out/mode; dst.mkdir()
        rows=[]
        for fold,i,j,w in worlds:
            rows.append(dict(pair(bank[i,w.side][0],w,include_guard=mode=="with_grid_guard"),fold=fold,id=[i,j]))
        print(f"{mode}: {len(rows)} paired worlds",flush=True)
        score,weights=fit_scores(rows,dst)
        report,picks=evaluate(rows,score)
        save(dst/"predictions.json",[dict(r,learned=int(p)) for r,p in zip(rows,picks,strict=True)])
        results[mode]=dict(report,weights=weights)
    return dict(schema="uc_base_race_v2",seed=seed,simulation_only=True,folds=FOLDS,actions=ACTIONS,
                route_evidence={f"{i}/{side}":proof for (i,side),(_,proof) in bank.items()},results=results)


def save(path,result):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        stream.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,default=BUNDLES["uc"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--per-origin",type=int,default=220)
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    if a.per_origin<20:
        p.error("Need at least 20 paired rounds per origin")
    field,source=load_bundle(a.bundle.resolve(),"uc")
    a.out.mkdir(parents=True,exist_ok=False)
    result=run(field,a.out,a.per_origin,a.seed)
    if any(sha256(ROOT/r["path"])!=r["sha256"] for r in source.values()):
        raise ValueError("Frozen map changed during evaluation")
    save(a.out/"summary.json",dict(result,map=asdict(field.identity),source=source))


if __name__=="__main__":
    main()
