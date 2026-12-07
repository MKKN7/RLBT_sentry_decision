"""Paired BT and learned candidate ranking on the UC late-round fixture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rl_bt.cad_home_spawn import HOME
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_planner_bridge import InspectionTarget, SnapshotKey
from rl_bt.match_state_replay import ROSTERS
from rl_bt.match_switch_value import DURATION, objective
from rl_bt.semantic_nav_observation import inside_polygon
from rl_bt.uc_advantage_episode import ACTIONS, FOLDS, ROLE_STYLES, START_MS, draw_world, opening, rollout
from rl_bt.uc_advantage_tasks import PRESSURE, PUSH, BaseStatus
from scripts.replay_inspection_planner_bridge import ROOT, load_bundle
from scripts.report_inspection_round_batch import write
from scripts.run_cad_web import BUNDLES
from scripts.train_uc_switch_value import SEEDS, fit

SEED = 25295081
FLOOR_ANCHOR = (22.86, 9.06)
EAST_APPROACH = ((22.50, 5.70), (23.10, 8.00))


def distance_to_polygon(points, poly):
    space = np.full(len(points), np.inf)
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        direction = b-a
        along = np.clip((points-a) @ direction / (direction @ direction), 0., 1.)
        space = np.minimum(space, np.linalg.norm(points-(a+along[:, None]*direction), axis=1))
    return np.where(inside_polygon(points, poly), 0., space)


def compile_routes(field):
    # Engineering map registration: compare the module positions in Fig. 4-4
    # with the CAD plan. These are exterior ordinary-floor approaches.
    raw, center_twice, _ = HOME["uc"]
    homes = (np.asarray(raw), np.asarray(center_twice)-raw)
    clearance = np.linalg.norm(field.box_lwh_m[:2])/2 + field.resolution_m
    snapshots, records = {}, {}
    for side in (0, 1):
        points = (FLOOR_ANCHOR, *EAST_APPROACH)
        if side == 1:
            points = tuple(tuple(np.asarray(center_twice)-p) for p in points)
        key = SnapshotKey(field.identity, f"uc:advantage:{side}", 0)
        targets = tuple(InspectionTarget(task, p, DURATION/1000) for task,p in zip((PRESSURE, PUSH),points[1:],strict=True))
        snapshot, _ = field.snapshot(key, start_xy_m=points[0], targets=targets,
                                     generated_at_s=0., valid_for_s=1., compare_managed=False)
        evidence = {}
        for proposal in snapshot.proposals:
            route = proposal.ordinary
            if route is None:
                raise ValueError(f"No ordinary route for {side}/{proposal.target.task_id}")
            xy = np.asarray(route.path_xy_m)
            # Exact path vertices plus interior samples, independent of planner smoothing.
            pieces = [np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(a-b)/.02))+1))
                      for a,b in zip(xy, xy[1:])]
            dense = np.concatenate(pieces) if pieces else xy
            margin = float(min(distance_to_polygon(dense, h).min() for h in homes))
            if margin < clearance:
                raise ValueError(f"CAD route enters the conservative exclusion around a base: {side}/{proposal.target.task_id}")
            evidence[proposal.target.task_id] = dict(goal_xy_m=proposal.target.goal_xy_m, eta_s=route.eta_s,
                                                      nearest_home_polygon_m=margin, path_xy_m=route.path_xy_m)
        snapshots[side] = snapshot
        records[side] = dict(start_xy_m=points[0], tasks=evidence)
    return snapshots, records


def generate(snapshots, n, *, historical_banks=None, legacy_gate=False):
    rows = []
    for f, fold in enumerate(FOLDS):
        for j in range(n):
            rng = np.random.default_rng(np.random.SeedSequence((SEED, f, j)))
            side = j%2
            pool = None
            if historical_banks:
                banks = historical_banks[fold]
                bank_rng = np.random.default_rng(np.random.SeedSequence((SEED, 99, f, j)))
                # Keep half of worlds on fixed low-HP stress bounds; the other
                # half sample an equally weighted development series.
                pool = banks[int(bank_rng.integers(len(banks)))] if j//2%2 else (220,430,680,1000,2300)
            world = draw_world(rng, fold, side, base_hp_pool=pool)
            snapshot = snapshots[side]
            baseline, legal, x = opening(snapshot, world, legacy_gate=legacy_gate)
            outcomes, facts, terminals = [], [], []
            for action, enabled in zip(ACTIONS, legal, strict=True):
                if not enabled:
                    outcomes.append(outcomes[0])
                    facts.append((-1, -1, -1, -1))
                    terminals.append(-1)
                    continue
                result, timeline, terminal = rollout(snapshot, world, action, legacy_gate=legacy_gate, with_terminal=True)
                outcomes.append(result)
                terminals.append(terminal.at_ms)
                if any(s.status != BaseStatus.ARMOR_OPEN and s.base_loss for s in timeline):
                    raise AssertionError("Damage on protected or non-open base")
                facts.append((int(any(s.cancelled for s in timeline)), sum(s.base_loss for s in timeline),
                              timeline[-1].enemy_base_hp, timeline[-1].own_hp))
            for i in range(len(world.styles)):
                if world.styles[i] not in ROLE_STYLES[i]:
                    raise AssertionError("Role selected another role's unsupported pattern")
            rows.append((f, side, x, legal, ACTIONS.index(baseline.action), outcomes, facts, terminals,
                         tuple(ROLE_STYLES[i].index(s) for i,s in enumerate(world.styles)),
                         int(world.armor[0])))
    return {k: np.asarray(v, dtype=np.float32 if k=="x" else None) for k,v in
            zip(("fold","side","x","legal","base","outcome","trace","terminal_ms","style","opening_armor"),zip(*rows,strict=True),strict=True)}


def task_reward(data):
    """Official W/D/L first, then verified base finish, then earlier wins.

    No shaping from control margin or time spent alive. Partial damage is
    bounded and only meaningful for eligible branches in this fixture.
    """
    result = data["outcome"][..., 0]
    trace = data["trace"]
    t = data["terminal_ms"]
    finish = (result == 1) & (trace[..., 2] == 0) & (t >= START_MS) & (t <= DURATION)
    haste = np.clip((DURATION-t)/(DURATION-START_MS), 0., 1.)
    progress = .02*np.clip(trace[..., 1]/10_000, 0., 1.)
    return result + .10*finish + .08*finish*haste + progress*(~finish)


def learn(data, rewards, out):
    legal, fold = data["legal"], data["fold"]
    x = data["x"]
    # Small action-value heads. Both actions use the same settled value
    # difference from HOLD on the same round, and no replay truth in x.
    scores = np.zeros_like(rewards)
    digests = {}
    for a,name in enumerate(ACTIONS[1:],1):
        target = rewards[:,a]-rewards[:,0]
        train, validation = (fold==0)&legal[:,a], (fold==1)&legal[:,a]
        if min(train.sum(), validation.sum()) < 20:
            raise ValueError(f"Insufficient legal examples for {name}")
        predictions = []
        for seed in SEEDS:
            pred,(mse,epoch,weights) = fit(x,target,train,validation,seed)
            file = out/f"{name}_{seed}.pt"
            torch.save(weights,file)
            digests[file.name] = dict(sha256=sha256(file),epoch=epoch,validation_mse=mse,
                                      train_rows=int(train.sum()),validation_rows=int(validation.sum()))
            predictions.append(pred)
        scores[:,a] = np.mean(predictions,axis=0)
    return scores,digests


def choices(data, scores, margin):
    base = data["base"]
    best = np.where(data["legal"], scores, -np.inf).argmax(1)
    idx = np.arange(len(base))
    better = scores[idx,best]-scores[idx,base] > margin
    return np.where(better,best,base)


def summarize(data, rewards, selected, mask):
    idx = np.flatnonzero(mask)
    actions = selected[idx]
    if not data["legal"][idx, actions].all():
        raise AssertionError("Policy bypassed shared admission")
    result = data["outcome"][idx,actions]
    base = data["outcome"][idx,data["base"][idx]]
    records = data["trace"][idx,actions]
    terminals = data["terminal_ms"][idx,actions]
    won = result[:,0]==1
    finished = won & (records[:,2]==0)
    chosen_reward = rewards[idx,actions]
    gain = chosen_reward-rewards[idx,data["base"][idx]]
    # Paired round bootstrap. Fixture seeds are independent within each split.
    rng = np.random.default_rng(SEED+904)
    samples = np.array([rng.choice(gain,len(gain)).mean() for _ in range(1000)])
    return dict(rounds=len(idx), wins=int(won.sum()),
                wins_delta=int((result[:,0]==1).sum()-(base[:,0]==1).sum()),
                choices=np.bincount(actions,minlength=len(ACTIONS)).tolist(),
                changes_from_bt=int((actions != data["base"][idx]).sum()), cancellations=int(records[:,0].sum()),
                base_losses_hp=int(records[:,1].sum()), base_destroyed=int(finished.sum()),
                win_regressions=int((~won & (base[:,0]==1)).sum()),
                time_to_win_mean_s=float(terminals[won].mean()/1000) if won.any() else None,
                base_finish_median_s=float(np.median(terminals[finished])/1000) if finished.any() else None,
                own_hp_mean=float(records[:,3].mean()), mean_reward=float(chosen_reward.mean()),
                gain=float(gain.mean()), gain_interval=np.quantile(samples,(.025,.975)).tolist())


def comparison(data, rewards, out):
    scores,digests = learn(data,rewards,out)
    margins = (0., .002, .005, .01, .02, .05, float("inf"))
    val = data["fold"]==1
    grid = [(m,summarize(data,rewards,choices(data,scores,m),val)) for m in margins]
    margin = max(grid,key=lambda x:(not x[1]["win_regressions"],x[1]["wins"],x[1]["base_destroyed"],
                -(x[1]["time_to_win_mean_s"] or DURATION/1000),x[1]["mean_reward"],x[0]))[0]
    chosen = choices(data,scores,margin)
    results = {}
    for i,fold in enumerate(FOLDS):
        mask = data["fold"]==i
        results[fold] = dict(bt=summarize(data,rewards,data["base"],mask),
                             learned=summarize(data,rewards,chosen,mask))
    return dict(fits=digests, validation_margins=[(m if np.isfinite(m) else None,g) for m,g in grid],
                selected_margin=margin if np.isfinite(margin) else None, result=results), scores, chosen


def run(out,bundle,n,history=None):
    torch.set_num_threads(1)
    field,provenance = load_bundle(bundle,"uc")
    snapshots,registration = compile_routes(field)
    banks = None
    calibration = None
    if history is not None:
        historical=json.loads(history.read_text())
        if historical["schema"]!="uc_base_history_audit_v1":
            raise ValueError("Wrong base calibration schema")
        dev={tuple(r["series"]) for r in historical["rows"]["development"]}
        holdout={tuple(r["series"]) for r in historical["rows"]["tdt_holdout"]}
        groups=historical["development_hp_by_series"]
        if not groups or dev & holdout or any(tuple(r["series"]) not in dev for r in groups):
            raise ValueError("Only non-held-out development series can seed training worlds")
        pools=tuple(tuple(r["hp_2027"]) for r in groups)
        if len(pools)<len(FOLDS) or any(not bank or any(type(v) is not int or not 0<v<=10_000 for v in bank) for bank in pools):
            raise ValueError("Invalid normalized base HP sample")
        order=np.random.default_rng(SEED).permutation(len(pools))
        bins=dict(zip(FOLDS,np.array_split(order,len(FOLDS)),strict=True))
        banks={k:tuple(pools[i] for i in v) for k,v in bins.items()}
        calibration=dict(historical_sha256=sha256(history),development_series=len(pools),holdout_series=len(holdout),
                         scenario_folds={k:[groups[i]["series"] for i in v] for k,v in bins.items()},
                         base_hp_range=[min(map(min,pools)),max(map(max,pools))])
    data = generate(snapshots,n,historical_banks=banks)
    legacy_dir, result_dir = out/"legacy", out/"official_win"
    legacy_dir.mkdir()
    result_dir.mkdir()
    legacy, old_scores, old_chosen = comparison(data, objective(*np.moveaxis(data["outcome"],-1,0)), legacy_dir)
    official, scores, chosen = comparison(data, task_reward(data), result_dir)
    old_data=generate(snapshots,n,historical_banks=banks,legacy_gate=True)
    old_rewards=task_reward(old_data)
    gate_compare={fold:dict(legacy=summarize(old_data,old_rewards,old_data["base"],old_data["fold"]==i),
                            current=summarize(data,task_reward(data),data["base"],data["fold"]==i),
                            prior_push_count=int(old_data["legal"][old_data["fold"]==i,2].sum()),
                            current_push_count=int(data["legal"][data["fold"]==i,2].sum()))
                  for i,fold in enumerate(FOLDS)}
    coverage = {}
    for i,fold in enumerate(FOLDS):
        mask = data["fold"]==i
        wins = (data["outcome"][mask,:,0]==1)&data["legal"][mask]
        base_win = wins[np.arange(int(mask.sum())),data["base"][mask]]
        coverage[fold] = dict(legal_counts=data["legal"][mask].sum(0).tolist(),
                              opening_status=np.bincount(data["opening_armor"][mask],minlength=3).tolist(),
                              possible_win_changes=int((wins.any(1)&~base_win).sum()),
                              possible_push_win_vs_hold=int((wins[:,2]&~wins[:,0]).sum()),
                              styles={str(slot):np.bincount(data["style"][mask,j],minlength=len(ROLE_STYLES[j])).tolist()
                                      for j,slot in enumerate(ROSTERS["uc"])})
    if any(sha256(ROOT / r["path"]) != r["sha256"] for r in provenance.values()):
        raise ValueError("Map changed during experiment")
    archive = out/"replay.npz"
    np.savez_compressed(archive,**data, scores=scores, chosen=chosen, legacy_scores=old_scores, legacy_chosen=old_chosen)
    return dict(schema="uc_advantage_episode_v3", seed=SEED, action_order=ACTIONS, fold_order=FOLDS,
                role_styles=dict(zip(ROSTERS["uc"],ROLE_STYLES,strict=True)), worlds_per_fold=n,
                map_provenance=provenance, approaches=registration, coverage=coverage,
                legacy_control_reward_same_new_gate=legacy, base_priority=official, gate_comparison=gate_compare,
                calibration=calibration,replay_sha256=sha256(archive))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--uc-bundle",type=Path,default=BUNDLES["uc"])
    p.add_argument("--worlds-per-fold",type=int,default=2048)
    p.add_argument("--historical-base-audit",type=Path)
    args=p.parse_args()
    if args.worlds_per_fold < 1:
        p.error("Need positive episode count")
    args.out.mkdir(parents=True)
    write(args.out/"summary.json",run(args.out,args.uc_bundle.resolve(),args.worlds_per_fold,args.historical_base_audit))


if __name__=="__main__":
    main()
