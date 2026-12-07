"""Fit a small, offline UC stay/switch value model on paired terminal returns."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_planner_bridge import InspectionTarget, SnapshotKey
from rl_bt.match_area_replan import ORIGIN
from rl_bt.match_area_replay import Area, AreaLayout, Presence, SiteBinding
from rl_bt.match_settlement import UCAerialStructureLoss
from rl_bt.match_switch_value import DURATION, FEATURES, HISTORY_MS, UCSwitchBenchmark, objective, return_components
from rl_bt.match_timeline import TimedField
from rl_bt.uc_aerial_clearance import AerialClearance, edge_name
from scripts.replay_inspection_planner_bridge import FIXTURES, ROOT, load_bundle
from scripts.report_inspection_round_batch import write
from scripts.run_cad_web import BUNDLES

LAYOUT_SPLITS = {"train": tuple(range(12)), "validation": (12, 13, 14, 15), "test": (16, 17, 18, 19, 20, 21)}
SEEDS = (51217, 51229, 51241)
THRESHOLDS = (-.15, 0., .10, .25, .50)


def compile_layout(field, index):
    origin, stops = FIXTURES["uc"]
    # Twenty-two nearby but distinct locations on the real map, with synthetic region labels.
    dx, dy = .08 * (index % 11 - 5), .05 * (index // 11 - 4)
    sites = (SiteBinding("near", (stops[0][0][0] + dx, stops[0][0][1] + dy), Area("outpost", 1)),
             SiteBinding("far", (stops[1][0][0] - dy, stops[1][0][1] + dx), Area("base", 1)))
    layout = AreaLayout(field.identity, sites)
    bank = {}
    targets = tuple(InspectionTarget(s.task_id, s.goal_xy_m, DURATION/1000) for s in sites)
    for i, (name, pos) in enumerate(((ORIGIN, origin), *((s.task_id, s.goal_xy_m) for s in sites))):
        key = SnapshotKey(field.identity, f"uc:switch-layout:{index}", i)
        bank[name], _ = field.snapshot(key, start_xy_m=pos, targets=targets, generated_at_s=0.,
                                      valid_for_s=.5, compare_managed=False)
    needed = ((ORIGIN, "near"), ("near", "far"))
    if any(next(r.ordinary for r in bank[source].proposals if r.target.task_id == goal) is None
           for source, goal in needed):
        return None
    return UCSwitchBenchmark(layout, bank, origin)


def world(bench, rng):
    """Fixture sensor and exogenous occupation have a common clock, not a common API."""
    t = int(rng.choice((30, 55, 90, 135, 190, 250, 315, 360, 385, 400))) * 1000
    propensity = int(rng.integers(3))
    far, near = bench.sites["far"].area, bench.sites["near"].area
    past = []
    for offset in (*HISTORY_MS, 0):
        stamp = t - offset
        rate = (.12, .46, .78)[propensity] if offset else (.06, .13, .24)[propensity]
        if rng.random() < rate:
            past.append(Presence(far, 1, stamp - 1000, stamp + 1200))
    if rng.random() < .38:
        past.append(Presence(near, 1, int(rng.integers(0, 10_000)), min(DURATION, t+int(rng.integers(2000, 30_000)))))
    future = []
    if rng.random() < (.10, .48, .91)[propensity]:
        start = t + int(rng.integers(2000, 19_001))
        if start < DURATION:
            end = DURATION if rng.random() < .86 else min(DURATION, start+int(rng.integers(5000, 34_000)))
            future.append(Presence(far, 1, start, end))
    if rng.random() < .23:
        start = min(DURATION-1, t+int(rng.integers(2500, 30_001)))
        future.append(Presence(near, 1, start, DURATION))
    if rng.random() < .48:
        start = t + int(rng.integers(9000, 90_001))
        if start < DURATION:
            end = DURATION if rng.random() < .84 else min(DURATION, start+int(rng.integers(8000, 42_000)))
            future.append(Presence(Area("outpost", 0), 1, start, end))

    normal = []
    for offset in (*HISTORY_MS, 0):
        receipt = t-offset
        for name, area in (("near", near), ("far", far)):
            if rng.random() < (.20 if offset else .10):
                continue
            age = int(rng.choice((0, 500, 1000, 2500), p=(.27, .42, .25, .06)))
            stamp = receipt - age
            present = any(w.area == area and w.start_ms <= stamp < w.end_ms for w in past)
            normal.append(TimedField(receipt, name, present, stamp))
    status = int(rng.choice(4, p=(.77, .08, .08, .07)))
    edge = edge_name("near", "far")
    air = () if status == 3 else (TimedField(t, edge, status != 1, t - (2000 if status == 2 else 500)),)
    hp = int(rng.choice((410, 300, 95), p=(.72, .20, .08)))
    # Fixed input from a simulated referee log, independent of either decision.
    impacts = (UCAerialStructureLoss(t-2000, 1, "outpost", 0, 113),) if rng.random() < .20 else ()
    return dict(at_ms=t, ground_reports=normal, background=(*past, *future), own_hp=hp, aerial_losses=impacts,
                clearance=AerialClearance(bench.layout.map, (("near", "far"),), air, 1500))


def dataset(field, worlds_per_layout):
    records = {"features": [], "legal": [], "layout": [], "time_ms": [], "keep": [], "switch": []}
    trajectories = {}
    admitted, rejected = [], []
    for candidate in range(121):
        bench = compile_layout(field, candidate)
        if bench is None:
            rejected.append(candidate)
            continue
        admitted.append((candidate, bench))
        if len(admitted) == sum(len(s) for s in LAYOUT_SPLITS.values()):
            break
    if len(admitted) < sum(len(s) for s in LAYOUT_SPLITS.values()):
        raise ValueError("Insufficient verified UC layouts")
    for split, groups in LAYOUT_SPLITS.items():
        for group in groups:
            candidate, bench = admitted[group]
            trajectories[str(group)] = dict(split=split, candidate=candidate, near_xy=bench.sites["near"].goal_xy_m,
                                             far_xy=bench.sites["far"].goal_xy_m, first_eta_ms=bench.arrival,
                                             transfer_eta_ms=bench.transfer, seed=1492700+group)
            rng = np.random.default_rng(1492700+group)
            for _ in range(worlds_per_layout):
                pair = bench.compare(**world(bench, rng))
                keep = return_components(pair.keep)
                switch = return_components(pair.switch) if pair.switch is not None else keep
                records["legal"].append(pair.permitted)
                records["features"].append(pair.features if pair.permitted else (0.,)*len(FEATURES))
                records["layout"].append(group)
                records["time_ms"].append(pair.at_ms)
                records["keep"].append(keep)
                records["switch"].append(switch)
    return ({k: np.asarray(v, dtype=np.float32 if k == "features" else None) for k,v in records.items()},
            trajectories, rejected)


def fit(features, targets, train, validation, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(features.shape[1], 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.008)
    x = torch.from_numpy(features)
    y = torch.from_numpy(targets.astype(np.float32))
    indices = torch.from_numpy(np.flatnonzero(train))
    best = None
    for epoch in range(32):
        for idx in indices[torch.randperm(len(indices))].split(128):
            loss = (net(x[idx]).squeeze(1) - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            mse = (net(x[validation]).squeeze(1)-y[validation]).square().mean().item()
        if best is None or mse < best[0]:
            best = mse, epoch+1, {k: p.detach().clone() for k,p in net.state_dict().items()}
    net.load_state_dict(best[2])
    with torch.no_grad():
        predictions = net(x).squeeze(1).numpy()
    return predictions, best


def _outcome(data, action, subset):
    if np.any(action & ~data["legal"]):
        raise AssertionError("Policy bypassed a route/health/clearance gate")
    return np.where(action[:, None], data["switch"], data["keep"])[subset]


def paired_effect(data, subset, action, reference):
    outcome = _outcome(data, action, subset)
    base = _outcome(data, reference, subset)
    effect = objective(*outcome.T)-objective(*base.T)
    groups = data["layout"][subset]
    per_group = np.asarray([effect[groups == g].mean() for g in np.unique(groups)])
    rng = np.random.default_rng(62710)
    draws = rng.choice(per_group, (3000, len(per_group)), replace=True).mean(1)
    return dict(gain=float(effect.mean()), gain_95=np.quantile(draws, (.025,.975)).tolist(),
                win_diff=int((outcome[:, 0] == 1).sum()-(base[:, 0] == 1).sum()),
                control_diff=float((outcome[:, 1]-base[:, 1]).mean()))


def measure(data, subset, action):
    keep, switch = data["keep"], data["switch"]
    outcome = _outcome(data, action, subset)
    folded = paired_effect(data, subset, action, data["legal"])
    losses = (switch[:, 0] < keep[:, 0]) & subset
    gains = (switch[:, 0] > keep[:, 0]) & subset
    return dict(rounds=len(outcome), switches=int((action & subset).sum()),
                wins=int((outcome[:,0] == 1).sum()), draws=int((outcome[:,0] == 0).sum()),
                win_diff_vs_rule=folded["win_diff"], mean_control=float(outcome[:,1].mean()),
                mean_control_diff_vs_rule=folded["control_diff"], alpha_gain=folded["gain"], alpha_gain_95=folded["gain_95"],
                losing_switches_rejected=int((losses & ~action).sum()), winning_switches_rejected=int((gains & ~action).sum()))


def run(out, bundle, worlds_per_layout):
    field, provenance = load_bundle(bundle, "uc")
    data, layouts, rejected = dataset(field, worlds_per_layout)
    legal = data["legal"]
    split = {name: np.isin(data["layout"], ids) for name, ids in LAYOUT_SPLITS.items()}
    targets = objective(*data["switch"].T)-objective(*data["keep"].T)
    if any(not np.any(mask & legal) for mask in split.values()):
        raise ValueError("Every split needs at least one legal switch")
    models = {}
    predictions = []
    for seed in SEEDS:
        pred, (mse, epoch, weights) = fit(data["features"], targets, split["train"] & legal, split["validation"] & legal, seed)
        path = out / f"value_{seed}.pt"
        torch.save(weights, path)
        models[str(seed)] = dict(epoch=epoch, validation_mse=mse, sha256=sha256(path))
        predictions.append(pred)
    prediction = np.mean(predictions, axis=0)
    tune = {str(th): measure(data, split["validation"], legal & (prediction > th)) for th in THRESHOLDS}
    qualified = [(row["alpha_gain"], -abs(th), th) for th in THRESHOLDS
                 if (row := tune[str(th)])["alpha_gain_95"][0] > 0]
    threshold = max(qualified)[2] if qualified else None
    if threshold is None:
        evaluation = legal.copy()
    else:
        evaluation = legal & (prediction > threshold)
    history_cols = [FEATURES.index(f"target_lag_{lag}_occupied") for lag in HISTORY_MS]
    history = data["features"][:, history_cols].sum(1)
    comparators = {"stay": np.zeros_like(legal), "rule": legal, "history_veto": legal & (history < 2),
                   "learned_calibrated": evaluation, "learned_zero": legal & (prediction > 0)}
    report = {name: measure(data, split["test"], action) for name,action in comparators.items()}
    direct = {name: paired_effect(data, split["test"], evaluation, comparators[name])
              for name in ("stay", "history_veto")}
    archive = out / "pairs.npz"
    np.savez_compressed(archive, **data, prediction=prediction)
    if any(sha256(ROOT / row["path"]) != row["sha256"] for row in provenance.values()):
        raise ValueError("UC source map changed during training")
    return dict(schema="uc_switch_value_v1", map_provenance=provenance, layouts=layouts,
                rejected_layout_candidates=rejected,
                features=FEATURES, models=models, validation=tune, selected_threshold=threshold, test=report,
                calibrated_head_to_head=direct,
                dataset_sha256=sha256(archive), worlds_per_layout=worlds_per_layout,
                split_counts={k: dict(total=int(m.sum()), permitted=int((m&legal).sum()),
                                      gains=int((m & (targets>0)).sum()), losses=int((m & (targets<0)).sum()))
                              for k,m in split.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--uc-bundle", type=Path, default=BUNDLES["uc"])
    p.add_argument("--worlds-per-layout", type=int, default=96)
    a = p.parse_args()
    if a.worlds_per_layout <= 0:
        p.error("--worlds-per-layout must be positive")
    torch.set_num_threads(1)
    a.out.mkdir(parents=True)
    write(a.out/"summary.json", run(a.out, a.uc_bundle.resolve(), a.worlds_per_layout))


if __name__ == "__main__":
    main()
