"""UC switching under independent incumbent and target pressure, on held-out CAD endpoints."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rl_bt.inspection_cad_route_table import build_route_table, ordinary_mask
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_planner_bridge import (InspectionSnapshot, InspectionTarget, OrdinaryRoute, PlannedInspection,
                                             SnapshotKey)
from rl_bt.match_area_replan import ORIGIN
from rl_bt.match_area_replay import Area, AreaLayout, Presence, SiteBinding
from rl_bt.match_settlement import UCAerialStructureLoss
from rl_bt.match_switch_value import (DURATION, FEATURES, HISTORY_MS, INCUMBENT_HISTORY, UCSwitchBenchmark, objective,
                                      return_components)
from rl_bt.match_timeline import TimedField
from rl_bt.uc_aerial_clearance import AerialClearance
from scripts.replay_inspection_planner_bridge import FIXTURES, ROOT, load_bundle
from scripts.report_inspection_round_batch import write
from scripts.run_cad_web import BUNDLES
from scripts.train_uc_switch_value import SEEDS, fit, measure, paired_effect

INPUTS = FEATURES + INCUMBENT_HISTORY
THRESHOLDS = (-.2, -.1, 0., .1, .2)
DOMAINS = ("train", "validation", "test", "weak_link", "replication")


def compile_layouts(field):
    origin = FIXTURES["uc"][0]
    mask = ordinary_mask(field.occupancy_xy, field.support_z_xy_m, field.origin_xy_m, field.resolution_m,
                         field.box_lwh_m, field.tunnels, field.ramps)
    table = build_route_table(mask, field.origin_xy_m, field.resolution_m, origin, count=25)
    xy = tuple(map(tuple, table["site_xy_m"]))
    r = table["resolution_m"]
    paths = {}
    xy0 = np.asarray(table["grid_origin_xy_m"])
    for row in table["paths"]:
        a, b = row["source"], row["target"]
        path = tuple(map(tuple, xy0 + (np.asarray(row["cells_xy"]) + .5) * r))
        paths[a, b], paths[b, a] = path, path[::-1]

    split = np.split(np.random.default_rng(1629).permutation(np.arange(1, len(xy))), (12, 18))
    layouts = {}
    manifest = {}
    for role, station_ids in zip(DOMAINS[:3], split, strict=True):
        pairs = [(int(a), int(b)) for a in station_ids for b in station_ids if a != b
                 and 4000 <= table["travel_ms"][a][b] <= 65_000 and table["travel_ms"][0][a] <= 65_000]
        pairs.sort(key=lambda ab: (table["travel_ms"][ab[0]][ab[1]], *ab))
        count = {"train": 16, "validation": 8, "test": 12}[role]
        if len(pairs) < count:
            raise ValueError(f"Not enough ordinary CAD site pairs for {role}")
        entries = []
        for i in np.linspace(0, len(pairs)-1, count, dtype=int):
            a, b = pairs[i]
            id_ = len(manifest)
            sites = (SiteBinding("near", xy[a], Area("outpost", 1)), SiteBinding("far", xy[b], Area("base", 1)))
            bank = {}
            targets = tuple(InspectionTarget(s.task_id, s.goal_xy_m, DURATION/1000) for s in sites)
            for source, n in ((ORIGIN, 0), ("near", a), ("far", b)):
                key = SnapshotKey(field.identity, f"uc:pressure:{id_}", n)
                rows = tuple(PlannedInspection(t, OrdinaryRoute(table["distance_m"][n][m], table["travel_ms"][n][m]/1000,
                                                                  paths.get((n, m), (xy[n],))))
                             for t, m in zip(targets, (a, b), strict=True))
                bank[source] = InspectionSnapshot(key, 0., .5, rows)
            bench = UCSwitchBenchmark(AreaLayout(field.identity, sites), bank, xy[0])
            manifest[id_] = dict(split=role, stations=(a,b), xy_m=(xy[a],xy[b]), approach_ms=bench.arrival,
                                 transfer_ms=bench.transfer)
            entries.append((id_, bench))
        layouts[role] = entries
    return layouts, manifest, dict(station_splits=[sorted(map(int, ids)) for ids in split], origin=xy[0],
                                    ordinary_cells=table["ordinary_cell_count"], cruise_mps=table["cruise_mps"])


def world(bench, rng, *, weak_link=False):
    """Both sites have persistent and transient cases; future regime is never an actor input."""
    begin = max(35_000, bench.arrival + 14_000)
    t = int(rng.integers((begin + 499)//500, 750)) * 500
    near_area, far_area = bench.sites["near"].area, bench.sites["far"].area
    pressured_here, pressured_there = (bool(v) for v in rng.integers(0, 2, 2))
    now_here = rng.random() < (.86 if pressured_here else .22)
    occupancy = []
    if now_here:
        start = max(0, bench.arrival - int(rng.integers(1500, 9000)))
        # The positive persistence cue is current, but not a guarantee of future presence.
        p = (.77 if pressured_here else .18) if not weak_link else .48
        end = DURATION if rng.random() < p else min(DURATION, t+int(rng.integers(1000, 23_001)))
        occupancy.append(Presence(near_area, 1, start, end))
    else:
        for lag in HISTORY_MS:
            if rng.random() < (.54 if pressured_here else .14):
                occupancy.append(Presence(near_area, 1, t-lag-1250, t-lag+500))
        if rng.random() < .24:
            occupancy.append(Presence(near_area, 1, t+int(rng.integers(1000, 12_001)), DURATION))
    for lag in HISTORY_MS:
        if rng.random() < (.77 if pressured_there else .18):
            occupancy.append(Presence(far_area, 1, t-lag-1250, t-lag+500))
    if rng.random() < .10:
        occupancy.append(Presence(far_area, 1, t-1000, t+int(rng.integers(1000, 8000))))
    p = (.88 if pressured_there else .16) if not weak_link else .51
    if rng.random() < p:
        enter = t+int(rng.integers(2000, 32_001))
        end = DURATION if rng.random() < .85 else min(DURATION, enter+int(rng.integers(5000, 40_001)))
        if enter < end:
            occupancy.append(Presence(far_area, 1, enter, end))
    # Blue earns points only if it controls this and continues to own the blue outpost position.
    if rng.random() < .84:
        enter = t + int(rng.integers(-12_000, 42_001))
        if enter < DURATION:
            occupancy.append(Presence(Area("outpost", 0), 1, enter, DURATION))

    reports = []
    for lag in (*HISTORY_MS, 0):
        receipt = t-lag
        for name, area in (("near", near_area), ("far", far_area)):
            if rng.random() < (.25 if weak_link else .12):
                continue
            age = int(rng.choice((0, 500, 1000, 2500), p=(.20, .36, .28, .16) if weak_link else (.35,.36,.24,.05)))
            sampled = receipt-age
            occupied = any(w.area == area and w.start_ms <= sampled < w.end_ms for w in occupancy)
            reports.append(TimedField(receipt, name, occupied, sampled))
    mode = int(rng.choice(4, p=(.78, .08, .08, .06)))
    air = () if mode == 3 else (TimedField(t, "near>far", mode != 1, t-(2000 if mode == 2 else 500)),)
    hp = int(rng.choice((410, 300, 95), p=(.72, .20, .08)))
    impacts = (UCAerialStructureLoss(t-2000, 1, "outpost", 0, 113),) if rng.random() < .20 else ()
    return dict(at_ms=t, ground_reports=reports, background=occupancy, own_hp=hp, aerial_losses=impacts,
                clearance=AerialClearance(bench.layout.map, (("near", "far"),), air, 1500), incumbent_history=True)


def dataset(layouts, count):
    rows = []
    for domain, role in enumerate(DOMAINS):
        entries = layouts[role if role in layouts else "test"]
        for idx, bench in entries:
            rng = np.random.default_rng(np.random.SeedSequence((570091, idx, domain)))
            for _ in range(count):
                pair = bench.compare(**world(bench, rng, weak_link=role == "weak_link"))
                keep = return_components(pair.keep)
                switch = return_components(pair.switch) if pair.permitted else keep
                rows.append((domain, idx, pair.at_ms, pair.permitted,
                             pair.features if pair.permitted else (0.,)*len(INPUTS), keep, switch))
    return {k: np.asarray(v, dtype=np.float32 if k == "features" else None)
            for k, v in zip(("domain", "layout", "time_ms", "legal", "features", "keep", "switch"), zip(*rows), strict=True)}


def run(bundle, out, count):
    field, provenance = load_bundle(bundle, "uc")
    layouts, manifest, cad = compile_layouts(field)
    data = dataset(layouts, count)
    legal, x = data["legal"], data["features"]
    folds = {role: data["domain"] == k for k, role in enumerate(DOMAINS)}
    target = objective(*data["switch"].T)-objective(*data["keep"].T)
    train, val = folds["train"] & legal, folds["validation"] & legal
    if any(not np.any(m & legal) for m in folds.values()):
        raise ValueError("Each domain requires legal counterfactuals")
    fits, decisions, preds, calibration = {}, {}, {}, {}
    for variant, values in (("current_only", x[:, :10].copy()), ("history", x)):
        traces = []
        for seed in SEEDS:
            predicted, (mse, epoch, weights) = fit(values, target, train, val, seed)
            p = out/f"{variant}_{seed}.pt"
            torch.save(weights, p)
            fits[f"{variant}_{seed}"] = dict(validation_mse=mse, epoch=epoch, sha256=sha256(p))
            traces.append(predicted)
        predicted = np.mean(traces, axis=0)
        preds[variant] = predicted
        thresholds = [(paired_effect(data, folds["validation"], legal & (predicted > t), np.zeros_like(legal))["gain"],
                       -abs(t), t) for t in THRESHOLDS]
        best = max(thresholds)
        calibration[variant] = dict(threshold=best[2] if best[0] > 0 else None, validation_gain_vs_stay=best[0])
        decisions[variant] = legal & (predicted > best[2]) if best[0] > 0 else np.zeros_like(legal)

    far_seen = x[:, [INPUTS.index(f"target_lag_{lag}_occupied") for lag in HISTORY_MS]].sum(1)
    here_now = x[:, INPUTS.index("incumbent_observed_occupied")] == 1
    owned = x[:, INPUTS.index("incumbent_complete_or_temporary")] == 1
    stay = np.zeros_like(legal)
    candidates = dict(stay=stay, rule=legal, history_veto=legal & (far_seen < 2),
                      pressured_incumbent=legal & here_now & ~owned & (far_seen < 2),
                      incumbent_control=legal & ~owned, **decisions)
    result = {}
    for name in DOMAINS[2:]:
        rows = folds[name]
        result[name] = dict(policies={n: measure(data, rows, action) for n, action in candidates.items()},
                            current_vs={n: paired_effect(data, rows, decisions["current_only"], action)
                                        for n, action in candidates.items() if n != "current_only"},
                            history_vs={n: paired_effect(data, rows, decisions["history"], action)
                                        for n, action in candidates.items() if n != "history"})
    geom_hash = sha256(ROOT / provenance["bundle"]["path"])
    if any(sha256(ROOT / v["path"]) != v["sha256"] for v in provenance.values()):
        raise ValueError("Map changed during training")
    archive = out/"paired_rounds.npz"
    np.savez_compressed(archive, **data, **{f"prediction_{k}": v for k,v in preds.items()})
    r = data["switch"][:, 0]-data["keep"][:, 0]
    return dict(schema="uc_switch_pressure_v2", cad=cad, geometry_bundle_sha256=geom_hash, map_provenance=provenance,
                layouts=manifest, fits=fits, calibration=calibration, inputs=INPUTS, pairs_sha256=sha256(archive),
                seeds=SEEDS, worlds_per_layout=count, result=result, domain_order=DOMAINS,
                comparator_protocol="incumbent_control added after first test; replication uses new world seeds, same held-out stations",
                domains={name: dict(rounds=int(mask.sum()), legal=int((mask & legal).sum()),
                                    switch_better_result=int((mask & (r > 0)).sum()),
                                    switch_worse_result=int((mask & (r < 0)).sum())) for name, mask in folds.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--uc-bundle", type=Path, default=BUNDLES["uc"])
    p.add_argument("--worlds-per-layout", type=int, default=192)
    args = p.parse_args()
    if args.worlds_per_layout <= 0:
        p.error("--worlds-per-layout must be positive")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    write(args.out/"summary.json", run(args.uc_bundle.resolve(), args.out, args.worlds_per_layout))


if __name__ == "__main__":
    main()
