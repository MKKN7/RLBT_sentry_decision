"""Replay neutral inspection schedules on independent UL and UC map-derived tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from yaml import safe_load

from rl_bt.inspection_field_routes import compile_tables
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_referee_replay import make_clock
from rl_bt.inspection_round_batch import Course, simulate
from rl_bt.match_timeline import ROUND_PROFILES
from rl_bt.semantic_nav_observation import inside_polygon
from rl_bt.support_costmap import SupportCostmap
from scripts.audit_cad_planning_raster import read_static_raster
from scripts.evaluate_inspection_referee_dispatch import TRAINING_ARCHIVE, load_frozen
from scripts.report_inspection_round_batch import verify, write
from scripts import train_inspection_round_ppo as ranker


ROOT = Path(__file__).resolve().parents[1]
BUNDLES = Path("runs/cad_map_repair_20261124/release_maps")
SPEEDS = (.30, .45, .60)
MODES = ("cad", "straight_eta_same_mask")
POLICIES = ("earliest", "three_step", *(f"ppo_{seed}" for seed in ranker.SEEDS))
SEEDS = {"ul": 79701, "uc": 79707}
LAYOUTS = 1536
NEAR_COUNT = 7
BOOT_OFFSET = 700_000


def load_grid(base, scene):
    bundle = base / scene
    bundle_meta = bundle / "map_bundle.json"
    meta = json.loads(bundle_meta.read_text(encoding="utf-8"))
    files = meta["files"]
    semantics_path = bundle / files["semantics"]
    semantics = json.loads(semantics_path.read_text(encoding="utf-8"))
    mesh = ROOT / meta["mesh_project_path"]
    inputs = [bundle_meta, semantics_path, mesh, bundle / files["spawn_support"], bundle / files["planning"]]
    inputs.append(bundle / safe_load(inputs[-1].read_text(encoding="utf-8"))["image"])
    if scene == "ul":
        derivation_file = mesh.parent / "manifest.json"
        derivation = json.loads(derivation_file.read_text(encoding="utf-8"))
        step = ROOT / derivation["official_step"]
        if derivation["geometry_sha256"] != meta["mesh_sha256"] or sha256(step) != derivation["official_step_sha256"]:
            raise ValueError("STEP and derived geometry provenance do not match")
        inputs.extend((derivation_file, step))
    source = {str(p.resolve().relative_to(ROOT)): sha256(p) for p in inputs}
    if (meta["scene"] != scene or semantics["scene"] != scene or semantics["frame_id"] != "map"
            or sha256(mesh) != meta["mesh_sha256"]):
        raise ValueError("Bundle does not match scene and archived source mesh")
    occupancy = read_static_raster(bundle, meta)
    with np.load(bundle / files["spawn_support"], allow_pickle=False) as a:
        if not np.array_equal(occupancy, a["occupancy_xy"]):
            raise ValueError("PGM and support archive differ")
        if np.any((occupancy == 0) & ~np.isfinite(a["support_z_xy_m"])):
            raise ValueError("Planning raster exposes cells without supported floor")
    origin = np.asarray(meta["grid_statistics"]["origin_xy_m"])
    resolution = float(meta["resolution_m"])
    if tuple(meta["grid_statistics"]["shape_xy"]) != occupancy.shape:
        raise ValueError("Raster shape differs from manifest")
    cell_xy = origin + (np.indices(occupancy.shape).reshape(2, -1).T + .5) * resolution
    excluded = np.zeros(occupancy.shape, dtype=bool)
    features = semantics["tunnels"] + semantics["ramps"]
    for item in features:
        excluded |= inside_polygon(cell_xy, item["polygon_xy_m"]).reshape(occupancy.shape)
    closed_count = int(((occupancy == 0) & excluded).sum())
    masked = np.where((occupancy == 0) & excluded, 100, occupancy).astype(np.int8)
    radius = float(np.linalg.norm(meta["box_lwh_m"][:2]) / 2 + .004)
    grid = SupportCostmap(f"{scene}:map", 0., origin, resolution, masked,
                          np.where(masked == -1, 100, masked), {})
    if any(sha256(ROOT / path) != digest for path, digest in source.items()):
        raise ValueError("Map inputs changed while loading")
    return grid, radius, dict(input_sha256=source, resolution_m=resolution, box_radius_with_padding_m=radius,
        origin_xy_m=origin.tolist(), raster_shape=list(occupancy.shape),
        tunnel_polygons_excluded=len(semantics["tunnels"]), ramp_polygons_excluded=len(semantics["ramps"]),
        additional_closed_cells=closed_count, unknown_cells=int((masked == -1).sum()))


def travel_times(distance, speed, reachable):
    return np.where(reachable, np.ceil(np.where(reachable, distance, 0.) * (1000. / speed)), -1).astype(np.int64)


def make_course(profile, rng_seed, routes, travel):
    rng = np.random.default_rng(rng_seed)
    components = routes["station_components"]
    unique, counts = np.unique(components, return_counts=True)
    largest = unique[counts.argmax()]
    origins = rng.choice(np.flatnonzero(components == largest), size=LAYOUTS)
    nearest = np.argsort(routes["straight_m"], axis=1, kind="stable")[:, :NEAR_COUNT]
    task_shape = (LAYOUTS, 24)
    near = nearest[origins[:, None], rng.integers(NEAR_COUNT, size=task_shape)]
    uniform = rng.integers(len(components), size=task_shape)
    sites = np.where(rng.random(task_shape) < .75, near, uniform)
    anchor = np.arange(8) * profile.duration_ms // 8
    release = (anchor + 500 * rng.integers(0, 12, size=(LAYOUTS, 8))).repeat(3, axis=1)
    deadline = np.minimum(profile.duration_ms, release + 500 * rng.integers(12, 38, size=task_shape))
    rewards = rng.integers(1, 10, size=task_shape)
    return Course(origins, sites, release, deadline, rewards, travel)


def ppo_score(profile, route_estimate, model, counts):
    @torch.inference_mode()
    def choose(_lanes, now, pos, sites, release, deadline, rewards, mask):
        counts[0] += len(pos)
        inputs = ranker.features(profile, route_estimate, now, pos, sites, release, deadline, rewards, mask)
        logits, _ = model(torch.from_numpy(inputs), torch.from_numpy(mask))
        return logits.argmax(1).numpy()
    return choose


def assess(scene, profile, routes, models, out):
    clock, _ = make_clock(scene, "healthy")
    distance = routes["distance_m"]
    reachable = np.isfinite(distance)
    mode_rows = {}
    traces = {k: [] for k in ("started_at", "finished_at", "points", "travel_ms", "straight_eta_ms")}
    for speed in SPEEDS:
        true_time = travel_times(distance, speed, reachable)
        straight_time = travel_times(routes["straight_m"], speed, reachable)
        course = make_course(profile, SEEDS[scene], routes, true_time)
        traces["travel_ms"].append(true_time)
        traces["straight_eta_ms"].append(straight_time)
        result, stats = {}, {}
        for mode, estimates in zip(MODES, (true_time, straight_time), strict=True):
            callbacks = {"earliest": None, "three_step": ranker.as_rule(profile, estimates)}
            calls = {name: [0] for name in models}
            callbacks.update({key: ppo_score(profile, estimates, model, calls[key]) for key, model in models.items()})
            result[mode] = {name: simulate(profile, clock, course, choose=callbacks[name]) for name in POLICIES}
            for row in result[mode].values():
                verify(profile, course, clock, row)
            stats[mode] = {name: dict(mean_points=float(row["reward"].mean()),
                mean_completed=float(row["completed"].mean()), multi_choices=calls[name][0] if name in calls else None)
                for name, row in result[mode].items()}
        for key, output_field in (("started_at", "started_at"), ("finished_at", "finished_at"), ("points", "reward")):
            traces[key].append(np.stack([np.stack([result[m][p][output_field] for p in POLICIES]) for m in MODES]))
        for k in ("started_at", "finished_at"):
            np.testing.assert_array_equal(result["cad"]["earliest"][k], result["straight_eta_same_mask"]["earliest"][k])
        points = traces["points"][-1]
        ppo = points[:, 2:].mean(1)

        def compare(x):
            return ranker.paired(x, np.random.default_rng(SEEDS[scene] + BOOT_OFFSET))

        contrasts = dict(cad_vs_straight_three_step=compare(points[0, 1] - points[1, 1]),
                         cad_vs_straight_ppo=compare(ppo[0] - ppo[1]),
                         cad_ppo_vs_three_step=compare(ppo[0] - points[0, 1]),
                         cad_ppo_vs_earliest=compare(ppo[0] - points[0, 0]))
        mode_rows[str(speed)] = dict(scores=stats, contrasts=contrasts)
    path = out / f"{scene}_trials.npz"
    np.savez_compressed(path, **{k: np.stack(v) for k, v in traces.items()}, origin=course.origin,
        tasks=course.tasks, release_ms=course.release_ms, deadline_ms=course.deadline_ms, reward=course.reward,
        speeds_mps=SPEEDS, modes=MODES, policies=POLICIES)
    return dict(by_speed=mode_rows, sha256=sha256(path))


def run(out, bundles, checkpoints):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, provenance = load_frozen(checkpoints)
    paths = ("scripts/evaluate_inspection_field_geometry.py", "scripts/audit_cad_planning_raster.py",
        "scripts/evaluate_inspection_referee_dispatch.py", "scripts/train_inspection_round_ppo.py",
        "scripts/report_inspection_round_batch.py", "rl_bt/inspection_field_routes.py",
        "rl_bt/inspection_round_batch.py", "rl_bt/inspection_round_rule.py", "rl_bt/support_costmap.py",
        "rl_bt/inspection_referee_replay.py", "rl_bt/match_timeline.py", "rl_bt/match_observation.py",
        "rl_bt/match_referee_adapter.py", "rl_bt/offline_referee_clock.py", "rl_bt/referee_protocol.py",
        "rl_bt/semantic_nav_observation.py", "rl_bt/inspection_grouped_dataset.py")
    manifest = dict(scope="neutral inspection on static original-map geometry; synthetic tasks; no actuation",
        nominal_speeds_mps=SPEEDS, seeds=SEEDS, layouts_per_scene=LAYOUTS, near_site_count=NEAR_COUNT,
        local_task_probability=.75, modes=MODES, policies=POLICIES, training_updates=0,
        original_model_archive=provenance, ranking_inputs="mode changes only ETA; same geometry mask and execution",
        source_sha256={p: sha256(ROOT / p) for p in paths})
    out.mkdir(parents=True, exist_ok=False)
    profiles = {}
    for scene, profile in ROUND_PROFILES.items():
        grid, radius, source = load_grid(bundles, scene)
        routes = compile_tables(grid, radius_m=radius)
        path = out / f"{scene}_routes.npz"
        np.savez_compressed(path, origin_xy_m=grid.origin_xy_m, resolution_m=grid.resolution_m,
                            occupancy_xy=grid.occupancy_xy,
                            **{k: v for k, v in routes.items() if isinstance(v, np.ndarray)})
        dist, straight = routes["distance_m"], routes["straight_m"]
        finite = np.isfinite(dist)
        pairs = ~np.eye(len(dist), dtype=bool)
        detours = (dist - straight)[finite & pairs]
        geometry = dict(archive_sha256=sha256(path), inputs=source, station_count=len(dist),
            station_components=len(np.unique(routes["station_components"])),
            footprint_safe_cells=int(routes["footprint_safe_xy"].sum()),
            graph_clearance_threshold_m=routes["clearance_threshold_m"],
            connected_pairs_directed=int((finite & pairs).sum()),
            unreachable_pairs_directed=int((~finite & pairs).sum()),
            route_longer_than_direct_0p5m=int((detours > .5).sum()),
            median_extra_m=float(np.median(detours)), max_extra_m=float(detours.max()))
        print(f"{scene}: {geometry['connected_pairs_directed']} finite off-diagonal map routes", flush=True)
        profiles[scene] = dict(geometry=geometry, trials=assess(scene, profile, routes, models, out))
    write(out / "manifest.json", manifest)
    write(out / "summary.json", dict(manifest=manifest, profiles=profiles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundles", type=Path, default=BUNDLES)
    parser.add_argument("--checkpoints", type=Path, default=TRAINING_ARCHIVE)
    args = parser.parse_args()
    run(args.out, args.bundles, args.checkpoints)
