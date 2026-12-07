"""Reproduce map → current planner → offline inspection decision on UL and UC."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from yaml import safe_load

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.inspection_planner_bridge import (CRUISE_MPS, InspectionMap, InspectionTarget,
                                             MapIdentity, SnapshotKey, rank_by_eta)
from scripts.audit_cad_planning_raster import read_static_raster


ROOT = Path(__file__).resolve().parents[1]
BUNDLES = {
    "ul": ROOT / "runs/cad_traversal_20261125/maps/ul",
    "uc": ROOT / "runs/cad_tunnel_joint_20261126/uc_maps_continuous",
}
FIXTURES = {
    "ul": ((1.5, 7.), (((5.98, 3.98), 16.), ((2.02, 3.78), 16.),
                      ((7.62, 7.5), 40.), ((-1., -1.), 60.))),
    "uc": ((22.86, 9.06), (((19.54, 9.46), 8.), ((24.98, 12.74), 15.),
                          ((18.78, 6.18), 20.), ((5.14, 6.94), 60.))),
}


def load_bundle(bundle, scene):
    """Load the same grids as the workbench and verify their static provenance."""
    paths = {}
    digests = {}

    def record(role, path):
        paths[role] = path
        digests[role] = sha256(path)
        return path

    manifest = json.loads(record("bundle", bundle / "map_bundle.json").read_text())
    files = manifest["files"]
    semantics = json.loads(record("terrain", bundle / files["semantics"]).read_text())
    config = safe_load(record("planning_yaml", bundle / files["planning"]).read_text())
    record("planning_pgm", bundle / config["image"])
    mesh = record("mesh", ROOT / manifest["mesh_project_path"])
    if (manifest["schema"] != "cad_box_nav_v1" or manifest["scene"] != scene or semantics["scene"] != scene
            or manifest["frame_id"] != "map" or semantics["frame_id"] != manifest["frame_id"]
            or digests["mesh"] != manifest["mesh_sha256"]):
        raise ValueError(f"{scene}: map identity, frame or source mesh disagrees with manifest")
    if scene == "ul":
        source = json.loads(record("derivation", mesh.parent / "manifest.json").read_text())
        record("step", ROOT / source["official_step"])
        if source["geometry_sha256"] != digests["mesh"] or source["official_step_sha256"] != digests["step"]:
            raise ValueError("UL source STEP and derived mesh provenance do not match")

    grid = read_static_raster(bundle, manifest)
    with np.load(record("support", bundle / files["spawn_support"]), allow_pickle=False) as archive:
        support = archive["support_z_xy_m"]
        if not np.array_equal(archive["occupancy_xy"], grid):
            raise ValueError(f"{scene}: planning PGM and support cache disagree")
    stats = manifest["grid_statistics"]
    if (grid.shape != tuple(stats["shape_xy"]) or grid.shape != support.shape
            or np.any((grid == 0) & ~np.isfinite(support))):
        raise ValueError(f"{scene}: grid dimensions or free-cell support disagree with manifest")
    if any(sha256(path) != digests[role] for role, path in paths.items()):
        raise ValueError(f"{scene}: inputs changed while loading the bundle")
    grid.setflags(write=False)
    support.setflags(write=False)
    map_hash = hashlib.sha256(json.dumps(digests, sort_keys=True).encode("ascii")).hexdigest()
    identity = MapIdentity(scene, f"{scene}:{manifest['schema']}", map_hash, manifest["frame_id"])
    provenance = {role: dict(path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                             sha256=digests[role]) for role, path in paths.items()}
    return InspectionMap(identity, grid, support, tuple(stats["origin_xy_m"]), manifest["resolution_m"],
                         tuple(manifest["box_lwh_m"]), tuple(semantics["tunnels"]), tuple(semantics["ramps"])), provenance


def replay(bundle, scene):
    field, provenance = load_bundle(bundle, scene)
    start, stops = FIXTURES[scene]
    now = 100.125
    targets = tuple(InspectionTarget(f"stop_{i+1:02d}", xy, 100. + window, .35)
                    for i, (xy, window) in enumerate(stops))
    key = SnapshotKey(field.identity, f"{scene}-offline-fixture", 0)
    snapshot, diagnostics = field.snapshot(key, start_xy_m=start, targets=targets,
                                           generated_at_s=100., valid_for_s=.5)
    result = rank_by_eta(snapshot, expected_key=key, now_s=now)
    blocked_key = SnapshotKey(key.map, key.session_id, 1)
    blocked_snapshot, _ = field.snapshot(blocked_key, start_xy_m=start, targets=targets[-1:],
                                         generated_at_s=100., valid_for_s=.5)
    hold = rank_by_eta(blocked_snapshot, expected_key=blocked_key, now_s=now)
    direct_finish = {t.task_id: now + math.dist(start, t.goal_xy_m) / CRUISE_MPS + t.service_s for t in targets}
    return dict(input_files=provenance, start_xy_m=start, decision_at_s=now, snapshot=asdict(snapshot),
                diagnostics=[asdict(d) for d in diagnostics], ranking=asdict(result),
                straight_line_finish_s_diagnostic=direct_finish,
                shadow_suggestion=result.ordered_task_ids[0] if result.ordered_task_ids else "HOLD",
                only_unreachable=asdict(hold), execution_authorized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ul-bundle", type=Path, default=BUNDLES["ul"])
    parser.add_argument("--uc-bundle", type=Path, default=BUNDLES["uc"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sources = ("rl_bt/tunnel_routing.py", "rl_bt/ramp_routing.py", "rl_bt/inspection_planner_bridge.py",
               "scripts/audit_cad_planning_raster.py")
    digests = {path: sha256(ROOT / path) for path in sources}
    report = dict(schema="offline_inspection_planner_bridge_v1", cruise_mps=CRUISE_MPS,
                  implementation_sha256=digests,
                  scenes={scene: replay(getattr(args, f"{scene}_bundle").resolve(), scene) for scene in BUNDLES})
    if any(sha256(ROOT / path) != digest for path, digest in digests.items()):
        raise ValueError("Planner source changed during the replay")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
