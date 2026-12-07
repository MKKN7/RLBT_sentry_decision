#!/usr/bin/env python3
"""Compare the Nav2 static raster with the occupancy implied by the source CAD."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
from yaml import safe_load


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_bt.amcl_prior import PriorOptions, build_priors
from rl_bt.layered_geometry import read_binary_stl
from rl_bt.semantic_nav_observation import inside_polygon


def read_static_raster(bundle, metadata):
    """Read the manifest target of planning_map_server, never the preview PNG."""
    config = safe_load((bundle / metadata["files"]["planning"]).read_text())
    origin = config["origin"]
    if (config["mode"] != "trinary" or config["negate"] != 0 or origin[2] != 0.
            or not np.allclose(origin[:2], metadata["grid_statistics"]["origin_xy_m"])
            or not math.isclose(config["resolution"], metadata["resolution_m"])
            or not 1./255. < config["free_thresh"] < 50./255. < config["occupied_thresh"] < 1.):
        raise ValueError("unexpected planning raster format or frame")
    tag, shape, max_value, payload = (bundle / config["image"]).read_bytes().split(b"\n", 3)
    width, height = map(int, shape.split())
    if tag != b"P5" or max_value != b"255":
        raise ValueError("expected a binary PGM raster")
    pixels = np.frombuffer(payload, dtype=np.uint8).reshape(height, width)[::-1].T
    if not np.isin(pixels, [0, 205, 254]).all():
        raise ValueError("map PGM includes pixels outside its free/occupied/unknown palette")
    return np.where(pixels == 254, 0, np.where(pixels == 0, 100, -1)).astype(np.int8)


def count_cells(grid):
    return {"free": int((grid == 0).sum()), "lethal": int((grid == 100).sum()),
            "unknown": int((grid == -1).sum())}


def describe_centerline(occupancy, distance, ix, *, inflation_radius, inscribed_radius):
    samples = distance[ix]
    return {**count_cells(occupancy[ix]),
            "min_distance_to_lethal_m": round(float(samples.min()), 6),
            "samples_within_inflation_radius": int((samples <= inflation_radius + 1e-9).sum()),
            "samples_within_inscribed_radius": int((samples <= inscribed_radius + 1e-9).sum())}


def audit(bundle, *, radius):
    metadata = json.loads((bundle / "map_bundle.json").read_text())
    semantics = json.loads((bundle / metadata["files"]["semantics"]).read_text())
    digest = hashlib.sha256((ROOT / metadata["mesh_project_path"]).read_bytes()).hexdigest()
    if digest != metadata["mesh_sha256"] or metadata["scene"] != semantics["scene"]:
        raise ValueError("CAD digest or bundle scene disagrees with mesh/semantics")
    triangle = read_binary_stl(ROOT / metadata["mesh_project_path"])
    resolution = float(metadata["resolution_m"])
    length, width, height = metadata["box_lwh_m"]
    inscribed = min(length, width)/2. + .004  # same footprint padding as launch_cad_box_nav
    priors = build_priors(triangle, seed_xyz_m=[(*metadata["engineering_start_xyyaw"][:2],
                                               metadata["engineering_start_ground_m"])],
                          options=PriorOptions(body_height_m=height,
                                               scan_height_m=metadata["mid360_xyz_m"][2],
                                               scan_half_band_m=.035, resolution_m=resolution,
                                               max_slope_deg=metadata["max_ramp_deg"]))
    raw, plan = priors.traversability_xy, read_static_raster(bundle, metadata)
    with np.load(bundle / metadata["files"]["spawn_support"]) as archive:
        if not np.array_equal(plan, archive["occupancy_xy"]):
            raise ValueError("Nav2 PGM occupancy differs from spawn/support archive")
    if raw.shape != plan.shape or not np.allclose(priors.origin_xy_m,
                                                 metadata["grid_statistics"]["origin_xy_m"]):
        raise ValueError("reconstructed CAD occupancy has a different raster frame")
    origin = np.asarray(priors.origin_xy_m)
    cell_xy = (np.indices(raw.shape).reshape(2, -1).T+.5)*resolution+origin
    # Distance is measured to the nearest lethal cell centre. This bounds the
    # static inflation influence; live scan marking is outside this audit.
    d_raw = distance_transform_edt(raw != 100, sampling=resolution)
    d_plan = distance_transform_edt(plan != 100, sampling=resolution)
    added = (raw != 100) & (plan == 100)
    removed = (raw == 100) & (plan != 100)
    features = {}
    for feature in semantics["tunnels"] + semantics["ramps"]:
        mask = inside_polygon(cell_xy, feature["polygon_xy_m"]).reshape(raw.shape)
        if feature["kind"] == "tunnel":
            axis = np.asarray(feature["axis_xy"])
            a, b = np.asarray(feature["covered_boundary_centers_xy_m"])
            # Extend beyond the roof by more than half the reference box.
            a, b = a-(length/2.+.13)*axis, b+(length/2.+.13)*axis
        else:
            a, b = np.asarray(feature["lower_and_upper_centers_xy_m"])
        samples = np.linspace(a, b, 91)
        cell = np.floor((samples-origin)/resolution+1e-9).astype(int)
        if (cell < 0).any() or (cell >= np.asarray(raw.shape)).any():
            raise ValueError(f"{feature['id']}: centreline outside occupancy map")
        ix = tuple(cell.T)
        features[feature["id"]] = {
            "kind": feature["kind"], "cad_admitted": bool(feature["traversable"]),
            "raw_cad_outline_cells": count_cells(raw[mask]), "planning_outline_cells": count_cells(plan[mask]),
            "added_lethal_cells_inside_outline": int(added[mask].sum()),
            "removed_lethal_cells_inside_outline": int(removed[mask].sum()),
            "centerline_extent_xy_m": [a.tolist(), b.tolist()],
            "raw_cad_centerline": describe_centerline(raw, d_raw, ix, inflation_radius=radius,
                                                       inscribed_radius=inscribed),
            "planning_centerline": describe_centerline(plan, d_plan, ix, inflation_radius=radius,
                                                        inscribed_radius=inscribed),
        }
    return {"scene": metadata["scene"], "bundle": str(bundle.resolve()), "mesh_sha256": digest,
            "static_input_yaml": metadata["files"]["planning"], "static_inflation_radius_m": radius,
            "inscribed_radius_m": inscribed,
            "raw_cad_cells": count_cells(raw), "planning_cells": count_cells(plan),
            "added_lethal_cells": int(added.sum()), "removed_lethal_cells": int(removed.sum()),
            "total_changed_cells": int((raw != plan).sum()), "features": features}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="+", type=Path)
    parser.add_argument("--inflation-radius", type=float, default=.40,
                        help="Static distance radius for this check, in metres")
    args = parser.parse_args()
    if not math.isfinite(args.inflation_radius) or args.inflation_radius < 0.:
        parser.error("--inflation-radius must be finite and nonnegative")
    print(json.dumps({"scope": "Nav2 static occupancy and nearest lethal cell distance; no live obstacle layer",
                      "maps": [audit(path, radius=args.inflation_radius) for path in args.bundle]},
                     indent=2))
