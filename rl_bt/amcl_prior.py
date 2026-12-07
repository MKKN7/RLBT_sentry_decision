"""Offline CAD to co-registered AMCL and passability OccupancyGrids.

Only the two-dimensional grids leave this module. The temporary mesh heights
select a connected CAD floor and reject surfaces that intersect the reference
height band; they are not an online elevation layer. Nav2 must still check
the actual oriented footprint and live obstacle observations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from rl_bt.layered_geometry import rasterize_vertical_surfaces


@dataclass(frozen=True)
class PriorOptions:
    body_height_m: float
    scan_height_m: float
    resolution_m: float = .05
    scan_half_band_m: float = .020
    max_slope_deg: float = 28.
    max_step_m: float = .035
    skin_m: float = .003
    seed_tolerance_m: float = .05

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Prior options must be finite and positive")
        if self.max_slope_deg >= 60 or self.scan_half_band_m >= self.scan_height_m:
            raise ValueError("Expected a driveable slope and a scan band above the floor")
        if self.skin_m >= self.max_step_m or self.max_step_m >= self.body_height_m:
            raise ValueError("Expected skin < step < body height")


@dataclass(frozen=True)
class MapPriors:
    origin_xy_m: tuple[float, float]
    resolution_m: float
    amcl_xy: np.ndarray
    traversability_xy: np.ndarray
    support_z_xy_m: np.ndarray

    def cell(self, xy_m):
        return tuple(np.floor((np.asarray(xy_m) - self.origin_xy_m) / self.resolution_m + 1e-9).astype(int))


def _triangle_cell_ranges(triangles, origin, shape, resolution, *, max_batch_pairs=80_000):
    """Yield cell ids and exact vertical intervals after clipping each face in XY."""
    lower = np.maximum(np.floor((triangles[..., :2].min(1) - origin - 1e-7) / resolution).astype(int), 0)
    upper = np.minimum(np.floor((triangles[..., :2].max(1) - origin + 1e-7) / resolution).astype(int), shape - 1)
    span = np.maximum(upper + 1 - lower, 0)
    counts = np.prod(span, axis=1)
    ends = np.r_[0, np.cumsum(counts)]
    for first in range(0, int(ends[-1]), max_batch_pairs):
        pairs = np.arange(first, min(first + max_batch_pairs, ends[-1]))
        face = np.searchsorted(ends[1:], pairs, side="right")
        within = pairs - ends[face]
        ij = lower[face] + np.column_stack((within // span[face, 1], within % span[face, 1]))
        low = origin + ij * resolution
        # Normalize XY to the cell centre; clipping calculations work for
        # triangles with line-like vertical projections as well.
        half = resolution / 2
        tri = triangles[face].copy()
        tri[..., :2] -= (low + half)[:, None, :]
        z_min = np.full(len(face), np.inf)
        z_max = np.full(len(face), -np.inf)

        def consider(z, valid):
            np.minimum(z_min, np.where(valid, z, np.inf), out=z_min)
            np.maximum(z_max, np.where(valid, z, -np.inf), out=z_max)

        for i in range(3):
            a, b = tri[:, i], tri[:, (i + 1) % 3]
            consider(a[:, 2], np.all(np.abs(a[:, :2]) <= half + 1e-7, axis=1))
            delta = b - a
            for axis in range(2):
                other = 1 - axis
                nonzero = np.abs(delta[:, axis]) > 1e-12
                denom = np.where(nonzero, delta[:, axis], 1.)
                for value in (-half, half):
                    t = (value - a[:, axis]) / denom
                    valid = nonzero & (t >= -1e-8) & (t <= 1 + 1e-8)
                    valid &= np.abs(a[:, other] + t * delta[:, other]) <= half + 1e-7
                    consider(a[:, 2] + t * delta[:, 2], valid)
        a = tri[:, 0]
        ab, ac = tri[:, 1] - a, tri[:, 2] - a
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        nonzero = np.abs(det) > 1e-12
        denom = np.where(nonzero, det, 1.)
        for x in (-half, half):
            for y in (-half, half):
                dx, dy = x - a[:, 0], y - a[:, 1]
                u = (dx * ac[:, 1] - dy * ac[:, 0]) / denom
                v = (ab[:, 0] * dy - ab[:, 1] * dx) / denom
                valid = nonzero & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
                consider(a[:, 2] + u * ab[:, 2] + v * ac[:, 2], valid)
        valid = np.isfinite(z_min)
        yield ij[valid, 0] * shape[1] + ij[valid, 1], z_min[valid], z_max[valid]


def _expand(source_cells, offsets):
    counts = offsets[source_cells + 1] - offsets[source_cells]
    parents = np.repeat(np.arange(len(source_cells)), counts)
    within = np.arange(len(parents)) - np.repeat(np.cumsum(counts) - counts, counts)
    return parents, offsets[source_cells[parents]] + within


def _select_connected_floor(z, cells, blocked, num_cells, shape, origin, resolution, seeds, options):
    counts = np.bincount(cells, minlength=num_cells)
    offsets = np.r_[0, np.cumsum(counts)]
    ids = np.arange(len(z))
    ix, iy = np.divmod(cells, shape[1])
    a_list, b_list = [], []
    for shift, neighbour_exists in ((shape[1], ix + 1 < shape[0]), (1, iy + 1 < shape[1])):
        pending = ids[neighbour_exists & ~blocked]
        owner, b = _expand(cells[pending] + shift, offsets)
        a = pending[owner]
        max_step = max(options.max_step_m, resolution * math.tan(math.radians(options.max_slope_deg)))
        keep = ~blocked[b] & (np.abs(z[a] - z[b]) <= max_step + 1e-6)
        a_list.append(a[keep]); b_list.append(b[keep])
    a, b = np.concatenate(a_list), np.concatenate(b_list)
    graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(z), len(z))).tocsr()
    _, labels = connected_components(graph, directed=False)
    seeds = np.asarray(seeds, dtype=float)
    if seeds.ndim != 2 or seeds.shape[1] != 3 or not len(seeds) or not np.isfinite(seeds).all():
        raise ValueError("Expected one or more finite CAD floor seed XYZ coordinates")
    components = set()
    for xyz in seeds:
        ij = np.floor((xyz[:2] - origin) / resolution + 1e-9).astype(int)
        if (ij < 0).any() or (ij >= shape).any():
            raise ValueError(f"CAD floor seed {xyz.tolist()} falls outside the map")
        cell = ij[0] * shape[1] + ij[1]
        nodes = ids[offsets[cell]:offsets[cell + 1]]
        eligible = nodes[(~blocked[nodes]) & (np.abs(z[nodes] - xyz[2]) <= options.seed_tolerance_m)]
        if not len(eligible):
            raise ValueError(f"No clear CAD floor within tolerance of seed {xyz.tolist()}")
        nearest = eligible[np.argmin(np.abs(z[eligible] - xyz[2]))]
        components.add(int(labels[nearest]))
    reached = ~blocked & np.isin(labels, tuple(components))
    ground = np.full(num_cells, np.inf, dtype=np.float32)
    # A 2D navigation prior cannot model two routes at the same XY. Select
    # the lower connected layer, retaining passages under overhead surfaces.
    np.minimum.at(ground, cells[reached], z[reached])
    return ground


def _collapsed_layer_edges(ground, options):
    # Different 3D routes can be independently reachable from the seed and
    # collapse to adjacent XY cells with different floor heights. Block the
    # upper side of the discontinuity in the 2D map so it cannot shortcut
    # between layers, without blocking the lower route under an overhang.
    edges = np.zeros(ground.shape, dtype=bool)
    slope = math.tan(math.radians(options.max_slope_deg))
    for a, b, distance in (
        (np.s_[:-1, :], np.s_[1:, :], 1.),
        (np.s_[:, :-1], np.s_[:, 1:], 1.),
        (np.s_[:-1, :-1], np.s_[1:, 1:], math.sqrt(2)),
        (np.s_[:-1, 1:], np.s_[1:, :-1], math.sqrt(2)),
    ):
        dz = np.zeros(ground[a].shape, dtype=ground.dtype)
        common = np.isfinite(ground[a]) & np.isfinite(ground[b])
        np.subtract(ground[a], ground[b], out=dz, where=common)
        step = max(options.max_step_m, distance * options.resolution_m * slope) + 1e-6
        edges[a] |= dz > step
        edges[b] |= dz < -step
    return edges


def build_priors(triangles, *, seed_xyz_m, options: PriorOptions) -> MapPriors:
    """Generate dry-run navigation priors in mesh world coordinates (Z up)."""
    triangles = np.asarray(triangles, dtype=float)
    resolution = options.resolution_m
    # Reject downward CAD faces as floor candidates, but retain them for the
    # collision pass below (the underside of a passage roof matters there).
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("Expected a finite nonempty (N,3,3) CAD mesh")
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    nz = normal[:, 2]
    sloped = nz > 1e-12
    sloped &= nz > np.linalg.norm(normal, axis=1) * math.cos(math.radians(options.max_slope_deg - .0001))
    if not sloped.any():
        raise ValueError("No upward CAD floor candidates")
    lo, hi = triangles[..., :2].min(axis=(0, 1)), triangles[..., :2].max(axis=(0, 1))
    # STL float32 coordinates commonly sit a few ULPs off the intended metre grid.
    lo, hi = np.round(lo, decimals=6), np.round(hi, decimals=6)
    layers = rasterize_vertical_surfaces(triangles[sloped], resolution=resolution,
        bounds_xy=np.stack((lo, hi)), max_slope_deg=options.max_slope_deg, merge_tolerance_m=.001)
    origin, shape = layers["origin_xy_m"], layers["grid_shape_xy"]
    num_cells = int(np.prod(shape))
    offsets = layers["column_offsets"]
    z = layers["surface_z_m"]
    cells = np.repeat(np.arange(num_cells), np.diff(offsets))
    blocked = np.zeros(len(z), dtype=bool)
    # Small seams and skins are allowed within max_step_m. A tall solid of
    # any orientation within the rest of the body band blocks the cell.
    floor_band = max(options.max_step_m,
        resolution * math.sqrt(2) * math.tan(math.radians(options.max_slope_deg)) / 2)
    ranges = list(_triangle_cell_ranges(triangles, origin, shape, resolution))
    for cell, z_min, z_max in ranges:
        owner, node = _expand(cell, offsets)
        support = z[node]
        overlap = ((z_max[owner] > support + floor_band)
                   & (z_min[owner] <= support + options.body_height_m + options.skin_m))
        blocked[node[overlap]] = True
    ground = _select_connected_floor(z, cells, blocked, num_cells, shape, origin, resolution,
        seed_xyz_m, options)
    reachable = np.isfinite(ground)
    traversability = np.full(num_cells, -1, dtype=np.int8)
    traversability[cells] = 100  # CAD floor exists but is obstructed or disconnected
    traversability[reachable] = 0
    # Paint the thin scanner slice against the nearest connected floor at
    # walls, including walls in cells for which no floor point could survive.
    ground_grid = ground.reshape(tuple(shape))
    traversability[_collapsed_layer_edges(ground_grid, options).ravel()] = 100
    distance, idx = distance_transform_edt(~reachable.reshape(tuple(shape)), sampling=resolution,
        return_indices=True)
    scan_plane = ground_grid[tuple(idx)].ravel() + options.scan_height_m
    scan_plane[distance.ravel() > .35] = np.inf
    amcl = np.where(reachable, 0, -1).astype(np.int8)
    for cell, z_min, z_max in ranges:
        height = scan_plane[cell]
        hit = ((z_max >= height - options.scan_half_band_m)
               & (z_min <= height + options.scan_half_band_m))
        amcl[cell[hit]] = 100
    ground[~reachable] = np.nan
    return MapPriors(tuple(float(v) for v in origin), float(resolution),
        amcl.reshape(tuple(shape)), traversability.reshape(tuple(shape)), ground_grid)


def write_map_bundle(out_dir, priors: MapPriors):
    """Save ROS map_server YAML/PGM pairs with a common world-pose origin."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, occupancy in (("amcl", priors.amcl_xy), ("traversability", priors.traversability_xy)):
        pgm = np.full(occupancy.shape, 205, dtype=np.uint8)
        pgm[occupancy == 0] = 254
        pgm[occupancy == 100] = 0
        width, height = pgm.shape
        (out_dir / f"{name}.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode() + pgm.T[::-1].tobytes())
        x, y = priors.origin_xy_m
        yaml = out_dir / f"{name}.yaml"
        yaml.write_text(f"image: {name}.pgm\nmode: trinary\nresolution: {priors.resolution_m:.12g}\n"
            f"origin: [{x:.12g}, {y:.12g}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
        paths[name] = yaml
    return paths
