"""Offline ordinary-ground travel costs for neutral inspection on a CAD raster."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra

from rl_bt.ramp_routing import ramp_layer_mask
from rl_bt.tunnel_routing import _ordinary_graph


def ordinary_mask(occupancy, support_z, origin_xy, resolution_m, box_lwh, tunnels, ramps):
    """Use the ordinary navigator's conservative clearance; admit no terrain crossing."""
    occupancy, support = np.asarray(occupancy), np.asarray(support_z, dtype=float)
    origin, box = np.asarray(origin_xy, dtype=float), np.asarray(box_lwh, dtype=float)
    if (occupancy.ndim != 2 or not occupancy.size or occupancy.shape != support.shape
            or origin.shape != (2,) or box.shape != (3,) or not np.isfinite([*origin, *box]).all()
            or np.any(box <= 0.) or not math.isfinite(resolution_m) or resolution_m <= 0.
            or not np.isin(occupancy, (-1, 0, 100)).all()):
        raise ValueError("Invalid CAD occupancy or ordinary footprint geometry")
    free = (occupancy == 0) & np.isfinite(support)
    free &= ~ramp_layer_mask(ramps, support, origin, resolution_m)
    distance = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * resolution_m
    radius = np.linalg.norm(box[:2]) / 2.
    margin = radius + math.sqrt(2.) * resolution_m
    ordinary = free & (distance >= margin + .008)
    x, y = (origin[i] + (np.arange(free.shape[i]) + .5) * resolution_m for i in range(2))
    for tunnel in tunnels:
        center = np.asarray(tunnel["center_xy_m"], dtype=float)
        axis = np.asarray(tunnel["axis_xy"], dtype=float)
        length, width = float(tunnel["covered_length_m"]), float(tunnel["roof_width_m"])
        norm = np.linalg.norm(axis)
        if (center.shape != (2,) or axis.shape != (2,) or not np.isfinite([*center, *axis, length, width]).all()
                or min(norm, length, width) <= 0.):
            raise ValueError(f"Invalid CAD tunnel geometry: {tunnel['id']}")
        axis /= norm
        dx, dy = x[:, None] - center[0], y[None, :] - center[1]
        ordinary &= ((abs(dx * axis[0] + dy * axis[1]) > length / 2. + margin)
                     | (abs(-dx * axis[1] + dy * axis[0]) > width / 2. + margin))
    return ordinary


def build_route_table(ordinary, origin_xy, resolution_m, engineering_start_xy, *,
                      count=16, cruise_mps=.45, station_margin_m=.12):
    """Select neutral stops by network distance and build one shared lookup table.

    Stops are cell centres on the ordinary component of the engineering start.
    The first stop is the start cell; remaining stops are farthest from the
    current set in cumulative route length, with lexicographic cell tie breaks.
    Regions outside that component are excluded from the task distribution.
    """
    ordinary = np.asarray(ordinary)
    origin, start = np.asarray(origin_xy, dtype=float), np.asarray(engineering_start_xy, dtype=float)
    if (ordinary.dtype != bool or ordinary.ndim != 2 or not ordinary.size
            or start.shape != (2,) or origin.shape != (2,) or not np.isfinite([*start, *origin]).all()
            or type(count) is not int or count < 2 or not math.isfinite(station_margin_m) or station_margin_m < 0.
            or not all(math.isfinite(v) and v > 0. for v in (resolution_m, cruise_mps))):
        raise ValueError("Invalid ordinary mask or route-table parameters")
    start_cell = np.floor((start - origin) / resolution_m).astype(int)
    if np.any(start_cell < 0) or np.any(start_cell >= ordinary.shape) or not ordinary[tuple(start_cell)]:
        raise ValueError("Engineering start is not ordinary ground in the CAD frame")
    shape = ordinary.shape
    graph = _ordinary_graph(ordinary, resolution_m)
    station_clearance = distance_transform_edt(np.pad(ordinary, 1))[1:-1, 1:-1] * resolution_m
    eligible = (ordinary & (station_clearance >= station_margin_m)).ravel()
    current = int(np.ravel_multi_index(start_cell, shape))
    if not eligible[current]:
        raise ValueError("Engineering start does not provide the required station margin")
    selected, rows, predecessors = [], [], []
    nearest = np.full(ordinary.size, np.inf)
    for _ in range(count):
        selected.append(current)
        row, pred = dijkstra(graph, directed=False, indices=current, return_predecessors=True)
        rows.append(row)
        predecessors.append(pred)
        nearest = np.minimum(nearest, row)
        eligible &= np.isfinite(row)
        eligible[current] = False
        if len(selected) < count:
            if not eligible.any():
                raise ValueError("Insufficient eligible cells in the start component")
            current = int(np.where(eligible, np.round(nearest, 9), -np.inf).argmax())

    ij = np.column_stack(np.unravel_index(selected, shape))
    distances = np.stack([row[selected] for row in rows])
    if not np.allclose(distances, distances.T, atol=1e-8, rtol=0.):
        raise AssertionError("Ordinary route costs must be symmetric")
    # Copy the canonical direction before ceiling to avoid reversing an edge
    # changing its integer duration through floating-point accumulation.
    distances = np.triu(distances) + np.triu(distances, 1).T
    milliseconds = np.ceil(distances / cruise_mps * 1000.)
    if np.any(milliseconds > np.iinfo(np.int32).max):
        raise ValueError("Travel millisecond costs exceed the course range")
    paths = []
    for i, pred in enumerate(predecessors):
        for j in range(i + 1, count):
            node = selected[j]
            sequence = [node]
            while node != selected[i]:
                node = int(pred[node])
                if node < 0:
                    raise AssertionError("Finite route missing a predecessor")
                sequence.append(node)
            cells = np.column_stack(np.unravel_index(sequence[::-1], shape))
            paths.append(dict(source=i, target=j, cells_xy=cells.tolist()))
    return dict(grid_origin_xy_m=origin.tolist(), resolution_m=resolution_m, grid_shape_xy=list(shape),
                cruise_mps=cruise_mps, station_margin_m=station_margin_m,
                ordinary_cell_count=int(ordinary.sum()), anchor_component_cell_count=int(np.isfinite(rows[0]).sum()),
                site_cells_xy=ij.tolist(), site_xy_m=(origin + (ij + .5) * resolution_m).tolist(),
                distance_m=distances.tolist(), travel_ms=milliseconds.astype(np.int64).tolist(), paths=paths)
