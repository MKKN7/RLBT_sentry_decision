"""Compile static, footprint-checked travel for offline neutral inspection."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from rl_bt.support_costmap import SupportCostmap


def _grid_graph(safe, cell_m):
    ids = np.full(safe.shape, -1, dtype=np.int32)
    ids[safe] = np.arange(np.count_nonzero(safe), dtype=np.int32)
    a, b, weights = [], [], []
    for x0, x1, y0, y1, diag in (
        (slice(None, -1), slice(1, None), slice(None), slice(None), False),
        (slice(None), slice(None), slice(None, -1), slice(1, None), False),
        (slice(None, -1), slice(1, None), slice(None, -1), slice(1, None), True),
        (slice(None, -1), slice(1, None), slice(1, None), slice(None, -1), True),
    ):
        start, end = ids[x0, y0], ids[x1, y1]
        possible = (start >= 0) & (end >= 0)
        if diag:
            possible &= (ids[x0, y1] >= 0) & (ids[x1, y0] >= 0)
        left, right = start[possible], end[possible]
        a.extend((left, right))
        b.extend((right, left))
        weights.append(np.full(2 * len(left), cell_m * (math.sqrt(2.) if diag else 1.)))
    n = int(safe.sum())
    return coo_matrix((np.concatenate(weights), (np.concatenate(a), np.concatenate(b))),
                      shape=(n, n)).tocsr()


def _farthest(cells, indices, count):
    """Geometry-only sites; all ties follow ordered cell indices."""
    xy = cells[indices]
    first = int(np.argmin(np.square(xy - xy.mean(0)).sum(1)))
    separation = np.full(len(xy), np.inf)
    selection = []
    for _ in range(count):
        selection.append(indices[first])
        np.minimum(separation, np.square(xy - xy[first]).sum(1), out=separation)
        separation[first] = -1.
        first = int(separation.argmax())
    return selection


def _stations(cells, labels, site_count, resolution):
    if len(cells) < site_count:
        raise ValueError("Not enough footprint-safe cells for the requested stations")
    counts = np.bincount(labels)
    largest, *other = np.argsort(-counts, kind="stable")
    # One anonymous sample per adequately sized smaller component (at most
    # two). It provides a disconnected negative control without dominating.
    min_cells = max(10, math.ceil(.35 / resolution ** 2))
    minor = [int(i) for i in other if counts[i] >= min_cells][:max(0, min(2, site_count - 2))]
    major_n = min(int(counts[largest]), site_count - len(minor))
    selected = _farthest(cells, np.flatnonzero(labels == largest), major_n)
    selected += [_farthest(cells, np.flatnonzero(labels == i), 1)[0] for i in minor]
    if len(selected) < site_count:
        used = set(selected)
        # Degenerate layouts can have fewer eligible large components.
        selected.extend([i for i in range(len(cells)) if i not in used][:site_count - len(selected)])
    return np.asarray(selected)


def _path(predecessor, start, end):
    nodes = [end]
    while nodes[-1] != start:
        previous = int(predecessor[nodes[-1]])
        if previous < 0:
            raise AssertionError("Finite distance without a predecessor chain")
        nodes.append(previous)
    return nodes[::-1]


def compile_tables(grid: SupportCostmap, *, radius_m, site_count=16):
    """Build distances and packed polyline witnesses on one frozen map.

    Cell centers must be farther from blocked centers than the disk radius
    plus a full cell diagonal. Each 8-neighbor edge point is within half a
    diagonal of one of its endpoints and each blocked square is within half a
    diagonal of its center. Thus the continuous disk sweep is disjoint from
    blocked squares; padding the map treats its outside the same way.
    """
    if not isinstance(grid, SupportCostmap):
        raise TypeError("Expected a SupportCostmap")
    occupancy = np.asarray(grid.occupancy_xy)
    origin = np.asarray(grid.origin_xy_m, dtype=float)
    r = float(grid.resolution_m)
    if (occupancy.ndim != 2 or 0 in occupancy.shape or not np.isin(occupancy, (-1, 0, 100)).all()
            or origin.shape != (2,) or not np.isfinite(origin).all()
            or not math.isfinite(r) or r <= 0. or not math.isfinite(radius_m) or radius_m < 0.
            or type(site_count) is not int or site_count < 2):
        raise ValueError("Invalid map, footprint or site count")
    threshold = radius_m + math.sqrt(2.) * r + 1e-9
    clearance = distance_transform_edt(np.pad(occupancy == 0, 1), sampling=r)[1:-1, 1:-1]
    safe = clearance > threshold
    if int(safe.sum()) < site_count:
        raise ValueError("Not enough footprint-safe cells for the requested stations")
    cells = np.argwhere(safe)
    graph = _grid_graph(safe, r)
    _, components = connected_components(graph, directed=False)
    selected = _stations(cells, components, site_count, r)
    stations = origin + (cells[selected] + .5) * r
    shortest, pred = dijkstra(graph, directed=True, indices=selected, return_predecessors=True)
    distance = shortest[:, selected]
    if not np.allclose(distance, distance.T, rtol=0., atol=1e-9):
        raise AssertionError("Symmetric footprint graph produced asymmetric distances")
    straight = np.linalg.norm(stations[:, None] - stations[None, :], axis=-1)
    if np.any(distance < straight - 1e-9):
        raise AssertionError("Path lengths cannot undercut the direct distance")
    offsets = np.zeros((site_count, site_count, 2), dtype=np.int64)
    pieces = []
    size = 0
    # Reuse the reverse of a witness so both directions export the same
    # geometric path and identical length even at floating-point tie breaks.
    for i in range(site_count):
        for j in range(i, site_count):
            if not np.isfinite(distance[i, j]):
                continue
            trace = cells[_path(pred[i], selected[i], selected[j])]
            step = np.diff(trace, axis=0)
            if np.any(np.abs(step) > 1) or np.any(np.all(step == 0, axis=1)):
                raise AssertionError("Unexpected nonlocal edge in route witness")
            if len(trace) > 2:
                trace = trace[np.r_[True, np.any(step[1:] != step[:-1], axis=1), True]]
            xy = origin + (trace + .5) * r
            length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
            if not math.isclose(length, distance[i, j], rel_tol=0., abs_tol=1e-9):
                raise AssertionError("Route witness length differs from the grid distance")
            distance[i, j] = distance[j, i] = length
            offsets[i, j] = size, len(xy)
            pieces.append(xy)
            size += len(xy)
            if i != j:
                offsets[j, i] = size, len(xy)
                pieces.append(xy[::-1])
                size += len(xy)
    return dict(stations_xy_m=stations, station_components=components[selected],
                distance_m=distance, straight_m=straight, path_offsets=offsets,
                path_xy_m=np.concatenate(pieces), footprint_safe_xy=safe,
                clearance_threshold_m=threshold)
