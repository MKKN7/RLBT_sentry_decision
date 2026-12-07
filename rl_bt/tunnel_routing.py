"""Compare ordinary, tunnel and ramp routes in the same CAD frame."""
from collections import defaultdict
from heapq import heappop, heappush
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .cad_sim_terrain import (SIM_PRECISE_STAGE_TOLERANCE_M, TUNNEL_STAGE_SEARCH_M, central_ramp_crest, clicked_terrain,
                              staging_turn_clear)
from .ramp_routing import ramp_layer_mask, routed_ramp
from .ramp_observation import ramp_fixed_yaw_supported
from .semantic_nav_observation import inside_polygon
from .tunnel_observation import planar_half_extents
from .uc_perimeter import (PERIMETER_SPEED_MPS, perimeter_half_extents, perimeter_station,
                           perimeter_subpath, rectangular_apron_supported)


def _compact(path):
    """Keep corners and actual endpoint coordinates in a grid path."""
    path = np.asarray(path, dtype=float)
    delta = np.diff(path, axis=0)
    path = path[np.r_[True, np.linalg.norm(delta, axis=1) > 1e-9]]
    if len(path) > 2:
        delta = np.diff(path, axis=0)
        unit = delta / np.linalg.norm(delta, axis=1)[:, None]
        path = path[np.r_[True, np.any(np.abs(np.diff(unit, axis=0)) > 1e-6, axis=1), True]]
    return path


def _ordinary_graph(usable, resolution):
    """Eight neighbours; do not let a diagonal cut a blocked corner."""
    nodes = np.arange(usable.size, dtype=np.int32).reshape(usable.shape)
    a, b, costs = [], [], []
    for x0, x1, y0, y1, diagonal in (
        (slice(None, -1), slice(1, None), slice(None), slice(None), False),
        (slice(None), slice(None), slice(None, -1), slice(1, None), False),
        (slice(None, -1), slice(1, None), slice(None, -1), slice(1, None), True),
        (slice(None, -1), slice(1, None), slice(1, None), slice(None, -1), True),
    ):
        start, finish = (x0, y0), (x1, y1)
        keep = usable[start] & usable[finish]
        if diagonal:
            keep &= usable[x0, y1] & usable[x1, y0]
        a.append(nodes[start][keep])
        b.append(nodes[finish][keep])
        costs.append(np.full(np.count_nonzero(keep), resolution * (math.sqrt(2.) if diagonal else 1.)))
    return coo_matrix((np.concatenate(costs), (np.concatenate(a), np.concatenate(b))),
                      shape=(usable.size, usable.size)).tocsr()


def _ordinary_raster(free, origin, resolution, features, box):
    """Shared ordinary footprint and roof exclusion for both route searches."""
    radius = np.linalg.norm(box[:2])/2.
    clearance = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1]*resolution
    ordinary = free & (clearance >= radius+math.sqrt(2.)*resolution+.008)
    geoms = []
    x, y = (origin[i]+(np.arange(free.shape[i])+.5)*resolution for i in (0, 1))
    for feature in features:
        center = np.asarray(feature["center_xy_m"], dtype=float)
        forward = np.asarray(feature["axis_xy"], dtype=float)
        depth = float(feature["covered_length_m"])/2.
        width = float(feature["roof_width_m"])/2.
        if (center.shape != (2,) or forward.shape != (2,)
                or not np.isfinite([*center, *forward, depth, width]).all()
                or min(depth, width, np.linalg.norm(forward)) <= 0.):
            raise ValueError(f"Invalid CAD tunnel geometry: {feature['id']}")
        forward = forward/np.linalg.norm(forward)
        side = np.array([-forward[1], forward[0]])
        dx, dy = x[:, None]-center[0], y[None, :]-center[1]
        along = abs(dx*forward[0]+dy*forward[1])
        across = abs(dx*side[0]+dy*side[1])
        margin = radius+math.sqrt(2.)*resolution
        ordinary &= (along > depth+margin) | (across > width+margin)
        geoms.append((feature, center, forward, side, depth, width))
    return ordinary, geoms


def ordinary_blocked_prefix(path, current_xy, occupied, origin, resolution, box, *, horizon=2.0):
    """Locate repeated obstacle returns inside the upcoming ordinary footprint."""
    path = np.asarray(path, dtype=float)
    cells = np.argwhere(occupied)
    if len(path) < 2 or len(cells) < 3:
        return None
    radius = math.hypot(*box[:2])/2.+.05
    points = origin+(cells+.5)*resolution
    points = points[np.linalg.norm(points-current_xy, axis=1) <= horizon+radius]
    if len(points) < 3:
        return None
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    stations = np.linspace(0., min(horizon, lengths[-1]), max(2, math.ceil(horizon/.035)+1))
    samples = np.column_stack([np.interp(stations, lengths, path[:, i]) for i in range(2)])
    hits = np.linalg.norm(samples[:, None]-points[None, :], axis=2) <= radius
    if np.count_nonzero(hits.any(axis=0)) < 3:
        return None
    return float(stations[np.flatnonzero(hits.any(axis=1))[-1]])


def recent_ordinary_occupancy(frames, shape):
    """Return newest occupied cells corroborated by a distinct earlier scan."""
    recent = np.zeros(shape, dtype=bool)
    frames = sorted(frames, key=lambda frame: frame[0])
    if len(frames) < 2 or not len(frames[-1][1]):
        return recent
    stamp, last = frames[-1]
    # One cell of tolerance handles scan/TF jitter without retaining the
    # previous location after the obstacle moves out of the path.
    lo = np.maximum(0, last.min(axis=0)-1)
    hi = np.minimum(shape, last.max(axis=0)+2)
    older = np.zeros(tuple(hi-lo), dtype=bool)
    for scan_stamp, ij in frames[:-1]:
        if scan_stamp >= stamp:
            continue
        inside = ((ij >= lo) & (ij < hi)).all(axis=1)
        older[tuple((ij[inside]-lo).T)] = True
    matched = maximum_filter(older, size=3, mode="constant")[tuple((last-lo).T)]
    recent[tuple(last[matched].T)] = True
    return recent


def _ordinary_shortcuts(points, usable, origin, resolution):
    """Drop stair-step turns when the complete shortcut stays in the safe grid."""
    def clear(start, end):
        n = max(1, math.ceil(6.*math.dist(start, end)/resolution))
        ij = np.floor((np.linspace(start, end, n+1)-origin)/resolution).astype(int)
        if (ij < 0).any() or (ij >= usable.shape).any() or not usable[tuple(ij.T)].all():
            return False
        diagonal = (np.diff(ij, axis=0) != 0).all(axis=1)
        a, b = ij[:-1][diagonal], ij[1:][diagonal]
        return bool((usable[a[:, 0], b[:, 1]] & usable[b[:, 0], a[:, 1]]).all())

    short = [points[0]]
    first = 0
    while first < len(points)-1:
        last = next((j for j in range(len(points)-1, first+1, -1)
                     if clear(points[first], points[j])), first+1)
        short.append(points[last])
        first = last
    return short


def ordinary_local_detour(path, blocked_until, pose, occupied, grid, support, origin, resolution, box, roofs, ramps,
                          *, allow_start_connection=False):
    """Reconnect to the same ordinary leg, beyond the blockage if one was localized.

    Keep the new footprint inside the 2.5 m scan neighbourhood. The existing
    online velocity guard still checks free space while executing this path.
    """
    path = np.asarray(path, dtype=float)
    origin = np.asarray(origin)
    start = np.asarray(pose[:2])
    radius = 2.5-math.hypot(*box[:2])/2.-2.*resolution
    lo = np.maximum(0, np.floor((start-radius-origin)/resolution).astype(int))
    hi = np.minimum(grid.shape, 1+np.floor((start+radius-origin)/resolution).astype(int))
    index = np.floor((start-origin)/resolution).astype(int)
    if np.any(lo >= hi) or np.any(index < lo) or np.any(index >= hi) or not np.isfinite(support[tuple(index)]):
        return None
    window = tuple(slice(a, b) for a, b in zip(lo, hi))
    local_origin = origin+lo*resolution
    centers = local_origin+(np.indices(tuple(hi-lo)).transpose(1, 2, 0)+.5)*resolution
    local_support = support[window]
    floor = support[tuple(index)]
    local_free = ((np.linalg.norm(centers-start, axis=2) <= radius)
                  & (abs(local_support-floor) < .075) & (grid[window] == 0) & ~occupied[window])
    local_free &= ~ramp_layer_mask(ramps, local_support, local_origin, resolution)
    box = np.asarray(box, dtype=float)
    ordinary, geoms = _ordinary_raster(local_free, local_origin, resolution, roofs, box)
    source = tuple(index-lo)
    connector = None
    if not ordinary[source]:
        if not allow_start_connection:
            return None
        connection = _start_connection(start, pose[2], ordinary, local_free & (abs(local_support-floor) < .045),
                                       local_origin, resolution, box, geoms)
        if connection is None:
            return None
        source, reached = connection
        connector = dict(path_xy_m=[start.tolist(), reached.tolist()], fixed_start_yaw_rad=pose[2])
        start = reached
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    first = min(.16, lengths[-1]) if blocked_until is None else blocked_until+.16
    last = min(lengths[-1], 2.5)
    if first > last:
        return None
    stations = np.r_[np.arange(first, last, .18), last]
    ends = np.column_stack([np.interp(stations, lengths, path[:, i]) for i in range(2)])
    ij = np.floor((ends-local_origin)/resolution).astype(int)
    keep = np.flatnonzero(((ij >= 0) & (ij < ordinary.shape)).all(axis=1)
                          & (np.linalg.norm(ends-np.asarray(pose[:2]), axis=1) <= radius))
    keep = keep[ordinary[tuple(ij[keep].T)]]
    if not len(keep):
        return None

    start_node = np.ravel_multi_index(tuple(source), ordinary.shape)
    targets = np.ravel_multi_index(tuple(ij[keep].T), ordinary.shape)
    distance, previous = dijkstra(_ordinary_graph(ordinary, resolution), directed=False,
                                  indices=start_node, return_predecessors=True)
    cost = (distance[targets] + math.dist(start, centers[tuple(source)])
            + np.linalg.norm(centers[tuple(ij[keep].T)]-ends[keep], axis=1))
    same_cell = targets == start_node
    cost[same_cell] = np.linalg.norm(ends[keep[same_cell]]-start, axis=1)
    # Compare the full distance to the original target. Within one map
    # cell, prefer the splice that keeps moving along the original leg.
    cost += lengths[-1]-stations[keep]
    shortest = cost.min()
    if not np.isfinite(shortest):
        return None
    comparable = np.flatnonzero(cost <= shortest+resolution)
    flat_centers = centers.reshape(-1, 2)

    def alignment(candidate):
        end = ends[keep[candidate]]
        station = stations[keep[candidate]]
        ahead = np.array([np.interp(min(lengths[-1], station+.18), lengths, path[:, i]) for i in range(2)])
        node = targets[candidate]
        while node != start_node and math.dist(end, flat_centers[node]) < .12:
            node = previous[node]
        incoming = end-(start if node == start_node else flat_centers[node])
        outgoing = ahead-end
        magnitude = np.linalg.norm(incoming)*np.linalg.norm(outgoing)
        return float(incoming@outgoing/magnitude) if magnitude > 1.e-8 else 1.

    chosen = max(comparable, key=alignment)
    node = targets[chosen]
    route = []
    if node != start_node:
        while node != start_node:
            route.append(node)
            node = previous[node]
        route.append(start_node)
    station = stations[keep[chosen]]
    grid_path = flat_centers[route[::-1]].tolist()
    prefix = _compact([start.tolist(), *grid_path, ends[keep[chosen]].tolist()])
    prefix = np.asarray(_ordinary_shortcuts(prefix, ordinary, local_origin, resolution))
    remaining = _compact([*prefix, *path[lengths > station+1e-8]])
    return dict(path_xy_m=remaining.tolist(), connector=connector,
                rejoin_distance_m=float(np.linalg.norm(np.diff(prefix, axis=0), axis=1).sum()))


def _best_grid_route(ordinary, origin, resolution, cruise, xy, cells, crossings, requested, *,
                     by_distance=False, coverage=None):
    """Run one search over the grid and its directed terrain edges."""
    size = ordinary.size
    shape = ordinary.shape
    divisor = 1. if by_distance else cruise
    grid = _ordinary_graph(ordinary, resolution/divisor).tocoo()
    centers = origin+(np.array(np.unravel_index([0 if c is None else c for c in cells], shape)).T+.5)*resolution
    costs = np.linalg.norm(np.asarray(xy)-centers, axis=1)/divisor
    begin, end, weights = [], [], []

    def edge(a, b, weight):
        begin.append(a)
        end.append(b)
        weights.append(weight)

    by_cell = defaultdict(list)
    for i, (cell, cost) in enumerate(zip(cells, costs)):
        if cell is None or (requested and i == 1):
            continue  # clicks on terrain can arrive only through that terrain
        if i != 1:
            edge(size+i, cell, cost)
        if i != 0:
            edge(cell, size+i, cost)
        for j in by_cell[cell]:
            direct = math.dist(xy[i], xy[j])/divisor
            if i != 1 and j != 0:
                edge(size+i, size+j, direct)
            if j != 1:
                edge(size+j, size+i, direct)
        by_cell[cell].append(i)
    managed = {}
    for a, b, segment in crossings:
        final = segment.get("terrain_stop") or (requested and len(requested) == 2
                                                and segment.get(requested[1]+"_id") == requested[0])
        dst = size+(1 if final else b)
        key = "length_m" if by_distance else "estimated_time_s"
        prev = managed.get((size+a, dst))
        if prev is None or segment[key] < prev[key]:
            managed[size+a, dst] = segment
    for (a, b), segment in managed.items():
        edge(a, b, segment["length_m" if by_distance else "estimated_time_s"])
    graph = coo_matrix((np.r_[grid.data, grid.data, weights],
                        (np.r_[grid.row, grid.col, begin], np.r_[grid.col, grid.row, end])),
                       shape=(size+len(xy),)*2).tocsr()
    distance, previous = dijkstra(graph, directed=True, indices=size, return_predecessors=True)
    if coverage is not None:
        reachable = np.isfinite(distance[:size]).reshape(shape) & ordinary
        missing = ordinary & ~reachable
        pieces, count = label(missing)
        inaccessible = []
        if count:
            cells_by_group, sizes = np.unique(pieces.ravel(), return_counts=True)
            for group, cells_count in zip(cells_by_group, sizes):
                if group:
                    cells_xy = origin+(np.argwhere(pieces == group)+.5)*resolution
                    center = cells_xy.mean(axis=0)
                    nearest = np.argmin(np.linalg.norm(cells_xy-center, axis=1))
                    inaccessible.append({"cells": int(cells_count), "sample_xy_m": cells_xy[nearest].tolist(),
                                         "bounds_xy_m": [cells_xy.min(axis=0).tolist(), cells_xy.max(axis=0).tolist()]})
        coverage.update(ordinary_cells=int(ordinary.sum()), reachable_cells=int(reachable.sum()),
                        unreachable_components=inaccessible)
    if previous[size+1] < 0:
        return []
    trace = [size+1]
    while trace[-1] != size:
        trace.append(int(previous[trace[-1]]))
    trace.reverse()

    segments = []
    points = [xy[0]]

    def flush():
        if len(points) > 1:
            path = _compact(points)
            meters = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            segments.append(dict(kind="ordinary", length_m=meters, estimated_time_s=meters/cruise,
                                 path_xy_m=path.tolist()))

    for a, b in zip(trace, trace[1:]):
        segment = managed.get((a, b))
        if segment is not None:
            # A shared start/stage cell may have a zero-length approach.
            # Keep its stage stop/yaw contract when the endpoints differ.
            flush()
            segments.append(segment)
            points = [segment["exit_xy_m"]]
        elif b < size:
            points.append(origin+(np.asarray(divmod(b, shape[1]))+.5)*resolution)
        else:
            points.append(xy[b-size])
    flush()
    return segments


def _start_connection(start, yaw, ordinary, motion_free, origin, resolution, box, roofs=(), *, turn_pad=None):
    """Find a short, fixed-heading translation from the exact start pose.

    Separating axes check the rectangular hull against each *whole* blocked
    cell over the continuous segment. This does not snap through walls.
    """
    limit = .48
    axis = np.array([math.cos(yaw), math.sin(yaw)])
    side = np.array([-axis[1], axis[0]])
    axes = np.vstack((np.eye(2), axis, side))
    half = box[:2]/2 + .008
    radius = float(np.linalg.norm(half))
    lower = np.maximum(0, np.floor((start-limit-radius-origin)/resolution).astype(int))
    upper = np.minimum(motion_free.shape, 1+np.floor((start+limit+radius-origin)/resolution).astype(int))
    if np.any(lower >= upper):
        return None
    window = tuple(slice(a, b) for a, b in zip(lower, upper))
    obstacles = origin + (np.argwhere(~motion_free[window])+lower+.5)*resolution
    offsets = (obstacles-start)@axes.T
    extent = abs(axes@np.column_stack((axis, side)))@half + abs(axes).sum(axis=1)*resolution/2
    if np.any((abs(offsets) <= extent).all(axis=1)):
        return None
    roof_checks = []
    for _, center, forward, across, depth, width in roofs:
        if np.linalg.norm(start-center) > limit+radius+math.hypot(depth, width):
            continue
        roof_axes = np.vstack((axis, side, forward, across))
        projected = roof_axes@(center-start)
        reach = (abs(roof_axes@np.column_stack((axis, side)))@half
                 + abs(roof_axes@np.column_stack((forward, across)))@[depth+.005, width+.005])
        if np.all(abs(projected) <= reach):
            return None
        roof_checks.append((roof_axes, projected, reach))

    def intersects_roof(delta):
        for directions, offset, reach in roof_checks:
            motion = directions@delta
            moving = abs(motion) > 1.e-10
            if not np.all(abs(offset[~moving]) <= reach[~moving]):
                continue
            if not moving.any():
                return True
            low = (offset[moving]-reach[moving])/motion[moving]
            high = (offset[moving]+reach[moving])/motion[moving]
            if min(1., np.maximum(low, high).min()) >= max(0., np.minimum(low, high).max()):
                return True
        return False
    candidates = np.argwhere(ordinary[window])+lower
    targets = origin+(candidates+.5)*resolution
    delta = targets-start
    distance = np.linalg.norm(delta, axis=1)
    for k in np.argsort(distance):
        if distance[k] > limit:
            break
        # The swept body must also stay within the raster.
        if np.any(np.minimum(start, targets[k])-extent[:2] < origin-1.e-9) or np.any(
                np.maximum(start, targets[k])+extent[:2] > origin+np.asarray(motion_free.shape)*resolution+1.e-9):
            continue
        if intersects_roof(delta[k]):
            continue
        motion = axes@delta[k]
        moving = abs(motion) > 1.e-10
        if not moving.any():
            continue
        live = (abs(offsets[:, ~moving]) <= extent[~moving]).all(axis=1)
        offset = offsets[live][:, moving]
        t1, t2 = (offset-extent[moving])/motion[moving], (offset+extent[moving])/motion[moving]
        if (not np.any(np.minimum(1., np.maximum(t1, t2).min(axis=1))
                       >= np.maximum(0., np.minimum(t1, t2).max(axis=1)))
                and (turn_pad is None or turn_pad(targets[k]))):
            return tuple(candidates[k]), targets[k]
    return None


def flat_portal_exits(occupancy, support, origin, resolution, features, box, pose, *, goal=None):
    """Candidate exits for a stopped vehicle whose body is still under a level roof.

    Continue at the current heading, on the current support layer. Each
    candidate still requires local live evidence before the vehicle moves.
    """
    origin = np.asarray(origin)
    start = np.asarray(pose[:2], dtype=float)
    yaw = pose[2]
    fw = np.asarray([math.cos(yaw), math.sin(yaw)])
    left = np.asarray([-fw[1], fw[0]])
    samples = np.linspace(-1., 1., math.ceil(max(box[:2])*4./resolution) + 1)
    offsets = (samples[:, None, None]*fw*(box[0]/2.+.008) +
               samples[None, :, None]*left*(box[1]/2.+.008))
    for hole in features:
        if not hole.get("traversable") or hole.get("underpass_type") != "level" or hole.get("approach_steps"):
            continue
        center = np.asarray(hole["center_xy_m"])
        axis = np.asarray(hole["axis_xy"], dtype=float)
        side = np.array([-axis[1], axis[0]])
        along, lateral = (float((start-center)@q) for q in (axis, side))
        angle = math.remainder(yaw-math.atan2(axis[1], axis[0]), math.tau)
        fore, across = planar_half_extents(box, angle)
        depth = hole["covered_length_m"]/2.
        if abs(lateral) > .08 or abs(lateral)+across+.015 >= hole["roof_width_m"]/2.:
            continue
        if abs(along) > depth+fore+.04:
            continue
        for sign in (1, -1):
            if goal is None:
                distance = depth+fore+.20-sign*along
                end = start+distance*sign*axis
            else:
                end = np.asarray(goal, dtype=float)
                goal_axis, goal_lateral = (float((end-center)@q) for q in (axis, side))
                distance = math.dist(start, end)
                if (abs(goal_axis) > depth+.001 or abs(goal_lateral)+across+.016 > hole["roof_width_m"]/2.
                        or sign*(goal_axis-along) < -.002 or abs(goal_lateral-lateral) > .08):
                    continue
            path = np.linspace(start, end, max(3, math.ceil(distance/(resolution/2.))+1))
            ij = np.floor((path[:, None, None]+offsets-origin)/resolution).astype(int)
            if np.any(ij < 0) or np.any(ij >= occupancy.shape):
                continue
            cells = tuple(np.moveaxis(ij, -1, 0))
            heights = support[cells]
            if (np.any(occupancy[cells] != 0) or not np.isfinite(heights).all()
                    or np.ptp(heights) > .043):
                continue
            yield dict(kind="tunnel", tunnel_id=hole["id"], direction=sign,
                       direction_xy=(sign*axis).tolist(), yaw_rad=yaw,
                       entry_xy_m=start.tolist(), exit_xy_m=end.tolist(), path_xy_m=path.tolist(),
                       length_m=distance, estimated_time_s=distance/.18, resume_level_portal=True,
                       **({"terrain_stop": True} if goal is not None else {}))


def plan_tunnel_route(occupancy_xy, origin_xy, resolution, features, box_lwh, start_xy, goal_xy, *,
                      excluded=(), live_occupied_xy=None, cruise_mps=.45, tunnel_mps=.22, scan_wait_s=.75,
                      ramps=(), support_z_xy_m=None, allow_ramp_crossings=False,
                      uphill_mps=.26, downhill_mps=.20, ramp_wait_s=.60, ramp_permissions=None,
                      terrain_targets=False, sim_ramped_tunnels=(), sim_linked_tunnels=None, start_yaw=None,
                      terrain_speed=None, best_only=False, excluded_directions=(), by_distance=False,
                      tunnel_heading_offsets=None, goal_yaw=None, home_goal_polygon=None,
                      report_grid_coverage=False, perimeter_paths=None, stop_on_terrain=False,
                      central_platform=None, map_picked_goal=False):
    """Find the least-time or shortest route, and optionally report detours.

    Stage-to-stage edges are available in both directions for admitted holes.
    Ramp staging edges can be included for planning without admitting live
    execution. Unknown CAD cells, roof areas and labelled slope surfaces are
    closed to ordinary routes.
    Fresh live occupied cells can further restrict ordinary legs, but their
    absence is not free evidence and cannot reopen any blocked CAD cell.
    The live web search can omit the per-first-crossing alternative table.
    """
    ramps, features = tuple(ramps), tuple(features)
    occupancy = np.asarray(occupancy_xy)
    origin = np.asarray(origin_xy, dtype=float)
    start = np.asarray(start_xy, dtype=float)
    goal = np.asarray(goal_xy, dtype=float)
    box = np.asarray(box_lwh, dtype=float)
    if (occupancy.ndim != 2 or min(occupancy.shape) < 1 or origin.shape != (2,)
            or start.shape != (2,) or goal.shape != (2,) or box.shape != (3,)
            or not np.isfinite([*origin, *start, *goal, *box]).all() or np.any(box <= 0.)
            or not all(math.isfinite(v) and v > 0. for v in (resolution, tunnel_mps, cruise_mps))
            or not math.isfinite(scan_wait_s) or scan_wait_s < 0. or tunnel_mps > cruise_mps
            or (ramps and (not all(math.isfinite(v) and 0. < v <= cruise_mps
                                  for v in (uphill_mps, downhill_mps))
                          or not math.isfinite(ramp_wait_s) or ramp_wait_s < 0.))):
        raise ValueError("Invalid tunnel route geometry or cost model")

    excluded_ids = set(excluded)
    excluded_edges = set(excluded_directions)
    result = dict(status="no_route", segments=[], crossings=[], path_xy_m=[], candidates=[],
                  unavailable_tunnels={}, excluded_tunnels=sorted(excluded_ids),
                  ramp_crossings=[], unavailable_ramps={},
                  cost_model={"cruise_mps": cruise_mps, "tunnel_mps": tunnel_mps,
                              "scan_wait_s": scan_wait_s})
    if excluded_edges:
        result["excluded_directions"] = sorted(excluded_edges)
    cost_key = "length_m" if by_distance else "estimated_time_s"
    if by_distance:
        result["cost_model"]["objective"] = "distance_m"
    if ramps:
        support = np.asarray(support_z_xy_m, dtype=float)
        if support.shape != occupancy.shape:
            raise ValueError("CAD ramp routing requires a matching support layer grid")
        result["cost_model"].update(uphill_mps=uphill_mps, downhill_mps=downhill_mps, ramp_wait_s=ramp_wait_s)
    turn_support = (np.asarray(support_z_xy_m, dtype=float)
                    if terrain_targets and support_z_xy_m is not None else None)
    if turn_support is not None and turn_support.shape != occupancy.shape:
        raise ValueError("Tunnel staging requires a matching support layer grid")
    free = occupancy == 0
    occupied_live = np.zeros_like(free) if live_occupied_xy is None else np.asarray(live_occupied_xy, dtype=bool)
    if occupied_live.shape != free.shape:
        raise ValueError("Live obstacle grid must match the CAD grid")
    ordinary_free = free & ~occupied_live
    if ramps:
        ordinary_free &= ~ramp_layer_mask(ramps, support, origin, resolution)
    result["live_occupied_cells"] = int(np.count_nonzero(occupied_live & free))
    radius = np.linalg.norm(box[:2]) / 2.
    # Cells represent squares; additionally reserve half a diagonal for the
    # travelled segment between consecutive centres.
    ordinary, geoms = _ordinary_raster(ordinary_free, origin, resolution, features, box)
    motion_free = ordinary_free.copy() if start_yaw is not None or goal_yaw is not None else None

    shape = occupancy.shape

    def indices(points):
        return np.floor((np.asarray(points) - origin) / resolution).astype(int)

    def in_bounds(place):
        return np.all(place >= 0) and np.all(place < shape)

    def ordinary_cell(point):
        i = math.floor((point[0]-origin[0])/resolution)
        j = math.floor((point[1]-origin[1])/resolution)
        if 0 <= i < shape[0] and 0 <= j < shape[1] and ordinary[i, j]:
            return i*shape[1]+j

    cell_start, cell_goal = ordinary_cell(start), ordinary_cell(goal)
    actual_start = start
    if cell_start is None and start_yaw is not None and math.isfinite(start_yaw):
        if support_z_xy_m is not None:
            ground = np.asarray(support_z_xy_m, dtype=float)
            i, j = indices(start)
            if ground.shape != shape:
                raise ValueError("CAD start recovery requires a matching support layer grid")
            if 0 <= i < shape[0] and 0 <= j < shape[1]:
                start_motion = motion_free & np.isfinite(ground) & (abs(ground-ground[i, j]) < .045)
            else:
                start_motion = motion_free
        else:
            start_motion = motion_free
        connector = _start_connection(start, start_yaw, ordinary, start_motion, origin, resolution, box, geoms)
        if connector is not None:
            index, start = connector
            cell_start = int(np.ravel_multi_index(index, shape))
            result["start_connection_xy_m"] = [actual_start.tolist(), start.tolist()]
            result["start_connection_yaw_rad"] = start_yaw
    has_perimeter = perimeter_paths and turn_support is not None and best_only
    can_start_on_ramp = (cell_start is None and stop_on_terrain and best_only and start_yaw is not None
                         and turn_support is not None and in_bounds(indices(start)))
    if (cell_start is None and not has_perimeter and not can_start_on_ramp) or (cell_goal is None and not terrain_targets):
        result["status"] = "start_not_ordinary" if cell_start is None else "goal_not_ordinary"
        return result
    clicked = None
    if terrain_targets:
        ij = indices(goal)
        height = float(turn_support[tuple(ij)]) if turn_support is not None and in_bounds(ij) else math.nan
        clicked = clicked_terrain(dict(ramps=ramps, tunnels=features), goal, height)
        central = (central_platform is not None and turn_support is not None and in_bounds(ij)
                   and inside_polygon(goal[None, :], central_platform["polygon"])[0])
        on_deck = central and abs(height-central_platform["height"]) < .035
        if clicked is None and stop_on_terrain and cell_goal is None and math.isfinite(height):
            # The drive corridor also contains short flat links between the
            # CAD polygons. Admit these only on the linked support layer;
            # the terminal edge still checks the full oriented sweep.
            for hole in (sim_linked_tunnels or {}).values():
                link = hole["sim_link"]
                axis = np.asarray(hole["axis_xy"])
                center = np.asarray(hole["center_xy_m"])
                lo, hi = link["depths_m"]
                longitudinal = float((goal-center)@axis)*link["uphill_sign"]
                lateral = float((goal-center)@[-axis[1], axis[0]])
                if (lo <= longitudinal <= hi and abs(lateral) <= hole["roof_width_m"]/2.
                        and abs(height-np.interp(longitudinal, link["support_along_m"],
                                                link["support_height_m"])) < .045):
                    clicked = hole
                    break
        if clicked is None and cell_goal is None:
            if (goal_yaw is not None and turn_support is not None and in_bounds(ij) and math.isfinite(height)
                    and math.isfinite(goal_yaw)):
                motion = motion_free & np.isfinite(turn_support) & (abs(turn_support-height) < .045)
                turn_grid = np.where(motion, 0, 100)
                # This connector runs in reverse: the car must be able
                # to obtain the requested yaw before moving to the goal.
                # Leave room for pose error and drift during a full turn,
                # while still permitting tight pads with a live sweep.
                headings = [goal_yaw]
                if on_deck and map_picked_goal:
                    headings.extend(goal_yaw+sign*math.pi*k/12. for k in range(1, 7) for sign in (-1, 1))
                connector = None
                for reserve in (.09, .045):
                    for heading in headings:
                        connector = _start_connection(
                            goal, heading, ordinary, motion, origin, resolution, box, geoms,
                            turn_pad=lambda p: staging_turn_clear(p, box, turn_grid, turn_support, origin,
                                                                  resolution, features, extra_margin_m=reserve))
                        if connector is not None:
                            break
                    if connector is not None:
                        break
                if connector is not None:
                    index, stage = connector
                    cell_goal = int(np.ravel_multi_index(index, shape))
                    result["goal_connection_xy_m"] = [stage.tolist(), goal.tolist()]
                    result["goal_connection_yaw_rad"] = heading
                    goal = stage
            if cell_goal is None and on_deck and stop_on_terrain:
                # At the crest the complete footprint still spans the grade.
                # The ramp executor can stop here if its checked sweep fits.
                clicked = central_ramp_crest(central_platform, goal, height, box)
            if (cell_goal is None and clicked is None and central and map_picked_goal and best_only
                    and occupancy[tuple(ij)] > 0):
                # A field-map click on the central structure is a regional
                # request. Never open the structure or target a lower layer.
                deck = ordinary & (abs(turn_support-central_platform["height"]) < .035)
                cells = np.argwhere(deck)
                xy = origin+(cells+.5)*resolution
                allowed = inside_polygon(xy, central_platform["polygon"])
                distance = np.linalg.norm(xy-goal, axis=1)
                eligible = np.flatnonzero(allowed & (distance <= 2.))
                if len(eligible):
                    k = eligible[np.argmin(distance[eligible])]
                    cell_goal = int(np.ravel_multi_index(tuple(cells[k]), shape))
                    result["platform_goal"] = dict(clicked_xy_m=goal.tolist(), resolved_xy_m=xy[k].tolist())
                    goal = xy[k]
            if (cell_goal is None and home_goal_polygon is not None and turn_support is not None
                    and inside_polygon(goal[None, :], home_goal_polygon)[0]):
                cells = np.argwhere(ordinary & np.isfinite(turn_support))
                xy = origin+(cells+.5)*resolution
                allowed = inside_polygon(xy, home_goal_polygon)
                distance = np.linalg.norm(xy-goal, axis=1)
                eligible = np.flatnonzero(allowed & (distance <= 1.5))
                if len(eligible):
                    k = eligible[np.argmin(distance[eligible])]
                    cell_goal = int(np.ravel_multi_index(tuple(cells[k]), shape))
                    result["home_goal"] = dict(clicked_xy_m=goal.tolist(), resolved_xy_m=xy[k].tolist())
                    goal = xy[k]
            if cell_goal is None and clicked is None and not has_perimeter:
                result["status"] = "goal_not_ordinary"
                return result
    vertex_xy, vertex_cells = [start, goal], [cell_start, cell_goal]
    crossing_edges = []
    if has_perimeter:
        # Preserve the ordinary turn envelope everywhere except on these
        # CAD-checked, fixed-heading segments. Recheck live occupied cells
        # during every plan, and leave all roofs and ramp layers protected.
        apron = ordinary_free.copy()
        x, y = (origin[i]+(np.arange(shape[i])+.5)*resolution for i in (0, 1))
        for _, center, axis, side, depth, width in geoms:
            dx, dy = x[:, None]-center[0], y[None, :]-center[1]
            apron &= ((abs(dx*axis[0]+dy*axis[1]) > depth+resolution)
                      | (abs(dx*side[0]+dy*side[1]) > width+resolution))
        for lane, path in perimeter_paths.items():
            path = np.asarray(path)
            endpoints = [ordinary_cell(p) for p in (path[0], path[-1])]
            half = perimeter_half_extents(box, 0.)
            if None in endpoints:
                continue
            k = len(vertex_xy)
            vertex_xy.extend([path[0], path[-1]])
            vertex_cells.extend(endpoints)
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            points_on_lane = [(k, path[0], 0., 0.), (k+1, path[-1], length, 0.)]
            for node, point, yaw, check in ((0, start, start_yaw, cell_start is None),
                                           (1, goal, goal_yaw, cell_goal is None and clicked is None)):
                if check and yaw is not None and math.isfinite(yaw) and abs(math.remainder(yaw, math.pi)) <= .05:
                    if (station := perimeter_station(point, path)) is not None:
                        points_on_lane.append((node, point, station, yaw))
            for a, xy_a, sta, yaw_a in points_on_lane:
                for b, xy_b, stb, yaw_b in points_on_lane:
                    if a == b or a == 1 or b == 0 or (a == 0 and b == 1
                            and abs(math.remainder(yaw_b-yaw_a, math.tau)) > .10):
                        continue
                    subpath = perimeter_subpath(path, xy_a, xy_b, sta, stb)
                    if len(subpath) < 2 or not all(rectangular_apron_supported(
                            p, q, apron, turn_support, origin, resolution,
                            perimeter_half_extents(box, max(
                                abs(math.remainder(yaw_a, math.pi)) if i == 0 else 0.,
                                abs(math.remainder(yaw_b, math.pi)) if i == len(subpath)-2 else 0.))
                            if i in (0, len(subpath)-2) else half)
                            for i, (p, q) in enumerate(zip(subpath, subpath[1:]))):
                        continue
                    points = subpath.tolist()
                    meters = sum(math.dist(p, q) for p, q in zip(points, points[1:]))
                    yaw = yaw_b if b == 1 else yaw_a
                    heading = math.pi if math.cos(yaw) < 0. else 0.
                    crossing_edges.append((a, b, dict(
                        kind="narrow", narrow_id=lane, direction=1 if stb >= sta else -1, yaw_rad=heading,
                        entry_xy_m=points[0], exit_xy_m=points[-1], path_xy_m=points,
                        length_m=meters, estimated_time_s=meters/min(PERIMETER_SPEED_MPS, cruise_mps))))
    if cell_start is None and not can_start_on_ramp and not any(a == 0 for a, _, _ in crossing_edges):
        result["status"] = "start_not_ordinary"
        return result
    if cell_goal is None and clicked is None and not any(b == 1 for _, b, _ in crossing_edges):
        result["status"] = "goal_not_ordinary"
        return result
    staging_grid = np.where(occupied_live, 100, occupancy) if turn_support is not None else None
    for feature, center, forward, side, half_length, half_width in geoms:
        tid = feature["id"]
        if feature.get("approach_steps"):
            result["unavailable_tunnels"][tid] = "approach_step_unsupported"
            continue
        sim_grade = (feature.get("underpass_type") == "ramped" and tid in sim_ramped_tunnels
                     and feature.get("cad_geometry_pass") and feature.get("cad_ramped_support_profile_v1"))
        if feature.get("underpass_type") == "ramped" and not sim_grade:
            result["unavailable_tunnels"][tid] = "ramped_underpass_execution_unvalidated"
            continue
        linked = (sim_linked_tunnels or {}).get(tid) if terrain_targets else None
        if not feature.get("traversable") and not sim_grade and linked is None:
            result["unavailable_tunnels"][tid] = feature.get("admission_rejection") or "cad_not_admitted"
            continue
        if tid in excluded_ids:
            result["unavailable_tunnels"][tid] = "excluded"
            continue
        # Staging points allow the whole body to stop and align outside the
        # roof; the orientation-constrained crossing itself is exact.
        offsets_by_id = (tunnel_heading_offsets or {}) if linked is None and not sim_grade else {}
        if sim_grade and feature.get("cad_side_grade_profile_v1"):
            offsets_by_id = {key: value for key, value in (tunnel_heading_offsets or {}).items()
                             if isinstance(key, tuple) and key[0] == tid}
        headings = {sign: offsets_by_id.get((tid, sign), offsets_by_id.get(tid, 0.)) for sign in (-1, 1)}
        extents = {sign: planar_half_extents(box, heading) for sign, heading in headings.items()}
        nominal = max(half_length + fore + max(.155, radius - fore + 2.*resolution)
                      for fore, _ in extents.values())
        staging = []
        for sign in (-1, 1):
            if linked is None:
                # The lower approach of a ramped underpass needs enough
                # straight run-up to cross the toe under traction. Leave
                # 80 mm for the controller's staging tolerance.
                start_offset = (max(nominal, .98) if sim_grade and sign*(forward@feature["uphill_xy"]) < 0.
                                else nominal)
                points = (center + sign*offset*forward for offset in
                          np.arange(start_offset, nominal+TUNNEL_STAGE_SEARCH_M+1e-9, resolution/2.))
            else:
                spec = linked["sim_link"]
                points = (np.asarray(spec["stages_xy_m"][int(sign == spec["uphill_sign"])]),)
            for point in points:
                cell = ordinary_cell(point)
                if cell is not None:
                    # A flat staging stop can arrive before turning, so leave
                    # room for the whole turn at any accepted position.
                    if (linked is None and not sim_grade and turn_support is not None
                            and not staging_turn_clear(point, box, staging_grid, turn_support, origin,
                                                       resolution, features,
                                                       extra_margin_m=SIM_PRECISE_STAGE_TOLERANCE_M)):
                        continue
                    staging.append((point, cell))
                    break
        if len(staging) != 2:
            result["unavailable_tunnels"][tid] = "staging_not_clear"
            continue
        places = np.array([point for point, _ in staging])
        cells = [cell for _, cell in staging]
        distance = float(np.linalg.norm(places[1] - places[0]))

        path = np.linspace(*places, math.ceil(distance / (resolution/2.)) + 1)
        # Offline CAD has already certified the centreline shape. The grid
        # renewed here includes both extended landings plus the oriented body.
        fore = np.linspace(-box[0]/2., box[0]/2., math.ceil(box[0] / (resolution/2.)) + 1)
        left = np.linspace(-box[1]/2., box[1]/2., math.ceil(box[1] / (resolution/2.)) + 1)
        fitted = set()
        checked_headings = {}
        for sign, heading in headings.items():
            if heading not in checked_headings:
                fw = math.cos(heading)*forward + math.sin(heading)*side
                sw = -math.sin(heading)*forward + math.cos(heading)*side
                offsets = fore[:, None, None] * fw + left[None, :, None] * sw
                ij = indices(path[:, None, None, :] + offsets)
                checked_headings[heading] = (extents[sign][1]+.015 < half_width and in_bounds(ij)
                                              and np.all(free[ij[..., 0], ij[..., 1]]))
            if checked_headings[heading]:
                fitted.add(sign)
        if not fitted:
            result["unavailable_tunnels"][tid] = "aligned_footprint_not_clear"
            continue

        k = len(vertex_xy)
        vertex_xy.extend(places)
        vertex_cells.extend(cells)
        for a, b, sign in ((k, k+1, 1), (k+1, k, -1)):
            if sign not in fitted or (tid, sign) in excluded_edges:
                continue
            heading = headings[sign]
            inspection = half_length+extents[sign][0]+.155 if heading else nominal
            points = path if sign == 1 else path[::-1]
            vec = forward * sign
            mps = terrain_speed(linked or feature, sign) if terrain_speed else tunnel_mps
            segment = dict(kind="tunnel", tunnel_id=tid, direction=sign, direction_xy=vec.tolist(),
                           entry_xy_m=points[0].tolist(), exit_xy_m=points[-1].tolist(),
                           inspection_entry_xy_m=(center - inspection * vec).tolist(),
                           inspection_exit_xy_m=(center + nominal * vec).tolist(),
                           yaw_rad=math.remainder(math.atan2(vec[1], vec[0])+heading, math.tau),
                           path_xy_m=points.tolist(),
                           length_m=distance, estimated_time_s=distance / mps + scan_wait_s)
            if heading:
                segment["grade_side_heading_rad" if sim_grade else "heading_offset_rad"] = heading
            if sim_grade:
                segment["ramped"] = True
            if linked is not None:
                segment["linked_ramp_id"] = linked["sim_link"]["ramp_id"]
            crossing_edges.append((a, b, segment))
            if can_start_on_ramp and (sim_grade or linked is not None):
                signed_lateral = float((start-center)@side)
                resume_center = (center if linked is None else
                                 np.mean(linked["sim_link"]["stages_xy_m"], axis=0))
                lane_offset = abs(float((start-resume_center)@side))
                fore, across = planar_half_extents(box, start_yaw-segment["yaw_rad"]+heading)
                along = float((start-center)@vec)
                if (abs(along) <= half_length+fore+.04 and lane_offset <= (.10 if linked is not None else .055)
                        and abs(math.remainder(start_yaw-segment["yaw_rad"], math.tau)) <= (.065 if heading else .10)
                        and abs(signed_lateral)+across+.025 <= half_width
                        and ramp_fixed_yaw_supported((*start, start_yaw), (points[-1],), box,
                            free & ~occupied_live, turn_support, origin, resolution)):
                    meters = math.dist(start, points[-1])
                    crossing_edges.append((0, b, dict(segment, resumed_grade=True,
                        resume_yaw_rad=start_yaw, entry_xy_m=start.tolist(), inspection_entry_xy_m=None,
                        path_xy_m=[start.tolist(), points[-1].tolist()], length_m=meters,
                        estimated_time_s=meters/mps+scan_wait_s)))

    ramp_free = free & ~occupied_live
    start_surface = None
    start_crest = None
    if can_start_on_ramp:
        start_height = float(support[tuple(indices(start))]) if ramps else math.nan
        start_surface = clicked_terrain(dict(ramps=ramps, tunnels=()), start, start_height)
        if start_surface is None:
            start_crest = central_ramp_crest(central_platform, start, start_height, box)
            start_surface = start_crest
    for ramp in ramps:
        if ramp_permissions is not None and ramp["id"] not in ramp_permissions:
            result["unavailable_ramps"][ramp["id"]] = "ramp_execution_unvalidated"
            continue
        offsets = (0.,)
        if terrain_targets and (wide := ramp.get("sim_wide_lane_m")):
            lower, upper = np.asarray(ramp["lower_and_upper_centers_xy_m"])
            axis = (upper-lower)/np.linalg.norm(upper-lower)
            side = np.array([-axis[1], axis[0]])
            aimed = clicked is ramp
            preferred = float(np.clip((goal-lower)@side, -wide, wide)) if aimed else 0.
            # Preserve the clicked lane when clear, with bounded alternatives
            # if current obstacles occupy an approach or landing.
            offsets = tuple(sorted({preferred, 0., -wide, wide, -wide/2, wide/2},
                                   key=lambda q: (abs(q-preferred), abs(q), q)))
        elif stop_on_terrain and clicked is ramp:
            lower = np.asarray(ramp["lower_and_upper_centers_xy_m"][0])
            axis = np.asarray(ramp["uphill_xy"])
            preferred = float((goal-lower)@[-axis[1], axis[0]])
            offsets = (preferred, 0.)
        segments, reason = routed_ramp(ramp, box, origin, resolution, support, ramp_free,
                                       ordinary_cell, excluded_ids, allow_ramp_crossings,
                                       allow_offset_lanes=terrain_targets and not ramp.get("sim_platform"),
                                       lane_offsets=offsets)
        if reason is not None:
            result["unavailable_ramps"][ramp["id"]] = reason
            continue
        k = len(vertex_xy)
        places = [np.asarray(segment["entry_xy_m"]) for segment in segments]
        vertex_xy.extend(places)
        vertex_cells.extend(ordinary_cell(point) for point in places)
        for index, segment in enumerate(segments):
            if (ramp["id"], segment["direction"]) in excluded_edges:
                continue
            if ramp_permissions is not None and segment["direction"] not in ramp_permissions[ramp["id"]]:
                continue
            mps = (terrain_speed(ramp, segment["direction"]) if terrain_speed else
                   uphill_mps if segment["direction"] > 0 else downhill_mps)
            segment["estimated_time_s"] = segment["length_m"] / mps + ramp_wait_s
            crossing_edges.append((k+index, k+1-index, segment))
            if start_surface is ramp:
                axis = np.asarray(segment["direction_xy"])
                lane_error = float((start-segment["entry_xy_m"])@[-axis[1], axis[0]])
                if abs(lane_error) <= (.34 if start_crest is ramp else .24):
                    from .cad_sim_terrain import ramp_apron_motion_supported, terrain_axis

                    travel_yaw = segment["yaw_rad"]
                    trim = math.remainder(travel_yaw-start_yaw, math.pi)
                    # Keep the live heading whenever feasible. Otherwise
                    # consider only small turns that fit at the stopped
                    # pose, then check the remaining route at that yaw.
                    for turn in (0., trim/2., trim):
                        if abs(turn) > .56:
                            continue
                        yaw = start_yaw+turn
                        # A stop may be off the through-lane. Check the
                        # lateral link separately before commanding it.
                        merge = start-lane_error*np.array([-axis[1], axis[0]])
                        if not ramp_fixed_yaw_supported((*start, yaw), (merge, segment["exit_xy_m"]), box,
                                                        ramp_free, support, origin, resolution):
                            continue
                        if turn and not ramp_apron_motion_supported((*start, start_yaw), (0., 0., turn),
                                box, ramp_free, support, origin, resolution, tuple(map(terrain_axis, features)),
                                horizon=1.):
                            continue
                        meters = math.dist(start, segment["exit_xy_m"])
                        crossing_edges.append((0, k+1-index, dict(segment, resumed_ramp=True,
                            resumed_crest=start_crest is ramp,
                            resume_yaw_rad=yaw, entry_xy_m=start.tolist(),
                            resume_merge_xy_m=merge.tolist(), path_xy_m=[start.tolist(), merge.tolist(), segment["exit_xy_m"]],
                            length_m=abs(lane_error)+math.dist(merge, segment["exit_xy_m"]),
                            estimated_time_s=meters/mps+ramp_wait_s+abs(turn)/.32+abs(lane_error)/.12)))
                        break

    requested = None
    if clicked is not None:
        fid = clicked["id"]
        linked_ids = {row["sim_link"]["ramp_id"]: tid for tid, row in (sim_linked_tunnels or {}).items()}
        requested = ((linked_ids.get(fid, fid), "tunnel") if "covered_length_m" in clicked or fid in linked_ids
                     else (fid, "ramp"))
        result["terrain_target"] = dict(id=requested[0], kind=requested[1], clicked_xy_m=goal.tolist())
        link = (sim_linked_tunnels or {}).get(requested[0]) if requested[1] == "tunnel" else None
        if link is not None:
            result["terrain_target"]["linked_ramp_id"] = link["sim_link"]["ramp_id"]
        matching = [(a, b, s) for a, b, s in crossing_edges
                    if s.get(requested[1]+"_id") == requested[0]]
        if stop_on_terrain:
            partial = []
            for a, _, segment in matching:
                entry = np.asarray(segment["entry_xy_m"])
                end = np.asarray(segment["exit_xy_m"])
                axis = np.asarray(segment["direction_xy"])
                side = np.array([-axis[1], axis[0]])
                run = float((end-entry)@axis)
                progress = float((goal-entry)@axis)
                if not -.002 <= progress <= run+.002:
                    continue
                lateral = float((goal-end)@side)
                yaw = segment.get("resume_yaw_rad", segment["yaw_rad"])
                body_across = planar_half_extents(box, yaw-math.atan2(axis[1],axis[0]))[1]
                if requested[1] == "ramp":
                    mid = np.asarray(clicked["lower_and_upper_centers_xy_m"][0])
                    width = clicked["max_width_m"]
                else:
                    hole = link if link is not None else clicked
                    mid = np.asarray(hole["center_xy_m"])
                    width = hole["roof_width_m"]
                lateral_limit = .115 if link is not None else .08
                if (abs(float((goal-mid)@side))+body_across+.016 > width/2.
                        or (requested[1] == "tunnel" and abs(lateral) > lateral_limit)):
                    continue
                merge = segment.get("resume_merge_xy_m")
                if turn_support is None:
                    continue
                points = [goal]
                if not ramp_fixed_yaw_supported((*entry, yaw), points, box, ramp_free, turn_support, origin, resolution):
                    if merge is None or not ramp_fixed_yaw_supported(
                            (*entry, yaw), (merge, goal), box, ramp_free, turn_support, origin, resolution):
                        continue
                    points.insert(0, np.asarray(merge))
                path = [entry.tolist(), *(point.tolist() for point in points)]
                meters = sum(math.dist(p, q) for p, q in zip(path, path[1:]))
                continuation = dict(segment, terrain_stop=True, exit_xy_m=goal.tolist(),
                                    path_xy_m=path, length_m=meters)
                if merge is not None and len(points) == 1:
                    continuation.pop("resume_merge_xy_m")
                wait = ramp_wait_s if requested[1] == "ramp" else scan_wait_s
                continuation["estimated_time_s"] = (wait + meters/max(segment["length_m"], 1.e-9)
                                                    * max(0., segment["estimated_time_s"]-wait))
                partial.append((a, 1, continuation))
            if partial:
                crossing_edges.extend(partial)
                result["terrain_target"]["stop_inside"] = True
                result["terrain_target"]["heading_mode"] = "fit_terrain"
                requested = (*requested, True)  # full crossings remain available en route
            else:
                result["terrain_target"]["reason"] = "requested_pose_not_supported"
                matching = ()
        if not matching:
            result["status"] = "terrain_target_unavailable"
            return result
        vertex_cells[1] = cell_start  # virtual terminal, only via the requested edge
    if cell_start is None and not any(a == 0 for a, _, _ in crossing_edges):
        result["status"] = "start_not_ordinary"
        return result
    if best_only:
        if report_grid_coverage and requested:
            raise ValueError("Grid coverage needs an ordinary goal")
        coverage = result.setdefault("grid_coverage", {}) if report_grid_coverage else None
        segments = _best_grid_route(ordinary, origin, resolution, cruise_mps, vertex_xy, vertex_cells,
                                    crossing_edges, requested, by_distance=by_distance, coverage=coverage)
        if segments:
            first = next((s for s in segments if s["kind"] != "ordinary"), None)
            name = "detour" if first is None else f'{first[first["kind"] + "_id"]}:{first["direction"]:+d}'
            _selected_route(result, name, segments, actual_start, start, cruise_mps, requested)
        return result
    cells, sources = np.unique(vertex_cells, return_inverse=True)
    distances, predecessors = dijkstra(_ordinary_graph(ordinary, resolution), directed=False,
                                      indices=cells, return_predecessors=True)
    centers = origin + (np.array(np.unravel_index(vertex_cells, shape)).T + .5) * resolution
    endpoint_costs = np.linalg.norm(np.asarray(vertex_xy)-centers, axis=1)
    ordinary_edges = defaultdict(list)
    ordinary_by_pair = {}
    for a, xy0 in enumerate(vertex_xy):
        for b, xy1 in enumerate(vertex_xy):
            distance = distances[sources[a], vertex_cells[b]]
            if a == b or (requested and (a == 1 or b == 1)) or not math.isfinite(distance):
                continue
            meters = (math.dist(xy0, xy1) if vertex_cells[a] == vertex_cells[b]
                      else float(distance + endpoint_costs[a] + endpoint_costs[b]))
            edge = dict(kind="ordinary", vertices=(a, b), length_m=meters, estimated_time_s=meters/cruise_mps)
            ordinary_edges[a].append((b, edge))
            ordinary_by_pair[a, b] = edge

    def materialize(edge):
        if edge["kind"] != "ordinary":
            return edge
        a, b = edge["vertices"]
        xy0, xy1 = vertex_xy[a], vertex_xy[b]
        if vertex_cells[a] == vertex_cells[b]:
            path = _compact([xy0, xy1])
        else:
            route = [vertex_cells[b]]
            while route[-1] != vertex_cells[a]:
                route.append(int(predecessors[sources[a], route[-1]]))
            xy = origin + (np.array(np.unravel_index(route[::-1], shape)).T + .5) * resolution
            path = _compact(np.vstack((xy0, xy, xy1)))
        return {**{k: v for k, v in edge.items() if k != "vertices"}, "path_xy_m": path.tolist()}

    edge_from = defaultdict(list)
    for a, b, segment in crossing_edges:
        terminal = segment.get("terrain_stop") or (requested and len(requested) == 2
                                                   and segment.get(requested[1]+"_id") == requested[0])
        edge_from[a].append((1 if terminal else b, segment))

    def ordinary_edge(a, b):
        return ordinary_by_pair.get((a, b))

    def crossing_id(segment):
        return segment.get(segment["kind"]+"_id")

    def after_crossing(source, first_segment):
        """Find the best completion for the reported first crossing.

        Each other crossing goes between exactly two nodes. Reusing it would
        revisit a node and increase the cost, so the node distance suffices.
        """
        sequence = (first_segment,)
        first_id = crossing_id(first_segment)
        queue = [(first_segment[cost_key], 0, source, sequence)]
        best = {source: queue[0][0]}
        ticket = 0
        while queue:
            score, _, here, sequence = heappop(queue)
            if here == 1:
                return sequence
            if score > best[here]:
                continue
            for there, segment in ordinary_edges[here] + edge_from[here]:
                tid = crossing_id(segment)
                if there == 0 or tid == first_id:
                    continue
                cost = score + segment[cost_key]
                if cost < best.get(there, math.inf):
                    best[there] = cost
                    ticket += 1
                    heappush(queue, (cost, ticket, there, (*sequence, segment)))
        return None

    candidates = []

    def consider(name, segments):
        evidence = dict(choice=name, available=segments is not None)
        if segments is not None:
            extra = math.dist(actual_start, start)
            evidence.update(length_m=sum(s["length_m"] for s in segments)+extra,
                            estimated_time_s=sum(s["estimated_time_s"] for s in segments)+extra/cruise_mps)
            candidates.append((evidence[cost_key], name != "detour", name, list(segments)))
        result["candidates"].append(evidence)

    detour = ordinary_edge(0, 1)
    consider("detour", [detour] if detour is not None else None)
    for a, b, crossing in crossing_edges:
        approach = ordinary_edge(0, a)
        terminal = crossing.get("terrain_stop") or (requested and len(requested) == 2
                                                    and crossing.get(requested[1]+"_id") == requested[0])
        completion = after_crossing(1 if terminal else b, crossing) if approach is not None else None
        consider(f"{crossing_id(crossing)}:{crossing['direction']:+d}",
                 (approach, *completion) if completion is not None else None)
    if candidates:
        _, _, name, segments = min(candidates)
        segments = [materialize(edge) for edge in segments]
        _selected_route(result, name, segments, actual_start, start, cruise_mps, requested)
    return result


def _selected_route(result, name, segments, actual_start, start, cruise, requested):
    if "start_connection_xy_m" in result:
        # Translate at the checked yaw until the whole turn envelope fits.
        meters = math.dist(actual_start, start)
        segments.insert(0, dict(kind="ordinary", length_m=meters, estimated_time_s=meters/cruise,
                                path_xy_m=[actual_start.tolist(), start.tolist()],
                                fixed_start_yaw_rad=result["start_connection_yaw_rad"]))
    if "goal_connection_xy_m" in result:
        entry, goal = result["goal_connection_xy_m"]
        meters = math.dist(entry, goal)
        segments.append(dict(kind="ordinary", length_m=meters, estimated_time_s=meters/cruise,
                             path_xy_m=[entry, goal], fixed_goal_yaw=True,
                             goal_yaw_rad=result["goal_connection_yaw_rad"]))
    crossings = [s for s in segments if s["kind"] == "tunnel"]
    combined = []
    for segment in segments:
        part = segment["path_xy_m"]
        combined.extend(part[1:] if combined and combined[-1] == part[0] else part)
    result.update(status="selected", selected=name, segments=segments, crossings=crossings,
                  ramp_crossings=[s for s in segments if s["kind"] == "ramp"], path_xy_m=combined)
    if segments and (entry := segments[0]).get("resumed_ramp"):
        result["resumed_terrain"] = entry["ramp_id"]
    elif segments and segments[0].get("resumed_grade"):
        result["resumed_terrain"] = segments[0]["tunnel_id"]
    if requested:
        result["terrain_target"]["resolved_xy_m"] = combined[-1]
