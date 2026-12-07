"""Local collision and independent semantic observations; no online elevation grid."""
import math

import numpy as np


RAMP_SUPPORT_PROTRUSION_M = .045
_SWEEP_RESOLUTION_M = .0005


def inside_polygon(xy, polygon):
    points = np.asarray(xy)
    result = np.zeros(len(points), dtype=bool)
    if len(polygon) < 3:
        return result
    x, y = points.T
    a = np.asarray(polygon)[:, :2]
    for (x0, y0), (x1, y1) in zip(a, np.roll(a, -1, axis=0)):
        if y0 != y1:
            result ^= ((y0 > y) != (y1 > y)) & (x < (x1-x0)*(y-y0)/(y1-y0)+x0)
    return result


def scan_ranges(xy, bins=720, minimum=.15, maximum=12.):
    """Nearest finite return per bearing; missing returns remain +inf."""
    ranges = np.full(bins, np.inf, dtype=np.float32)
    if len(xy):
        distance = np.linalg.norm(xy, axis=1)
        use = (distance >= minimum) & (distance <= maximum)
        bearing = np.arctan2(xy[use, 1], xy[use, 0])
        idx = np.rint((bearing+math.pi)*bins/(2*math.pi)).astype(int) % bins
        np.minimum.at(ranges, idx, distance[use])
    return ranges


def fit_ramp_plane(points, slope_deg, minimum_span=.25, supported_axis=None, *, max_slope_deg=25.):
    """Fit observed ramp geometry. The signed gradient always points uphill."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        return None
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 18:
        return None
    centered = points-points.mean(axis=0)
    # Screen out line-like XY support using the 2×2 scatter matrix. The
    # squared singular values of centered XY are its eigenvalues; this is
    # a coverage test, so the SVD below is the only plane fit.
    xy = centered[:, :2]
    if np.linalg.eigvalsh(xy.T@xy)[0] < .15**2:
        return None
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    normal = axes[-1]
    if normal[2] < 0.:
        normal = -normal
    slope = math.degrees(math.acos(float(np.clip(normal[2], 0., 1.))))
    if not 3. <= slope < min(max_slope_deg, 25.)-.0001 or abs(slope-slope_deg) > 5.:
        return None
    direction = -normal[:2] / np.linalg.norm(normal[:2])
    if supported_axis is not None:
        axis = np.asarray(supported_axis, dtype=float)
        axis_length = np.linalg.norm(axis)
        if not np.isfinite(axis_length) or axis_length < 1e-8 or direction @ (axis/axis_length) < .80:
            return None
    longitudinal = float(np.ptp(centered[:, :2] @ direction))
    lateral = float(np.ptp(centered[:, :2] @ [-direction[1], direction[0]]))
    if longitudinal < minimum_span or lateral < .15:
        return None
    residual = np.abs(centered @ normal)
    p90 = float(np.quantile(residual, .90))
    if p90 > .025:
        return None
    return {"slope_deg": slope, "observed_uphill_xy": direction.tolist(),
            "support_returns": len(points), "support_run_m": longitudinal,
            "support_width_m": lateral, "plane_residual_p90_m": p90}


def fit_ramp(points, slope_deg, minimum_span=.25, supported_axis=None):
    """Compatibility helper for callers needing only the observed slope angle."""
    found = fit_ramp_plane(points, slope_deg, minimum_span, supported_axis)
    return None if found is None else found["slope_deg"]


def cad_support_returns(points, occupancy, support, origin, resolution):
    """Match returns to continuous CAD floor before projecting them into XY."""
    points = np.asarray(points)
    matches = np.zeros(len(points), dtype=bool)
    ids = np.flatnonzero(np.isfinite(points).all(axis=1))
    cells = (points[ids, :2]-origin)/resolution-.5
    base = np.floor(cells).astype(int)
    inside = ((base >= 0) & (base+1 < occupancy.shape)).all(axis=1)
    ids, cells, base = ids[inside], cells[inside], base[inside]
    i, j = base.T
    neighbors = (i[:, None]+[0, 1, 0, 1], j[:, None]+[0, 0, 1, 1])
    z = support[neighbors]
    continuous = ((occupancy[neighbors] == 0).all(axis=1) & np.isfinite(z).all(axis=1))
    ids, z, fraction = ids[continuous], z[continuous], (cells-base)[continuous]
    a, b, c, d = z.T
    u, v = fraction.T
    # Both component slopes are bounded even at the edges of the quad.
    rise = np.hypot(np.maximum(abs(b-a), abs(d-c)), np.maximum(abs(c-a), abs(d-b)))
    height = (1.-v)*((1.-u)*a+u*b)+v*((1.-u)*c+u*d)
    residual = points[ids, 2]-height
    matches[ids] = ((rise < resolution*np.tan(np.deg2rad(25.))) &
                    (residual >= -.024) & (residual <= .024))
    return matches


def ramp_surface_matches(points, feature, tolerance=.028, *, edge_m=.025):
    """Identify known drivable support before collapsing scan returns to XY.

    Keep the tolerance perpendicular to each CAD polygon edge, not outside
    its bounding box. At an edge only near-plane returns are explained: no
    small-protrusion allowance on the neighboring surface.
    """
    points = np.asarray(points)
    corners = np.asarray(feature["polygon_xy_m"], dtype=float)
    result = np.zeros(len(points), dtype=bool)
    if len(corners) < 3 or not len(points):
        return result
    a, b, c = feature["plane_z_ab_c"]
    xy = points[:, :2]
    low, high = corners.min(axis=0)-edge_m, corners.max(axis=0)+edge_m
    ids = np.flatnonzero(np.all((xy >= low) & (xy <= high), axis=1))
    xy = xy[ids]
    dz = points[ids, 2] - (a*xy[:, 0]+b*xy[:, 1]+c)
    on_plane = (dz > -tolerance) & (dz < tolerance)
    inside = inside_polygon(xy, corners)
    result[ids] = inside & (dz > -tolerance) & (dz < RAMP_SUPPORT_PROTRUSION_M)
    fringe = ~inside & on_plane
    if np.any(fringe):
        xy, ids = xy[fringe], ids[fringe]
        for start, end in zip(corners, np.roll(corners, -1, axis=0)):
            edge = end-start
            length_squared = edge@edge
            if length_squared > 0.:
                fraction = np.clip(((xy-start)@edge)/length_squared, 0., 1.)
                delta = xy - (start + fraction[:, None]*edge)
                result[ids] |= np.einsum("ij,ij->i", delta, delta) <= edge_m**2
    return result


def ramp_pose_state(feature, position_xyz, velocity_xy=None, *, approach_m=.65):
    """Describe the current side of a mapped ramp and the signed motion on it."""
    position = np.asarray(position_xyz, dtype=float)
    lower, upper = np.asarray(feature["lower_and_upper_centers_xy_m"], dtype=float)
    lower_z, upper_z = feature["lower_and_upper_centers_z_m"]
    axis = np.asarray(feature["uphill_xy"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    along = float((position[:2]-lower) @ axis)
    run = float((upper-lower) @ axis)
    across = float((position[:2]-lower) @ [-axis[1], axis[0]])
    a, b, c = feature["plane_z_ab_c"]
    expected_z = position[:2] @ [a, b] + c
    region, approach = "off_corridor", None
    if (abs(position[2]-expected_z) <= .08
            and inside_polygon(position[None, :2], feature["polygon_xy_m"])[0]):
        region = "on_surface"
    elif abs(across) <= feature["max_width_m"]/2:
        if -approach_m <= along <= 0. and abs(position[2]-lower_z) <= .08:
            region, approach = "lower_approach", "uphill"
        elif run <= along <= run+approach_m and abs(position[2]-upper_z) <= .08:
            region, approach = "upper_approach", "downhill"
    motion = None
    if velocity_xy is not None and region == "on_surface":
        velocity = np.asarray(velocity_xy, dtype=float)
        speed = np.linalg.norm(velocity)
        if speed >= .04:
            alignment = float((velocity @ axis)/speed)
            if abs(alignment) >= .80:
                motion = "uphill" if alignment > 0. else "downhill"
    return {"cad_uphill_xy": axis.tolist(), "position_region": region,
            "approach_direction": approach, "motion_direction": motion}


def _first_translation_hit(points, delta, extents):
    """Intersect the entire translation with the padded rectangles at the returns."""
    enter = np.full(len(points), -np.inf)
    leave = np.full(len(points), np.inf)
    for i, distance in enumerate(delta):
        edge = extents[i]
        if distance == 0.:
            leave[abs(points[:, i]) > edge] = -np.inf
            continue
        a, b = (points[:, i]-edge)/distance, (points[:, i]+edge)/distance
        enter = np.maximum(enter, np.minimum(a, b))
        leave = np.minimum(leave, np.maximum(a, b))
    hit = (leave >= np.maximum(enter, 0.)) & (enter <= 1.)
    return float(enter[hit].min()) if hit.any() else None


def _arc_offset(vx, vy, wz, t):
    angle = wz*t
    sine = math.sin(angle)
    versine = 2.*math.sin(angle*.5)**2
    return (vx*sine-vy*versine)/wz, (vx*versine+vy*sine)/wz


def collision_imminent(xy, velocity, box, horizon=.45, margin=.025):
    """Check the swept rectangle, including contacts between sampled poses."""
    if not len(xy) or not any(abs(v) > 1.e-4 for v in velocity):
        return False
    points = np.asarray(xy, dtype=float).reshape(-1, 2)
    vx, vy, wz = velocity
    extent = np.asarray(box[:2])*.5+margin
    if abs(wz) <= 1.e-5:
        return _first_translation_hit(points, (vx*horizon, vy*horizon), extent) is not None

    speed = math.hypot(vx, vy)
    corner_radius = math.hypot(*extent)
    in_reach = np.einsum("ij,ij->i", points, points) <= (corner_radius+speed*horizon)**2
    points = points[in_reach]
    if not len(points):
        return False
    edge_speed = speed+abs(wz)*corner_radius
    # Any point on the padded body moves at most edge_speed*dt. If a
    # return is outside the midpoint box even after that expansion, the
    # entire interval is clear. Refine only ambiguous intervals and
    # conservatively retain a sub-millimetre unresolved contact.
    pending = [(0., horizon, points)]
    while pending:
        start, end, nearby = pending.pop()
        mid = (start+end)*.5
        angle = wz*mid
        c, s = math.cos(angle), math.sin(angle)
        px, py = _arc_offset(vx, vy, wz, mid)
        dx, dy = nearby[:, 0]-px, nearby[:, 1]-py
        clearance = np.maximum(abs(c*dx+s*dy)-extent[0],
                               abs(-s*dx+c*dy)-extent[1])
        if np.any(clearance <= 0.):
            return True
        bound = edge_speed*(end-start)*.5
        possible = clearance <= bound
        if possible.any():
            if bound <= _SWEEP_RESOLUTION_M:
                return True
            nearby = nearby[possible]
            pending.append((mid, end, nearby))
            pending.append((start, mid, nearby))
    return False


def motion_clusters(points, *, cell=.075):
    """Separate compact live returns in the odometry plane for association."""
    from scipy.ndimage import binary_dilation, label

    xy = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(xy) < 8:
        return []
    origin = xy.min(axis=0)
    ij = np.floor((xy-origin)/cell).astype(int)
    shape = ij.max(axis=0)+1
    if np.any(shape > 100):
        return []
    occupied = np.zeros(shape, bool)
    occupied[tuple(ij.T)] = True
    groups, count = label(binary_dilation(occupied), structure=np.ones((3,3)))
    ids = groups[tuple(ij.T)]
    clusters = []
    for i in range(1, count+1):
        selected = ids == i
        samples = xy[selected]
        if len(samples) < 8 or len(np.unique(ij[selected], axis=0)) < 3:
            continue
        lo, hi = samples.min(axis=0), samples.max(axis=0)
        if not .12 <= np.linalg.norm(hi-lo) <= 1.05:
            continue
        clusters.append(((lo+hi)/2., samples))
    return clusters


def moving_return_tracks(frames, *, include_unclassified=False):
    """Estimate XY velocity from compatible clusters in distinct stamped scans."""
    if len(frames) < 3:
        return []
    now, latest = frames[-1]
    tracks = []
    for center, points in latest:
        history = [(0., center)]
        for stamp, clusters in reversed(list(frames)[:-1]):
            dt = (now-stamp)*1e-9
            prior_t, prior = history[-1]
            gap = dt-prior_t
            if gap > .29:
                break
            if gap < .03 or not clusters:
                continue
            distances = [np.linalg.norm(anchor-prior) for anchor, _ in clusters]
            index = int(np.argmin(distances))
            if distances[index] > .055+1.25*gap:
                continue
            history.append((dt, clusters[index][0]))
        if len(history) < 3 or history[-1][0] < .17:
            continue
        t = np.array([row[0] for row in history])
        xy = np.stack([row[1] for row in history])
        # Estimate from the recent part of the track so deceleration or
        # reversal isn't averaged with its entire previous traversal.
        recent = t <= max(.32, t[2])
        velocity = (t[recent] @ (xy[0]-xy[recent]))/(t[recent]@t[recent])
        speed = np.linalg.norm(velocity)
        observed_motion = np.max(np.linalg.norm(xy[0]-xy[recent], axis=1))
        reliable_motion = (.12 <= speed <= 1.30 and observed_motion >= .045
                           and np.linalg.norm(xy[0]-xy[recent]-t[recent, None]*velocity, axis=1).max() <= .068)
        if not reliable_motion:
            if not include_unclassified:
                continue
            # The body is supported by repeated scans even if velocity has
            # just become unobservable. Keep a padded, stationary envelope.
            velocity = np.zeros(2)
        # Use measured face extrema in several directions. The preview
        # pads this surface estimate; it does not infer actor identities.
        axes = np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.],[1.,1.],[-1.,1.],[-1.,-1.],[1.,-1.]])
        tracks.append((points[np.argmax(points@axes.T, axis=0)], velocity))
    return tracks


def moving_crossing_scale(tracks, twist, box, age, *, reaction=.35, deceleration=.65):
    """Check moving returns over the time needed to react and brake.

    An already tight side gap must not hold a translation that preserves it.
    Compare the uncertainty buffer to a stopped chassis at the same future
    time; the smaller physical clearance requirement still applies outright.
    """
    if not tracks or not 0. <= age <= .28 or not any(twist):
        return 1.
    points = np.vstack([p for p, _ in tracks])
    velocities = np.vstack([np.repeat([v], len(p), axis=0) for p, v in tracks])
    vx, vy, wz = twist
    reach_speed = math.hypot(vx, vy)+.5*math.hypot(*box[:2])*abs(wz)
    horizon = reaction+max(.45, reach_speed/deceleration)
    times = np.linspace(0., horizon, max(17, math.ceil(horizon/.04)+1))
    t = (age+times)[:, None, None]
    # Include continued motion and a bounded stop. Keeping a second,
    # growing obstacle at the old scan location invents occupied space
    # well after the mover has left it.
    stopping_t = np.minimum(t, .30)
    observed = np.concatenate((points+t*velocities, points+(stopping_t-stopping_t**2/.60)*velocities), axis=1)
    extent = np.asarray(box[:2])/2.
    stopped_axes = abs(observed)-extent
    stopped = np.max(stopped_axes, axis=-1)
    margin = .052+.045*(age+times)
    for scale in (1., .84, .67, .50, .34, .20):
        # A candidate travels at the requested speed during reaction, then
        # brakes. Integrating duration keeps rotating and lateral commands
        # in the same body twist instead of comparing different paths.
        stop_time = max(.12, reach_speed*scale/deceleration)
        after = np.clip(times-reaction, 0., stop_time)
        drive_time = scale*(np.minimum(times, reaction)+after-.5*after**2/stop_time)
        angle = wz*drive_time
        c, s = np.cos(angle), np.sin(angle)
        if abs(wz) > 1.e-5:
            dx, dy = (vx*s-vy*(1.-c))/wz, (vx*(1.-c)+vy*s)/wz
        else:
            dx, dy = vx*drive_time, vy*drive_time
        x, y = (observed-np.column_stack((dx,dy))[:,None,:]).transpose(2,0,1)
        axes = np.stack((abs(c[:,None]*x+s[:,None]*y)-extent[0],
                         abs(-s[:,None]*x+c[:,None]*y)-extent[1]), axis=-1)
        space = axes.max(axis=-1)
        held_side = np.any((axes > .012) & (axes >= stopped_axes-.002), axis=-1)
        moving_or_worse_margin = (space < margin[:, None]) & (space < stopped-.002) & ~held_side
        # The padded envelope must not veto movement away from it. Actual
        # overlap, including the newest measured near-field hits, is kept.
        if np.all(space > .012) and not np.any(moving_or_worse_margin):
            return scale
    return 0.


def collision_speed_scale(xy, velocity, box, horizon, margin):
    """Bound a twist by its predicted contact distance, preserving direction.

    For translation, intersect the complete segment against every point's
    rectangle rather than checking intermittent poses. A point in the extra
    margin does not prohibit sliding parallel to it or moving away from it.
    Actual overlap still stops motion. Turning uses the bounded arc sweep.
    """
    points = np.asarray(xy, dtype=float).reshape(-1, 2)
    if not len(points) or not any(abs(v) > 1.e-4 for v in velocity):
        return 1.
    extents = np.asarray(box[:2], dtype=float)*.5
    if abs(velocity[2]) > 1.e-5:
        if not collision_imminent(points, velocity, box, horizon, margin):
            return 1.
        if np.any((abs(points) <= extents+margin).all(axis=1)):
            return 0.
        lo, hi = 0., 1.
        for _ in range(9):
            middle = (lo+hi)/2.
            scaled = tuple(middle*v for v in velocity)
            if collision_imminent(points, scaled, box, horizon, margin):
                hi = middle
            else:
                lo = middle
        return lo
    delta = np.asarray(velocity[:2])*horizon
    if np.any((abs(points) <= extents).all(axis=1)):
        return 0.
    # A fixed separating axis guarantees the whole straight motion slides
    # beside or leaves this point, even if the inflated box touches it.
    separated = ((abs(points) > extents) & (points*delta <= 0.)).any(axis=1)
    at = _first_translation_hit(points[~separated], delta, extents+margin)
    return 1. if at is None else max(0., .98*at)


def observed_speed_limit(radius, box, *, deceleration, latency):
    """Maximum translation whose stopping distance fits the nearfield disk."""
    distance = max(0., radius - math.hypot(*box[:2])/2 - .12)
    return 2*distance/(math.sqrt(latency**2+2*distance/deceleration)+latency)


def chassis_range_mask(points_xy, center_xy, radius):
    """A horizontal disk centred on the chassis, independent of the LiDAR mount."""
    delta = np.asarray(points_xy, dtype=float)-np.asarray(center_xy, dtype=float)
    return np.sum(delta*delta, axis=-1) <= radius*radius


def _roof_frame(position, yaw, feature):
    """Express the body pose in the roof's plane and orientation."""
    angle = math.atan2(feature["axis_xy"][1], feature["axis_xy"][0])
    ct, st = math.cos(angle), math.sin(angle)
    dx = position[0]-feature["center_xy_m"][0]
    dy = position[1]-feature["center_xy_m"][1]
    return ct*dx+st*dy, -st*dx+ct*dy, yaw-angle


def _roof_projection_limits(c, s, a, b, length, width):
    c, s = abs(c), abs(s)
    return (length+a*c+b*s, width+a*s+b*c,
            a+length*c+width*s, b+length*s+width*c)


def tunnel_body_overlaps(position, yaw, feature, box, margin=.008):
    """Overlap between the chassis rectangle and the roof in the CAD plane."""
    x, y, heading = _roof_frame(position, yaw, feature)
    c, s = math.cos(heading), math.sin(heading)
    limits = _roof_projection_limits(c, s, box[0]/2+margin, box[1]/2+margin,
                                     feature["covered_length_m"]/2, feature["roof_width_m"]/2)
    return all(abs(d) <= limit for d, limit in zip((x, y, c*x+s*y, -s*x+c*y), limits))


def _roof_translation_overlaps(x, y, c, s, vx, vy, limits, horizon):
    """Find a common overlap time on all four separating axes."""
    first, last = 0., horizon
    for d, v, limit in zip((x, y, c*x+s*y, -s*x+c*y),
                           (c*vx-s*vy, s*vx+c*vy, vx, vy), limits):
        if v == 0.:
            if abs(d) > limit:
                return False
        else:
            p, q = (-limit-d)/v, (limit-d)/v
            first, last = max(first, min(p, q)), min(last, max(p, q))
            if first > last:
                return False
    return True


def _roof_arc_overlaps(x, y, heading, vx, vy, wz, a, b, length, width, horizon, edge_speed):
    c0, s0 = math.cos(heading), math.sin(heading)
    intervals = [(0., horizon)]
    while intervals:
        start, end = intervals.pop()
        mid = (start+end)*.5
        dx, dy = _arc_offset(vx, vy, wz, mid)
        px, py = x+c0*dx-s0*dy, y+s0*dx+c0*dy
        angle = heading+wz*mid
        c, s = math.cos(angle), math.sin(angle)
        gaps = (abs(d)-limit for d, limit in zip((px, py, c*px+s*py, -s*px+c*py),
                    _roof_projection_limits(c, s, a, b, length, width)))
        gap = max(gaps)
        bound = edge_speed*(end-start)*.5
        # A separating axis at the midpoint remains valid throughout the
        # interval if the body cannot move far enough to close its gap.
        if gap > bound:
            continue
        if gap <= 0. or bound <= _SWEEP_RESOLUTION_M:
            return True
        intervals.extend(((mid, end), (start, mid)))
    return False


def predicted_tunnel_overlaps(position, yaw, velocity, features, box, horizon=.45):
    """Which CAD roof regions touch the continuous padded chassis sweep?"""
    vx, vy, wz = velocity
    a, b = box[0]/2+.008, box[1]/2+.008
    radius = math.hypot(a, b)
    speed = math.hypot(vx, vy)
    reach = radius+speed*horizon
    edge_speed = speed+abs(wz)*radius
    conflicts = set()
    for feature in features:
        length, width = feature["covered_length_m"]/2, feature["roof_width_m"]/2
        cx, cy = feature["center_xy_m"]
        if math.hypot(position[0]-cx, position[1]-cy) > reach+math.hypot(length, width):
            continue
        x, y, heading = _roof_frame(position, yaw, feature)
        if wz == 0.:
            c, s = math.cos(heading), math.sin(heading)
            hit = _roof_translation_overlaps(x, y, c, s, vx, vy,
                _roof_projection_limits(c, s, a, b, length, width), horizon)
        else:
            hit = _roof_arc_overlaps(x, y, heading, vx, vy, wz, a, b, length, width, horizon, edge_speed)
        if hit:
            conflicts.add(feature["id"])
    return conflicts


def tunnel_evidence(origin, points, collision_mask, feature, box):
    """Report observed axis coverage separately from obstruction and CAD admission."""
    center = np.asarray(feature["center_xy_m"])
    axis = np.asarray(feature["axis_xy"])
    side = np.array([-axis[1], axis[0]])
    length = feature["covered_length_m"]
    half_width = box[1]/2+.03
    q = points[:, :2]-center
    along, lateral = q @ axis, q @ side
    blocked = (np.abs(along) <= length/2) & (np.abs(lateral) <= half_width) & collision_mask
    hits = int(np.count_nonzero(blocked))
    if hits >= 3:
        return {"state": "blocked", "occupied_returns": hits, "axis_coverage_bins": 0}
    eye_y = (origin[:2]-center) @ side
    eye_x = (origin[:2]-center) @ axis
    if abs(eye_x) <= length/2 or abs(eye_y) > feature["roof_width_m"]:
        return {"state": "unconfirmed", "occupied_returns": hits, "axis_coverage_bins": 0}
    direction = -np.sign(eye_x)
    entry, exit_ = -direction*length/2, direction*length/2
    beyond = direction*(along-exit_) >= .08
    if not np.any(beyond):
        return {"state": "unconfirmed", "occupied_returns": hits, "axis_coverage_bins": 0}
    # Actual return endpoints beyond the second portal are required.
    dx = along[beyond]-eye_x
    entries, exits = (entry-eye_x)/dx, (exit_-eye_x)/dx
    y_at_entry = eye_y+entries*(lateral[beyond]-eye_y)
    y_at_exit = eye_y+exits*(lateral[beyond]-eye_y)
    z_at_entry = origin[2]+entries*(points[beyond, 2]-origin[2])
    z_at_exit = origin[2]+exits*(points[beyond, 2]-origin[2])
    floors = feature.get("portal_floor_z_m")
    if not floors or any(z is None for z in floors):
        return {"state": "unconfirmed", "occupied_returns": hits, "axis_coverage_bins": 0}
    ds = length+ .44  # portal centres used by offline extractor
    f0 = floors[0]+(entry/ds+.5)*(floors[1]-floors[0])
    f1 = floors[0]+(exit_/ds+.5)*(floors[1]-floors[0])
    seen = ((np.abs(y_at_entry) < half_width) & (np.abs(y_at_exit) < half_width)
            & (z_at_entry-f0 > .045) & (z_at_exit-f1 > .045)
            & (z_at_entry-f0 < box[2]) & (z_at_exit-f1 < box[2]))
    lanes = np.digitize(y_at_exit[seen], [-half_width/3, half_width/3])
    coverage = len(np.unique(lanes))
    return {"state": "axis_returns_observed" if coverage == 3 else "unconfirmed",
            "occupied_returns": hits, "axis_coverage_bins": coverage}


def known_overhead_returns(points_map, point_dz, features, box_height):
    """Match isolated, near-top returns to an observed and prequalified CAD roof.

    A cluster within the vehicle's height band is kept even if it is close to
    the expected overhead surface. Lack of roof observations never clears a hit.
    Only returns surrounding a measured roof patch can be attributed to it.
    """
    matched = np.zeros(len(points_map), dtype=bool)
    if not len(points_map):
        return matched
    for feature in features:
        sweep_passed = feature.get("contact_aligned_reference_sweep", {}).get("sampled_reference_pass")
        if not feature.get("traversable") or not (feature.get("collision_certified") or sweep_passed):
            continue
        if feature.get("min_sampled_clearance_m", 0.) < box_height+.009:
            continue
        # This matcher uses a horizontal CAD underside, not a terrain height map.
        roof = feature.get("ceiling_z_m")
        floor = feature.get("center_floor_z_m")
        flat = feature.get("max_sampled_centerline_slope_deg", 99.) < 2.
        if roof is None and floor is not None and flat:
            roof = floor+feature["min_sampled_clearance_m"]
        if roof is None:
            continue
        area = inside_polygon(points_map[:, :2], feature["polygon_xy_m"])
        delta = points_map[:, 2]-roof
        high = area & (np.abs(delta) <= .026) & (point_dz > box_height+.007)
        local = points_map[high, :2]
        if len(local) < 5 or np.ptp(local, axis=0).max() < .10:
            continue
        low_ids = np.flatnonzero(area & (abs(delta) <= .025) &
                                 (point_dz >= box_height-.017) & (point_dz <= box_height+.004))
        if not len(low_ids):
            continue
        low_xy = points_map[low_ids, :2]
        for start in range(0, len(low_ids), 128):
            sl = slice(start, start+128)
            near = low_xy[sl, None]
            distinct = (np.square(near-low_xy[None, :]).sum(axis=2) <= .053**2).sum(axis=1) >= 3
            roof_near = (np.square(near-local[None, :]).sum(axis=2) <= .09**2).any(axis=1)
            matched[low_ids[sl]] |= roof_near & ~distinct
    return matched


def measured_clearing_ranges(xy, dz, sensor_dz, marked, low, high, *, margin=.025):
    """Clear only a return's ray segment inside the collision-height slice."""
    free = np.full(len(marked), -np.inf)
    if low < sensor_dz < high and len(xy):
        distance = np.linalg.norm(xy, axis=1)
        valid = (distance >= .15) & (distance <= 12.)
        xy, dz, distance = xy[valid], dz[valid], distance[valid]
        scale = np.ones(len(distance))
        below, above = dz < low, dz > high
        scale[below] = (low-sensor_dz)/(dz[below]-sensor_dz)
        scale[above] = (high-sensor_dz)/(dz[above]-sensor_dz)
        angle = np.arctan2(xy[:, 1], xy[:, 0])
        bins = np.rint((angle+math.pi)*len(marked)/math.tau).astype(int) % len(marked)
        np.maximum.at(free, bins, np.minimum(distance*scale-margin, 4.49))
        # A closer same-bearing obstacle is never ray-cleared through.
        free = np.minimum(free, marked-margin)
    free[free < .15] = np.inf
    return free


def low_tunnel_hits(points, collision_mask, feature, box_width):
    """Keep intrusion evidence below the matching tolerance of the CAD roof."""
    axis = np.asarray(feature["axis_xy"])
    q = points[:, :2]-feature["center_xy_m"]
    side = np.array([-axis[1], axis[0]])
    width = min(feature["roof_width_m"]/2-.04, box_width/2+.035)
    ceiling = feature.get("ceiling_z_m",
                          feature["center_floor_z_m"]+feature["min_sampled_clearance_m"])
    return (collision_mask & (np.abs(q@axis) <= feature["covered_length_m"]/2+.035)
            & (np.abs(q@side) <= width) & (points[:, 2] < ceiling-.037))
