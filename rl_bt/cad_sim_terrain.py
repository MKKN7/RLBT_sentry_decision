"""Simulation-only corridor authorization, separate from MID360 evidence."""
import math

import numpy as np


SIM_GRADE_IDS = frozenset(('tunnel_03', 'tunnel_04'))
_UC_PLATFORM_RAMPS = frozenset(('ramp_08', 'ramp_09', 'ramp_11', 'ramp_12', 'ramp_13',
                               'ramp_14', 'ramp_15', 'ramp_16', 'ramp_17', 'ramp_18',
                               'ramp_20', 'ramp_21'))
_UC_OUTER_LANES_M = {'ramp_03': 1.50, 'ramp_05': 1.35, 'ramp_24': 1.35, 'ramp_26': 1.50}
_UC_TILTED_APPROACHES = frozenset(('ramp_03', 'ramp_26'))
_UC_CENTRAL_RAMPS = frozenset(('ramp_06', 'ramp_07', 'ramp_10', 'ramp_19', 'ramp_22', 'ramp_23'))
_LINKED_UC_SHA = "93ff0118af176f388c171b239acfdcac72c17cbe0b523350d5d916d3236fe10b"
_LINKED_UC_BOX = (.6366432905375091, .4452000000007443, .24450)
SIM_FLAT_TUNNEL_MPS = .76
SIM_RAMP_UP_MPS = .70
SIM_RAMP_DOWN_MPS = .45
SIM_PLATFORM_DOWN_MPS = .49
TUNNEL_STAGE_SEARCH_M = 1.65
SIM_PRECISE_STAGE_TOLERANCE_M = .08
_BALL_CRAWL_FLAT_ROUTES = frozenset({("ul", "tunnel_02", 1), ("uc", "tunnel_06", -1)})


def central_platform_region(meta, ramps):
    """Find the upper decks of the original UC central terrain complex."""
    if meta.get("scene") != "uc" or meta.get("mesh_sha256") != _LINKED_UC_SHA:
        return None
    from scipy.spatial import ConvexHull

    rows = [row for row in ramps if row["id"] in _UC_CENTRAL_RAMPS]
    if len(rows) != len(_UC_CENTRAL_RAMPS):
        return None
    outline = np.concatenate([row["polygon_xy_m"] for row in rows])
    levels = np.asarray([row["lower_and_upper_centers_z_m"][1] for row in rows])
    if np.ptp(levels) > .02:
        return None
    return dict(polygon=outline[ConvexHull(outline).vertices], height=float(np.median(levels)),
                ramps=tuple(rows))


def central_ramp_crest(region, point, height, box):
    """Identify a crest where the chassis may still straddle the ramp."""
    from .semantic_nav_observation import inside_polygon

    if (region is None or not math.isfinite(height) or abs(height-region["height"]) >= .035
            or not inside_polygon(np.asarray(point)[None, :], region["polygon"])[0]):
        return None
    candidates = []
    radius = np.linalg.norm(box[:2])/2.
    for ramp in region["ramps"]:
        upper = np.asarray(ramp["lower_and_upper_centers_xy_m"][1])
        axis = np.asarray(ramp["uphill_xy"])
        delta = point-upper
        along, cross = float(delta@axis), float(delta@[-axis[1], axis[0]])
        if 0. <= along <= radius and abs(cross)+box[1]/2.+.016 <= ramp["max_width_m"]/2.:
            candidates.append((math.hypot(along, cross), ramp["id"], ramp))
    return min(candidates)[2] if candidates else None


def web_ramps(scene, semantics, meta, grid, support):
    """Promote replayed UC lanes for this CAD/wheel pair in MuJoCo only."""
    from .ramp_routing import routed_ramp

    rows = semantics["ramps"]
    box = np.asarray(meta["box_lwh_m"], dtype=float)
    if (scene != "uc" or meta["mesh_sha256"] != _LINKED_UC_SHA
            or not np.allclose(box, _LINKED_UC_BOX, rtol=0., atol=1.e-6)):
        return rows
    origin = np.asarray(meta["grid_statistics"]["origin_xy_m"])
    res = meta["resolution_m"]
    free = grid == 0
    result = []
    for row in rows:
        fid = row["id"]
        if ((fid in _UC_PLATFORM_RAMPS or fid in _UC_OUTER_LANES_M) and row.get("cad_geometry_pass")
                and row.get("admission_rejection") == "edge_repair_execution_unvalidated"):
            wide = _UC_OUTER_LANES_M.get(fid, 0.)
            tilted = fid in _UC_TILTED_APPROACHES
            candidate = dict(row, traversable=True, admission_rejection=None, sim_platform=True,
                             directed_crossings=[{"direction": 1}, {"direction": -1}])
            if tilted:
                candidate["sim_offset_support"] = True
            # Check the full support sweep. On the wide ramps, add the
            # allowed lateral travel and room for small heading corrections.
            def pad(point):
                return True if staging_turn_clear(point, box, grid, support, origin, res, semantics["tunnels"]) else None

            extra = wide + (.113 if tilted else .16) if wide else 0.
            _, rejection = routed_ramp(candidate, box, origin, res, support, free, pad, (), True,
                                       extra_sweep_width_m=extra)
            if rejection is None:
                if wide:
                    candidate["sim_wide_lane_m"] = wide
                row = candidate
            else:
                row = dict(row, admission_rejection=rejection)
        result.append(row)
    return result


def sim_features(scene, semantics, *, linked=None):
    """Only features qualified for the current simulation."""
    result = {}
    for row in semantics['tunnels']:
        grade = row.get('underpass_type') == 'ramped'
        if row.get('approach_steps') or not (row.get('traversable') if not grade else (
            scene == 'uc' and row['id'] in SIM_GRADE_IDS and row.get('cad_geometry_pass')
            and row.get('cad_ramped_support_profile_v1'))):
            continue
        result[row['id']] = row
    for row in semantics['ramps']:
        if (row.get('traversable') and row.get('footprint_corridor', {}).get('pass')
                and not row.get('admission_rejection') and 3. <= row['slope_deg'] < 25.):
            result[row['id']] = row
    result.update(linked or {})
    return result


def terrain_axis(row):
    ramp = 'covered_length_m' not in row
    if ramp:
        ends = np.asarray(row['lower_and_upper_centers_xy_m'])
        axis = np.asarray(row['uphill_xy'], dtype=float)
        axis /= np.linalg.norm(axis)
        return ends.mean(0), axis, float((ends[1]-ends[0])@axis)/2, row['max_width_m']/2
    axis = np.asarray(row['axis_xy'], dtype=float)
    return np.asarray(row['center_xy_m']), axis/np.linalg.norm(axis), row['covered_length_m']/2, row['roof_width_m']/2


def corridor_speed_mps(row, direction):
    """Nominal web speed for this terrain and direction, before braking."""
    grade = corridor_grade_motion(row, direction)
    if row.get("sim_link"):
        return .64 if grade == "uphill" else .44
    if "covered_length_m" not in row:
        return SIM_RAMP_UP_MPS if direction > 0 else (
            SIM_PLATFORM_DOWN_MPS if row.get("sim_platform") else SIM_RAMP_DOWN_MPS)
    if grade is not None:
        return .62 if grade == "uphill" else .37
    return SIM_FLAT_TUNNEL_MPS


def corridor_grade_motion(row, direction):
    if row.get("sim_link"):
        uphill = direction == row["sim_link"]["uphill_sign"]
    elif "covered_length_m" not in row:
        uphill = direction > 0
    elif row.get("underpass_type") == "ramped":
        uphill = direction*np.dot(row["axis_xy"], row["uphill_xy"]) > 0
    else:
        return None
    return "uphill" if uphill else "downhill"


def ramp_landing_speed(row, direction, progress, ramp_end, finish, length):
    """Brake toward the pad without crawling while the rear is on the slope."""
    rear_clear = progress >= ramp_end + length/2 + .01
    if rear_clear:
        floor = .12
    elif row.get("sim_platform"):
        # 0.24 m/s stalled after a turn on the 20-degree deck. Keep a
        # measured traction floor through the crest and toe.
        floor = .31 if direction > 0 else .32
    else:
        floor = .26 if direction > 0 else .24
    braking_speed = math.sqrt(2*.60*max(0., finish-progress-.015))
    return min(corridor_speed_mps(row, direction), max(floor, braking_speed))


def flat_tunnel_landing_speed(remaining):
    """Spend less time in the approach to the final crawl on level support."""
    terminal = .12
    crawl_distance = .055
    available = max(0., remaining-crawl_distance)
    # Reserve the distance covered in one short command/traction response
    # delay as speed drops to terminal. Keep the 55 mm final crawl.
    decel, lag = .70, .09
    return math.sqrt((terminal+decel*lag)**2+2.*decel*available)-decel*lag


def platform_surface_matches(points, ramps, grid, support, origin, resolution):
    """Recognize the CAD top deck next to a qualified fort ramp in the web scan."""
    matches = np.zeros(len(points), dtype=bool)
    if not len(points):
        return matches
    xy = points[:, :2]
    ij = np.floor((xy-origin)/resolution).astype(int)
    ids = np.flatnonzero(np.all((ij >= 0) & (ij < grid.shape), axis=1))
    cells = tuple(ij[ids].T)
    z = support[cells]
    top_returns = ((grid[cells] == 0) & (points[ids, 2]-z >= -.025)
                   & (points[ids, 2]-z < .029))
    ids, z = ids[top_returns], z[top_returns]
    for ramp in ramps:
        _, axis, _, half_width = terrain_axis(ramp)
        upper = ramp["lower_and_upper_centers_xy_m"][1]
        delta = xy[ids]-upper
        along = delta@axis
        lateral = delta@[-axis[1], axis[0]]
        wide = ramp.get("sim_wide_lane_m")
        width = wide+.39 if wide else half_width+.08
        deck_tolerance = .055 if ramp.get("sim_offset_support") else .025
        valid = ((along >= 0.) & (along <= 1.0) & (abs(lateral) <= width)
                 & (abs(z-ramp["lower_and_upper_centers_z_m"][1]) < deck_tolerance))
        matches[ids[valid]] = True
    return matches


def staging_turn_clear(xy, box, grid, support, origin, resolution, roofs, *, extra_margin_m=0.):
    """Check the complete turn disk, including roofs missing from the drive raster."""
    radius = math.hypot(*box[:2])/2.+.012+extra_margin_m
    xy = np.asarray(xy, dtype=float)
    for row in roofs:
        center, axis, length, width = terrain_axis(row)
        dx, dy = xy-center
        along, cross = dx*axis[0]+dy*axis[1], -dx*axis[1]+dy*axis[0]
        if math.hypot(max(0., abs(along)-length), max(0., abs(cross)-width)) <= radius:
            return False
    lo = np.floor((xy-radius-origin)/resolution).astype(int)
    hi = np.floor((xy+radius-origin)/resolution).astype(int)
    if np.any(lo < 0) or np.any(hi >= grid.shape):
        return False
    a, b = np.mgrid[lo[0]:hi[0]+1, lo[1]:hi[1]+1]
    points = origin+(np.stack((a, b), axis=-1)+.5)*resolution
    mask = np.linalg.norm(points-xy, axis=-1) <= radius+resolution/math.sqrt(2.)
    floor = support[a,b]
    if not np.all(grid[a,b][mask] == 0) or not np.isfinite(floor[mask]).all():
        return False
    return bool(np.all(np.abs(np.diff(floor, axis=0)[mask[:-1]&mask[1:]]) < .045)
                and np.all(np.abs(np.diff(floor, axis=1)[mask[:,:-1]&mask[:,1:]]) < .045))


def ramp_apron_motion_supported(pose, twist, box, free, support, origin, resolution,
                                roof_bounds, *, horizon):
    """Check just the requested sweep on a ramp pad, including overhangs."""
    from .ramp_observation import ramp_drive_sweep_supported

    # Keep a small inter-sample reserve on the overhead rectangle as well.
    hx, hy = np.asarray(box[:2])/2.+.017
    radius = math.hypot(hx, hy)+horizon*math.hypot(*twist[:2])
    near = []
    for center, axis, length, width in roof_bounds:
        d = np.asarray(pose[:2])-center
        u, v = d @ axis, d @ [-axis[1], axis[0]]
        if math.hypot(max(0., abs(u)-length), max(0., abs(v)-width)) <= radius:
            near.append((center, axis, length, width))

    def clear_roofs(p):
        c, s = math.cos(p[2]), math.sin(p[2])
        for center, axis, length, width in near:
            d = np.asarray(p[:2])-center
            u, v = d @ axis, d @ [-axis[1], axis[0]]
            a = c*axis[0]+s*axis[1]
            b = s*axis[0]-c*axis[1]
            if (abs(u) <= length+hx*abs(a)+hy*abs(b)
                    and abs(v) <= width+hx*abs(b)+hy*abs(a)
                    and abs(a*u+b*v) <= hx+length*abs(a)+width*abs(b)
                    and abs(-b*u+a*v) <= hy+length*abs(b)+width*abs(a)):
                return False
        return True

    return ramp_drive_sweep_supported(pose, twist, box, free, support, origin, resolution,
                                     horizon=horizon, pose_clear=clear_roofs if near else None)


def ramp_inspection_turn_supported(xy, yaw, angular, box, edge, uphill, grid, support, origin, resolution):
    """Validate the actual rotation sweep on the upper landing of a ramp."""
    xy = np.asarray(xy, dtype=float)
    axis = np.asarray(uphill, dtype=float)
    # The next command is rechecked against new pose/scan data. Include the
    # current pose as well as angular braking past the command interval.
    yaw_samples = yaw+angular*np.linspace(0., .55, 6)
    hx, hy = np.asarray(box[:2])/2.+.008
    local = np.array([(x, y) for x in np.linspace(-hx, hx, math.ceil(4.*hx/resolution)+1)
                      for y in np.linspace(-hy, hy, math.ceil(4.*hy/resolution)+1)])
    for angle in yaw_samples:
        c, s = math.cos(angle), math.sin(angle)
        world = local @ np.array([[c,s],[-s,c]])+xy
        if ((world-np.asarray(edge))@axis).min() <= 0.:
            return False
        ij = np.floor((world-origin)/resolution).astype(int)
        if np.any(ij < 0) or np.any(ij >= grid.shape):
            return False
        cells = tuple(ij.T)
        z = support[cells]
        if (np.any(grid[cells] != 0) or not np.isfinite(z).all() or np.ptp(z) > .035):
            return False
    return True


def linked_tunnel_lanes(scene, semantics, meta, grid, support):
    """UC compound routes, validated again against the unchanged support raster.

    These are physically replayed MuJoCo lanes for the reference wheel chassis.
    They do not change the source tunnel admission, occupancy or LiDAR logic.
    """
    box = np.asarray(meta["box_lwh_m"])
    if (scene != "uc" or meta["mesh_sha256"] != _LINKED_UC_SHA
            or not np.allclose(box, _LINKED_UC_BOX, rtol=0., atol=1.e-6)):
        return {}
    origin = np.asarray(meta["grid_statistics"]["origin_xy_m"])
    res = meta["resolution_m"]
    ramps = {r["id"]: r for r in semantics["ramps"]}
    result = {}
    for hole in semantics["tunnels"]:
        rid = {"tunnel_02": "ramp_01", "tunnel_05": "ramp_28"}.get(hole["id"])
        ramp = ramps.get(rid)
        links = hole.get("connected_ramp_approaches", [])
        if (ramp is None or len(links) != 1 or links[0]["ramp_id"] != rid
                or hole.get("approach_steps") or not hole.get("centerline_floor_continuous")
                or hole["min_sampled_clearance_m"] <= box[2]+.003
                or not 3. <= ramp["slope_deg"] < 25.):
            continue
        center, axis, _, half_width = terrain_axis(hole)
        link = links[0]
        sign = link["portal_sign"]
        if sign not in (-1, 1):
            continue
        uphill = axis*sign
        side = np.array([-uphill[1], uphill[0]])
        offset = -.10
        lane_center = center+offset*side
        depths = (-1.16, 2.12)
        pads = lane_center+np.asarray(depths)[:, None]*uphill
        if not all(staging_turn_clear(p, box, grid, support, origin, res, semantics["tunnels"]) for p in pads):
            continue
        if abs(offset)+box[1]/2+.015 >= half_width:
            continue
        step = res/2
        stations = np.linspace(*depths, math.ceil((depths[1]-depths[0])/step)+1)
        fore = np.linspace(-box[0]/2-.01,box[0]/2+.01,math.ceil((box[0]+.02)/step)+1)
        # Survey between the navigation line and the original centreline
        # so a stopped, aligned robot can join the line near the toe.
        lo, hi = -box[1]/2-.015, box[1]/2+.015+abs(offset)
        lateral = np.linspace(lo, hi, math.ceil((hi-lo)/step)+1)
        sweep = (lane_center + (stations[:, None, None, None]+fore[None, :, None, None])*uphill
                 + lateral[None,None,:,None]*side)
        ij = np.floor((sweep-origin)/res).astype(int)
        if np.any(ij < 0) or np.any(ij >= grid.shape):
            continue
        cells = tuple(np.moveaxis(ij, -1, 0))
        heights = support[cells]
        if (not np.all(grid[cells] == 0) or not np.isfinite(heights).all()
                or np.any(abs(np.diff(heights, axis=0)) >= .045)
                or np.any(abs(np.diff(heights, axis=1)) >= .045)
                or np.any(abs(np.diff(heights, axis=2)) >= .045)):
            continue
        height_line = support[tuple(np.floor((lane_center+stations[:,None]*uphill-origin)/res).astype(int).T)]
        if not .16 < float(height_line[-1]-height_line[0]) < .24:
            continue
        result[hole["id"]] = {**hole, "sim_link": dict(ramp_id=rid, uphill_sign=sign, lane_offset_m=offset,
                                depths_m=depths, stages_xy_m=pads.tolist(),
                                support_along_m=stations.tolist(), support_height_m=height_line.tolist())}
    return result


def corridor_motion(features, box, pose, request, *, turn_clear=None):
    """Resolve a checked straight corridor, or leave ordinary teleop to ROS."""
    xy = np.asarray(pose[:2]); z, yaw = pose[2:]
    c, s = math.cos(yaw), math.sin(yaw)
    forward, left = np.array([c, s]), np.array([-s, c])
    is_manual = request.get('mode') == 'manual'
    if is_manual:
        x, y, _ = request['velocity']
        move = np.array([c*x-s*y, s*x+c*y])
        speed_req = np.linalg.norm(move)
        if speed_req < .025:
            return None
        candidates = features.values()
    else:
        row = features.get(request.get('id'))
        candidates = [row] if row else []
    choices = []
    for row in candidates:
        center, ax, half_run, half_width = terrain_axis(row)
        tunnel = 'covered_length_m' in row
        grade = row.get('underpass_type') == 'ramped'
        linked = row.get('sim_link')
        wide = row.get("sim_wide_lane_m")
        lane_shift = np.zeros(2)
        if linked:
            if is_manual and x <= .025:
                # Only nose-first travel has been validated on the link.
                # S at a slope foot must not request a turnaround or back in.
                continue
            link_side = linked["uphill_sign"]*np.array([-ax[1], ax[0]])
            lane_shift = linked["lane_offset_m"]*link_side
            center = center+lane_shift
        if not tunnel and (not is_manual or wide):
            fixed_side = np.array([-ax[1], ax[0]])
            lane_point = xy if is_manual else np.asarray(request['entry_xy_m'])
            lane = float((lane_point-center)@fixed_side)
            if abs(lane) > min((wide+1.e-6) if wide else .241, half_width-box[1]/2-.045):
                continue
            if wide and abs((xy-center)@fixed_side) > wide+.04:
                continue
            center = center + lane*fixed_side
            half_width -= abs(lane)
        sign = (1 if move@ax > 0 else -1) if is_manual else request['direction']
        if sign not in (-1, 1):
            continue
        axis = ax*sign
        side = np.array([-axis[1], axis[0]])
        along, cross = (xy-center)@axis, (xy-center)@side
        error = math.remainder(math.atan2(axis[1], axis[0])-yaw, math.pi if is_manual and not linked else math.tau)
        if is_manual and move@axis < .94*speed_req:
            continue
        start_reach = (1.27 if grade else max(.96, half_run+.58))
        finish = half_run+box[0]/2+.075
        if linked:
            ascending = sign == linked["uphill_sign"]
            entry, stop = linked["stages_xy_m"][::(1 if ascending else -1)]
            if not is_manual and (np.linalg.norm(np.asarray(request["entry_xy_m"])-entry) > .015
                                  or np.linalg.norm(np.asarray(request["exit_xy_m"])-stop) > .015):
                continue
            start_reach = float((center-entry)@axis)+.23
            finish = float((np.asarray(stop)-center)@axis)
            if is_manual and along >= finish-.008:
                continue
        elif not is_manual:
            # Give the planner an agreed, aligned handover pose on the exit
            # landing. A staging request beyond this band cannot drive.
            goal = np.asarray(request['exit_xy_m'], dtype=float)-center
            entry = np.asarray(request['entry_xy_m'], dtype=float)-center
            demand = float(goal@axis)
            entry_distance = -float(entry@axis)
            stage_limit = max(1.65, finish+.57)
            if tunnel and not grade:
                radius = math.hypot(*box[:2])/2.
                # Match the planner's extension for a checked ordinary
                # landing without treating the requested pose as actual.
                stage_limit = (half_run+box[0]/2.+max(.155, radius-box[0]/2.+.20)
                               +TUNNEL_STAGE_SEARCH_M)
                if not finish-.06 <= entry_distance <= stage_limit or abs(entry@side) > .035:
                    continue
                if along < -entry_distance-.13 and (turn_clear is None or not turn_clear(xy)):
                    continue
                start_reach = max(start_reach, entry_distance+.22)
            else:
                start_reach = max(start_reach, min(1.65, abs(entry_distance)+.13))
            if (not finish-.06 <= demand <= stage_limit
                    or abs(goal@side) > .035):
                continue
            # Reach the planner's actual landing, so a following ordinary leg
            # can start on the same free cell used to build the route.
            finish = max(half_run + box[0]/2 + .035, demand)
        if along < -start_reach or along > finish+(.02 if is_manual and wide else .12):
            continue
        if linked:
            expected = float(np.interp(along*sign*linked["uphill_sign"],
                                       linked["support_along_m"], linked["support_height_m"]))
        elif not tunnel:
            ends = row['lower_and_upper_centers_z_m']
            f = np.clip(((xy-center)@ax+half_run)/(2*half_run), 0., 1.)
            expected = ends[0]+(ends[1]-ends[0])*f
        elif grade:
            expected = row['center_floor_z_m']
        else:
            expected = row['center_floor_z_m']
        if abs(z-expected) > (.22 if grade else .075):
            continue
        side_extent = .5*(box[1]*abs(math.cos(error))+box[0]*abs(math.sin(error)))
        roof_limit = half_width-side_extent-.027
        lateral_limit = min(.115 if tunnel else .20, roof_limit)
        if linked:
            # Offset the commanded line, not the opening. A chassis closer
            # to the CAD centre than the line has more room on that side.
            fits = abs(cross) <= .115 and abs(cross+lane_shift@side) <= roof_limit
        else:
            fits = abs(cross) <= lateral_limit
        if (not is_manual and turn_clear is not None
                and abs(along-(np.asarray(request['entry_xy_m'])-center)@axis) <= (.12 if linked else .35)
                and abs(cross) <= .19 and along < -half_run-box[0]/2):
            if abs(error) > .14 and turn_clear(xy):
                return dict(id=row['id'], state='aligning',
                            velocity=(0., 0., float(np.clip(error*2.6, -.78, .78))), progress_m=float(along))
            if linked and not fits and abs(error) <= .14 and roof_limit > 0.:
                # The stop can be within MPPI's position tolerance yet
                # outside the offset corridor. Move across the flat staging
                # area before applying any command along the tunnel axis.
                slide = -float(np.clip(cross, -.065, .065))
                padded = slide + math.copysign(.025, slide)
                if abs(slide) > .01 and all(turn_clear(xy+side*t*padded)
                                           for t in (0., .25, .50, .75, 1.)):
                    v = side*slide
                    return dict(id=row['id'], state='aligning',
                                velocity=(float(v@forward), float(v@left), 0.), progress_m=float(along))
        heading_limit = (.16 if linked else .35 if wide else .24) if is_manual else .34
        if lateral_limit <= 0 or not fits or abs(error) > heading_limit:
            continue
        choices.append((abs(cross), abs(along), row['id'], row, axis, along, cross, error, finish, sign, half_run))
    if not choices:
        return None if is_manual else {'state':'alignment', 'velocity':(0.,0.,0.)}
    _, _, fid, row, axis, along, cross, error, finish, direction, half_run = min(choices,key=lambda x:x[:3])
    if not is_manual and along >= finish-.008:
        return {'id':fid,'state':'exited','velocity':(0.,0.,0.),'progress_m':float(along)}
    speed = corridor_speed_mps(row, direction)
    # At speed the lateral command can saturate before a narrow entrance.
    # Reserve steering authority when correcting yaw or rejoining the line.
    tracking = max(abs(error)/.14, abs(cross)/.10)
    speed *= 1.-.18*float(np.clip((tracking-.35)/.65, 0., 1.))
    if is_manual:
        speed = min(speed,speed_req)
    elif "covered_length_m" not in row:
        speed = min(speed, ramp_landing_speed(row, direction, along, half_run, finish, box[0]))
    elif linked:
        # An exit may share a shallow ramp seam. Keep enough torque to
        # finish the last centimetres, while braking toward the landing.
        speed = min(speed, max(.18, math.sqrt(2*.45*max(0., finish-along-.015))))
    elif corridor_grade_motion(row, direction) is None:
        speed = min(speed, flat_tunnel_landing_speed(finish-along))
    else:
        speed = min(speed,max(.12,1.65*(finish-along)))
    side = np.array([-axis[1], axis[0]])
    target = axis*speed - side*np.clip(cross*.75, -.10, .10)
    vx, vy = float(target@forward), float(np.clip(target@left, -.10, .10))
    wz = float(np.clip(error*2.1,-.38,.38))
    return dict(id=fid,state='driving',velocity=(vx,vy,wz),progress_m=float(along),
                grade_motion=corridor_grade_motion(row, direction), target_speed_mps=speed)


def blocks_braking_tube(box, body_xy, yaw, velocity, obstacles, *, downhill=False):
    """Project collidable scene objects into the oriented braking footprint.

    Each obstacle is its current world AABB (cx, cy, half x, half y). The
    distance is conservative for rotating props, and includes a steering pad.
    """
    speed = math.hypot(*velocity[:2]); c,s=math.cos(yaw),math.sin(yaw)
    # Reserve more stopping distance on a descent; the same swept box is
    # checked at the higher driving speed and for an approaching prop.
    horizon = .32+speed/(2*(.50 if downhill else .65))
    half = (box[0]/2+.018+abs(velocity[2])*horizon*box[1]/2,
            box[1]/2+.018+abs(velocity[2])*horizon*box[0]/2)
    extent = np.asarray(half)
    end = np.asarray(velocity[:2])*horizon
    for x,y,hx,hy in obstacles:
        dx,dy=x-body_xy[0],y-body_xy[1]
        if speed < .025 and abs(velocity[2]) > .01:
            if math.hypot(max(0., abs(dx)-hx), max(0., abs(dy)-hy)) <= math.hypot(*box[:2])/2.+.025:
                return True
            continue
        pos = np.array([c*dx+s*dy,-s*dx+c*dy])
        bounds = extent + [abs(c)*hx+abs(s)*hy, abs(s)*hx+abs(c)*hy]
        low,high=0.,1.
        for i in range(2):
            if abs(end[i]) < 1.e-9:
                if abs(pos[i]) > bounds[i]:
                    low,high=1.,0.
            else:
                a,b=sorted([(pos[i]-bounds[i])/end[i],(pos[i]+bounds[i])/end[i]])
                low,high=max(low,a),min(high,b)
        if low <= high:
            return True
    return False


def airborne_in_braking_tube(box, xyz, rotation, yaw, command, measured, aircraft, *, downhill=False):
    """Intersect a moving aircraft with the height and XY of the chassis sweep."""
    if not aircraft:
        return False
    r = np.asarray(rotation)[2]
    tilt = abs(r[0])*box[0]/2.+abs(r[1])*box[1]/2.
    bottom = xyz[2]-tilt+min(0., r[2]*box[2])-.035
    top = xyz[2]+tilt+max(0., r[2]*box[2])+.035
    for twist in (command, measured):
        speed = math.hypot(*twist[:2])
        horizon = .32+speed/(2*(.50 if downhill else .65))
        obstacles = []
        for x, y, z, hx, hy, hz, vx, vy, vz in aircraft:
            dx, dy, dz = vx*horizon, vy*horizon, vz*horizon
            if z+max(0., dz)+hz < bottom or z+min(0., dz)-hz > top:
                continue
            obstacles.append((x+dx/2., y+dy/2., hx+abs(dx)/2., hy+abs(dy)/2.))
        if obstacles and blocks_braking_tube(box, xyz[:2], yaw, twist, obstacles, downhill=downhill):
            return True
    return False


class AirborneHold:
    """Require a short continuous clearance window before restarting in simulation."""

    def __init__(self):
        self.clear_since = None
        self.held = False

    def update(self, sample_ns, intersects):
        if intersects:
            self.held = True
            self.clear_since = None
        elif self.held:
            if self.clear_since is None or sample_ns < self.clear_since:
                self.clear_since = sample_ns
            elif sample_ns-self.clear_since >= 240_000_000:
                self.held = False
                self.clear_since = None
        return self.held


def sim_ball_flat_route(scene, feature, pose, command):
    """Limit the ball exception to tested, nearly centred nose-first travel."""
    if feature is None or feature.get("underpass_type") != "level" or feature.get("sim_link"):
        return False
    ax, ay = feature["axis_xy"]
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    face = ax*c+ay*s
    progress = face*command[0]+(ay*c-ax*s)*command[1]
    dx, dy = x-feature["center_xy_m"][0], y-feature["center_xy_m"][1]
    sign = 1 if progress > 0. else -1
    return (abs(progress) > .01 and face*sign >= math.cos(.10) and abs(ax*dy-ay*dx) <= .05
            and (scene, feature["id"], sign) in _BALL_CRAWL_FLAT_ROUTES)


def protect_sim_terrain_motion(box, pose, command, measured, obstacles, balls=(), *, open_ramp=False,
                               flat_ball_route=False, downhill=False):
    """Brake for solids; creep past known rolling sim balls on qualified terrain."""
    x, y, yaw = pose
    speeds = (command, measured)
    hard = list(obstacles)
    small = []
    for bx, by, radius, vx, vy in balls:
        # Include travel during the next guard/actuator cycle. Ball contact
        # geometry stays enabled and subsequent cycles re-check its new pose.
        dx, dy = .32*vx, .32*vy
        bounds = (bx+dx/2., by+dy/2., radius+abs(dx)/2., radius+abs(dy)/2.)
        pushable = (open_ramp or flat_ball_route) and 0. < 2.*radius <= .050+1.e-7
        (small if pushable else hard).append(bounds)

    def intersects(objects):
        return any(blocks_braking_tube(box, (x, y), yaw, v, objects, downhill=downhill) for v in speeds)

    if hard and intersects(hard):
        return (0., 0., 0.), "object_blocked"
    # At a qualified flat portal pre-brake a little earlier than the
    # ordinary collision sweep so contact starts at the exercised crawl speed.
    cautious = [(x, y, hx+.13, hy+.06) for x, y, hx, hy in small] if flat_ball_route else small
    if cautious and intersects(cautious):
        # Braking is based on measured velocity as well. Cap requested
        # translation when the ball approaches; never accelerate into contact.
        cap = .18 if downhill else .22
        scale = min(1., cap/max(math.hypot(*command[:2]), 1.e-9))
        return tuple(v*scale for v in command), "rolling_ball_creep"
    return command, None


def clicked_terrain(semantics, xy, support_height, *, edge_tolerance=.00075):
    """Identify the CAD feature under a click, including rounded CAD edges."""
    from .semantic_nav_observation import inside_polygon
    xy = np.asarray(xy, dtype=float)
    for row in semantics['tunnels']:
        center,ax,run,width=terrain_axis(row)
        if (abs((xy-center)@ax) <= run+edge_tolerance
                and abs((xy-center)@[-ax[1],ax[0]]) <= width+edge_tolerance):
            return row
    if not math.isfinite(support_height):
        return None
    # The browser rounds coordinates to millimetres. Permit at most the
    # half-cell diagonal of that rounding so the drawn boundary is clickable.
    boundary = None
    for row in semantics['ramps']:
        polygon = np.asarray(row['polygon_xy_m'])
        if (np.any(xy < polygon.min(axis=0)-edge_tolerance)
                or np.any(xy > polygon.max(axis=0)+edge_tolerance)
                or abs(support_height-np.dot(row['plane_z_ab_c'],[*xy,1.])) >= .07):
            continue
        if inside_polygon(xy[None], polygon)[0]:
            return row
        edges = np.roll(polygon, -1, axis=0)-polygon
        lengths = np.einsum("ij,ij->i", edges, edges)
        fraction = np.clip(np.einsum("ij,ij->i", xy-polygon, edges)/np.maximum(lengths, 1.e-30), 0., 1.)
        nearest = float(np.linalg.norm(xy-polygon-fraction[:, None]*edges, axis=1).min())
        if nearest <= edge_tolerance and (boundary is None or nearest < boundary[0]):
            boundary = nearest, row
    return boundary[1] if boundary else None


def nearby_crossing(row, box, pose, *, turn_clear=None):
    """Restart a named crossing from its aligned approach or within it."""
    center, fixed, half_run, _ = terrain_axis(row)
    candidates = []
    for sign in (1,-1):
        axis = fixed*sign
        alignment_check = turn_clear
        if row.get("sim_link"):
            link = row["sim_link"]
            entry, stop = map(np.asarray, link["stages_xy_m"][::(1 if sign == link["uphill_sign"] else -1)])
            if np.linalg.norm(np.asarray(pose[:2])-entry) > .12:
                if abs(math.remainder(math.atan2(axis[1], axis[0])-pose[3], math.tau)) > .16:
                    continue
                alignment_check = None  # allow straight recovery, never pivot at the toe
            label = "tunnel"
        elif 'covered_length_m' in row:
            pad = half_run+box[0]/2+.155
            grade = row.get('underpass_type') == 'ramped'
            uphill = grade and axis@row['uphill_xy'] > 0.
            approach = .90 if uphill else pad
            entry, stop = center-approach*axis, center+max(pad,.66)*axis
            label = 'tunnel'
        else:
            pads = row['footprint_corridor']['stage_centers_xy_m']
            entry, stop = map(np.asarray,pads if sign==1 else pads[::-1])
            if (wide := row.get("sim_wide_lane_m")) is not None:
                side = np.array([-fixed[1], fixed[0]])
                lane = float((np.asarray(pose[:2])-center)@side)
                if abs(lane) > wide:
                    continue
                entry, stop = entry+lane*side, stop+lane*side
            label = 'ramp'
        request = dict(mode='route',id=row['id'],direction=sign,entry_xy_m=entry.tolist(),exit_xy_m=stop.tolist())
        motion = corridor_motion({row['id']:row},box,pose,request,turn_clear=alignment_check)
        if motion and motion['state'] in ('driving', 'aligning'):
            segment = dict(kind=label, **{label+'_id':row['id']}, direction=sign, direction_xy=axis.tolist(),
                        entry_xy_m=request['entry_xy_m'],exit_xy_m=request['exit_xy_m'],
                        path_xy_m=[list(pose[:2]),stop.tolist()], yaw_rad=math.atan2(axis[1],axis[0]))
            if row.get("sim_link"):
                segment["linked_ramp_id"] = link["ramp_id"]
            candidates.append((motion['state'] != 'driving',
                               abs(math.remainder(segment['yaw_rad']-pose[3], math.tau)), segment))
    return min(candidates, key=lambda item:item[:2])[2] if candidates else None
