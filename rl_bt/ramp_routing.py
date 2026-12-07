"""Route through CAD-certified ramp corridors without flattening their directions."""
import math

import numpy as np

from .semantic_nav_observation import inside_polygon


# Measured with the original CAD, wheeled chassis, and MID360/IMU closed loop.
UC_SENSOR_RAMP_DIRECTIONS = {
    "ramp_02": (1, -1), "ramp_06": (1, -1), "ramp_07": (1, -1), "ramp_10": (1,),
    "ramp_14": (1, -1), "ramp_19": (1,), "ramp_22": (1, -1), "ramp_23": (1, -1), "ramp_27": (1, -1),
}


def _raster_step_between_samples(ij, support, free):
    """Test individual grid edges along and across a surveyed footprint."""
    for axis in range(ij.ndim-1):
        before = [slice(None)] * ij.ndim
        after = before.copy()
        before[axis], after[axis] = slice(None, -1), slice(1, None)
        a, b = np.moveaxis(ij[tuple(before)], -1, 0)
        c, d = np.moveaxis(ij[tuple(after)], -1, 0)
        h0, h1 = support[a,b], support[c,d]
        diagonal = (a != c) & (b != d)
        if np.any(abs(h0-h1)[~diagonal] >= .045):
            return True
        # An oblique line can cross two grid edges between samples. Check
        # both possible sequences of edges instead of adding up their rises.
        for i, j in ((c[diagonal], b[diagonal]), (a[diagonal], d[diagonal])):
            h = support[i,j]
            if (not np.all(free[i,j]) or not np.isfinite(h).all()
                    or np.any(abs(h0[diagonal]-h) >= .045)
                    or np.any(abs(h1[diagonal]-h) >= .045)):
                return True
    return False


def ramp_layer_mask(features, support, origin, resolution):
    """Mask polygons only on their known support layer, even below overhangs."""
    blocked = np.zeros(support.shape, dtype=bool)
    for feature in features:
        polygon = np.asarray(feature["polygon_xy_m"], dtype=float)
        plane = np.asarray(feature["plane_z_ab_c"], dtype=float)
        if (polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2
                or plane.shape != (3,) or not np.isfinite(polygon).all() or not np.isfinite(plane).all()):
            raise ValueError(f"Invalid CAD ramp geometry: {feature['id']}")
        lower = np.maximum(0, np.floor((polygon.min(axis=0)-origin)/resolution).astype(int))
        upper = np.minimum(support.shape, 1+np.floor((polygon.max(axis=0)-origin)/resolution).astype(int))
        if np.any(upper <= lower):
            continue
        i, j = np.mgrid[lower[0]:upper[0], lower[1]:upper[1]]
        xy = origin+(np.column_stack((i.ravel(), j.ravel()))+.5)*resolution
        expected = xy@plane[:2]+plane[2]
        layer = support[i.ravel(), j.ravel()]
        tolerance = .035+resolution*np.linalg.norm(plane[:2])/math.sqrt(2.)
        blocked[i, j] |= (inside_polygon(xy, polygon) & (np.abs(layer-expected) <= tolerance)).reshape(i.shape)
    return blocked


def routed_ramp(feature, box, origin, resolution, support, free, ordinary_cell, excluded, allow, *,
                allow_offset_lanes=False, lane_offsets=(0.,), extra_sweep_width_m=0.):
    """Return two planning edges after rechecking approach pads and swept support."""
    if feature["id"] in excluded:
        return [], "excluded"
    rejection = feature.get("admission_rejection")
    if rejection in {"non_sentry_corner_ramp", "edge_repair_execution_unvalidated"}:
        return [], rejection
    if not (feature.get("traversable") and feature.get("footprint_corridor", {}).get("pass")
            and 3. <= feature.get("slope_deg", math.inf) < 25.):
        return [], "cad_not_admitted"
    if not allow:
        return [], "ramp_execution_unvalidated"
    directed = feature.get("directed_crossings", [])
    if len(directed) != 2 or {segment.get("direction") for segment in directed} != {1, -1}:
        return [], "directed_ramp_bundle_required"
    lower, upper = np.asarray(feature["lower_and_upper_centers_xy_m"], dtype=float)
    low_z, high_z = np.asarray(feature["lower_and_upper_centers_z_m"], dtype=float)
    axis = np.asarray(feature["uphill_xy"], dtype=float)
    norm = np.linalg.norm(axis)
    if not np.isfinite([*lower, *upper, low_z, high_z, *axis]).all() or norm <= 1e-8 or high_z <= low_z:
        raise ValueError(f"Invalid CAD ramp axis and landings: {feature['id']}")
    axis = axis / norm
    side = np.array([-axis[1], axis[0]])
    run = float((upper-lower) @ axis)
    if run <= 1e-8 or abs((upper-lower) @ side) > .002:
        raise ValueError(f"Invalid CAD ramp direction: {feature['id']}")
    rise = high_z-low_z
    grade = math.degrees(math.atan2(rise, run))
    if grade >= 25. or abs(grade-feature["slope_deg"]) > .05:
        return [], "ramp_grade_mismatch"

    stage_raw = np.asarray(feature["footprint_corridor"]["stage_centers_xy_m"], dtype=float)
    if stage_raw.shape != (2, 2) or not np.isfinite(stage_raw).all():
        raise ValueError(f"Invalid CAD ramp staging positions: {feature['id']}")
    fore = np.linspace(-box[0]/2.-.02, box[0]/2.+.02,
                       math.ceil((box[0]+.04)/(resolution/2.)) + 1)
    lateral_half = box[1]/2. + .02 + extra_sweep_width_m
    left = np.linspace(-lateral_half, lateral_half,
                       math.ceil(2*lateral_half/(resolution/2.)) + 1)
    tolerance = .035+resolution*rise/(math.sqrt(2.)*run)
    offset_support = feature.get("sim_offset_support", False)
    if offset_support:
        # These tilted UC approaches have up to 51 mm of lateral height
        # variation from the nominal centre profile. Still check the real
        # support and every raster edge for a step independently.
        tolerance = max(tolerance, .055)

    def checked_lane(offset):
        stages = []
        for sign, nominal in zip((-1, 1), stage_raw):
            # Align only on the landing with room for the ordinary planner's
            # circumscribed footprint; keep one heading on the incline.
            options = nominal+offset*side+sign*np.arange(0., .50+1e-8, resolution/2.)[:, None]*axis
            stage = next((point for point in options if ordinary_cell(point) is not None), None)
            if stage is None:
                return None, "staging_not_clear"
            stages.append(stage)
        length = math.dist(*stages)
        path = np.linspace(*stages, math.ceil(length / (resolution/2.)) + 1)
        xy = path[:, None, None, :] + fore[:, None, None]*axis + left[None, :, None]*side
        ij = np.floor((xy-origin)/resolution).astype(int)
        if np.any(ij < 0) or np.any(ij >= np.asarray(support.shape)):
            return None, "aligned_footprint_not_clear"
        cells = tuple(np.moveaxis(ij, -1, 0))
        if not np.all(free[cells]):
            return None, "aligned_footprint_not_clear"
        z = support[cells]
        expected = low_z+rise*np.clip(((path-lower)@axis)[:, None, None]+fore[None, :, None], 0., run)/run
        if not np.isfinite(z).all() or np.max(np.abs(z-expected)) > tolerance:
            return None, "support_not_on_ramp_layer"
        if offset_support:
            if _raster_step_between_samples(ij, support, free):
                return None, "discontinuous_support"
        elif np.any(np.abs(np.diff(z, axis=0)) > max(.045, 2.*tolerance-.05)):
            return None, "discontinuous_support"
        stage_indices = np.floor((np.asarray(stages)-origin)/resolution).astype(int)
        stage_z = support[tuple(stage_indices.T)]
        if not stage_z[1] > stage_z[0]:
            return None, "stage_order_not_uphill"
        return (path, length, stage_z), None

    lane, rejection, offset = None, "staging_not_clear", 0.
    for offset in lane_offsets:
        lane, rejection = checked_lane(offset)
        if lane is not None:
            break
    if lane is None and allow_offset_lanes:
        width = feature.get("max_width_m", 0.)
        for distance in np.arange(resolution/2., min(.24, width/2.-box[1]/2.-.045)+1.e-9, resolution/2.):
            for offset in (-float(distance), float(distance)):
                lane, _ = checked_lane(offset)
                if lane is not None:
                    break
            if lane is not None:
                break
    if lane is None:
        return [], rejection
    path, length, stage_z = lane
    # Recreate the edge from the checked path and use the uphill axis to
    # prevent corrupted or swapped signs in a map bundle.
    segments = []
    for sign in (1, -1):
        points = path[::sign]
        direction = sign*axis
        segments.append(dict(kind="ramp", ramp_id=feature["id"], direction=sign,
                             motion="uphill" if sign > 0 else "downhill",
                             signed_slope_deg=sign*feature["slope_deg"],
                             direction_xy=direction.tolist(), yaw_rad=math.atan2(direction[1], direction[0]),
                             entry_xy_m=points[0].tolist(), exit_xy_m=points[-1].tolist(),
                             entry_support_z_m=float(stage_z[0 if sign > 0 else 1]),
                             exit_support_z_m=float(stage_z[1 if sign > 0 else 0]),
                             path_xy_m=points.tolist(), length_m=length-run+math.hypot(run, rise),
                             admission="cad_candidate"))
        if offset:
            segments[-1]["lane_offset_m"] = offset
    return segments, None
