"""Shared UL/UC MID360 evidence for a CAD-admitted tunnel.

The grid is fixed in the tunnel frame. Each motion query selects its own sweep.
No cell is initialized free from CAD. Coordinates supplied by the caller must
all be in one stable frame (e.g. a tunnel fixed in odom at entry).
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .tunnel_aperture import TunnelAperture, cad_height_prior_for_tunnel
from .tunnel_scan import midpoint_votes


_CAD_FLOOR_MATCH_M = .006
_CAD_FLOOR_POSE_LIMIT_M = .012
_LOW_PATCH_M = .02
_BELOW_GRID_PATCH_M = (.008, .008, .004)
_BELOW_GRID_WITNESS_AGE_NS = 350_000_000
_BELOW_GRID_RETURN_MARGIN_M = .028
_ROOF_PATCH_XY_M = .012
_ROOF_PATCH_Z_M = .006
# Full patch width plus the portal registration displacement allowed between scans.
_ROOF_RECHECK_AXIAL_MARGIN_M = .035
_ROOF_BODY_MARGIN_M = .002
_ROOF_BODY_EDGE_PAD_M = .070
_ISOLATED_ROOF_EDGE_AGE_NS = 350_000_000
_BALANCED_MIN_FREE_FRACTION = .40
_BALANCED_MIN_GROUP_FRACTION = .25
_BALANCED_CLEARANCE_CAP_M = .12
ROLLING_BALL_CRAWL_MPS = .22
_BALL_FRAME_AGE_NS = 550_000_000
_BALL_SHELL_TOL_M = .016
_BALL_RETRACK_AGE_NS = 2_000_000_000
_BALL_TRACK_SHELL_TOL_M = .022
_LOW_GRID_RAY_RADII_M = np.array([.008, .008, .006])
_LOW_DIRECT_WITNESS_GAP_NS = 480_000_000
_LOW_DIRECT_WITNESS_AGE_NS = 750_000_000
_BALL_RADIUS_M = .025
_BALL_TOP_DIRECTIONS = np.column_stack((np.cos(np.arange(8)*math.pi/8.),
                                        np.sin(np.arange(8)*math.pi/8.)))


def broad_ball_height_band(points):
    """Recognize a top face too wide for the cap of a floor-tangent sphere."""
    top = points[(points[:, 2] >= .046) & (points[:, 2] <= .056)]
    if len(top) < 5:
        return False
    # Span along multiple directions is insensitive to the vehicle heading
    # or a rotated box. The limit includes room for deskew and range error.
    return np.max(np.ptp(top[:, :2]@_BALL_TOP_DIRECTIONS.T, axis=0)) > .040


def contradictory_ball_shape(points, center):
    """A clear flat cap or taller object overrides ball classification for this scan."""
    dx = points[:, :2]-center[:2]
    near = np.max(abs(dx), axis=1) <= .065
    q = points[near]
    if np.any(q[:, 2] > .073):
        return True
    # A real sphere can have a few high, widely separated noise returns.
    # Only flag a flat cap here when the spread survives a narrow height
    # slice and several distinct points; keep the stricter initial fit.
    for height in (.046, .049, .052):
        cap = q[(q[:, 2] >= height-.0025) & (q[:, 2] <= height+.0025)]
        if len(cap) >= 6 and np.max(np.ptp(cap[:, :2]@_BALL_TOP_DIRECTIONS.T, axis=0)) > .046:
            return True
    return False


def _low_endpoint_witness(eyes, ends, near_m):
    """Test for measured ray prefixes that actually cross a recorded endpoint."""
    delta = ends-eyes
    distance = np.linalg.norm(delta, axis=1)
    alive = distance > max(.14, near_m+.030)
    eyes, delta, distance = eyes[alive], delta[alive], distance[alive]
    ray = delta/_LOW_GRID_RAY_RADII_M
    length_sq = np.einsum("ij,ij->i", ray, ray)

    def through(point):
        # Use the same metric for range-aligned and sideways views. The
        # ray has to continue beyond the patch to a real return.
        q = (point-eyes)/_LOW_GRID_RAY_RADII_M
        t = np.einsum("ij,ij->i", q, ray)/length_sq
        s = t*distance
        residual = q-t[:, None]*ray
        return bool(((s >= near_m) & (s < distance-.030)
                     & (np.einsum("ij,ij->i", residual, residual) < 1.)).any())

    return through


def _record_low_witness(witnesses, key, stamp, through, point):
    prev, count = witnesses.get(key, (-1, 0))
    if count >= 2 and 0 <= stamp-prev <= _LOW_DIRECT_WITNESS_AGE_NS:
        return True
    if stamp > prev and through(point):
        count = count+1 if 0 < stamp-prev <= _LOW_DIRECT_WITNESS_GAP_NS else 1
        witnesses[key] = (stamp, count)
        return count >= 2
    return False


def _matches_vertical_post(q, center, least_squares):
    """Check whether the side returns keep one horizontal radius at all heights."""
    side = q[q[:, 2] < .047]
    if len(side) < 10 or np.ptp(side[:, 2]) < .020:
        return False
    xy = side[:, :2]

    def error(c):
        return np.linalg.norm(xy-c, axis=1)-_BALL_RADIUS_M

    def jacobian(c):
        delta = c-xy
        return delta/np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.e-12)

    column = least_squares(error, center[:2], jac=jacobian, loss="soft_l1", f_scale=.005, max_nfev=12)
    cylinder_rms = np.sqrt(np.mean(np.square(np.minimum(abs(column.fun), .018))))
    ball_error = abs(np.linalg.norm(side-center, axis=1)-_BALL_RADIUS_M)
    ball_rms = np.sqrt(np.mean(np.square(np.minimum(ball_error, .018))))
    return bool(cylinder_rms < .0034 and cylinder_rms <= 1.40*ball_rms)


def measured_rolling_ball(frames, *, dense_scan=False):
    """Fit a compact, floor-tangent 50 mm sphere to distinct raw scans."""
    from scipy.optimize import least_squares

    frame_count = 1 if dense_scan else 3
    point_count = 13 if dense_scan else 20
    if len(frames) < frame_count:
        return None
    points = np.concatenate(frames)
    if len(points) < point_count:
        return None
    # 5 cm overlap prevents the returned hemisphere from being split at a
    # coarse grid boundary. Prefer the cluster with most actual returns.
    cells, votes = np.unique(np.floor(points[:, :2]/.05).astype(int), axis=0, return_counts=True)
    for cell in cells[np.argsort(-votes)[:5]]:
        xy = (cell+.5)*.05
        pieces = [p[np.max(abs(p[:, :2]-xy), axis=1) <= .065] for p in frames]
        q = np.concatenate(pieces)
        if (sum(len(p) >= 3 for p in pieces) < frame_count or len(q) < point_count
                or np.max(np.ptp(q[:, :2], axis=0)) > .075
                or np.ptp(q[:, 2]) < .020 or np.max(q[:, 2]) < .035
                # From the slanted portal view a flat-topped 50 mm cuboid
                # can have a low sphere residual. Its dominant top band is
                # higher than the returned surface of a round target.
                or (not dense_scan and (np.median(q[:, 2]) > .040 or np.quantile(q[:, 2], .90) > .052))):
            continue
        mid = np.median(q[:, :2], axis=0)
        q = q.copy()
        q[:, :2] -= mid
        radius = _BALL_RADIUS_M
        def residual(center):
            return np.linalg.norm(q-center, axis=1)-radius

        def jacobian(center):
            delta = center-q
            return delta/np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.e-12)

        fit = least_squares(residual, [0., 0., radius], jac=jacobian, bounds=([-0.040, -0.040, .018],
                            [.040, .040, .033]), loss="soft_l1", f_scale=.005, max_nfev=20)
        error = abs(fit.fun)
        spans = np.ptp(q, axis=0)
        planar_error = np.linalg.svd(q-q.mean(axis=0), compute_uv=False)[-1]/math.sqrt(len(q))
        fit_error = float(np.sqrt(np.mean(np.square(error))))
        if (min(spans[:2]) >= .014 and max(spans[:2]) >= .030
                and np.quantile(error, .80) <= .0085 and np.quantile(error, .97) <= _BALL_SHELL_TOL_M
                and planar_error >= max(.0028, fit_error*1.10)
                # A numerical fit piled up against its upper bound can
                # explain a cuboid edge but is not a floor-tangent sphere.
                and fit.x[2] <= radius+(.005 if dense_scan else .006)
                and not broad_ball_height_band(q)
                and not _matches_vertical_post(q, fit.x, least_squares)):
            center = fit.x.copy()
            center[:2] += mid
            return center
    return None


def planar_half_extents(box, yaw_error_rad):
    """Projection of a rectangular footprint on and across the route axis."""
    c, s = abs(math.cos(yaw_error_rad)), abs(math.sin(yaw_error_rad))
    length, width = box[:2]
    return .5*(length*c+width*s), .5*(width*c+length*s)


@dataclass(frozen=True)
class TunnelEvidenceConfig:
    radius_m: float = 2.50
    resolution_m: float = .05
    horizon_m: float = .30
    lateral_margin_m: float = .025
    lateral_hit_margin_m: float = .005
    clearance_beyond_roof_m: float = .055
    exit_observation_margin_m: float = .13
    observation_pad_m: float = .95
    floor_tolerance_m: float = .024
    passable_bump_height_m: float = .045
    above_box_m: float = .004
    ray_endpoint_margin_m: float = .018
    near_sensor_m: float = .10
    max_age_s: float = .65
    hit_log_odds: float = .95
    free_log_odds: float = -.42
    log_odds_limit: float = 2.2
    occupied_log_odds: float = .60
    clear_log_odds: float = -.60
    min_free_frames: int = 2
    min_free_fraction: float = .45
    min_group_free_fraction: float = .20
    lower_band_fraction: float = .60

    def __post_init__(self):
        positive = (self.radius_m, self.resolution_m, self.horizon_m, self.max_age_s,
                    self.hit_log_odds, self.log_odds_limit, self.occupied_log_odds,
                    self.exit_observation_margin_m, self.observation_pad_m)
        nonnegative = (self.lateral_margin_m, self.lateral_hit_margin_m, self.clearance_beyond_roof_m,
                       self.floor_tolerance_m, self.passable_bump_height_m, self.above_box_m,
                       self.ray_endpoint_margin_m, self.near_sensor_m)
        if (not all(math.isfinite(v) and v > 0 for v in positive)
                or not all(math.isfinite(v) and v >= 0 for v in nonnegative)
                or not self.free_log_odds < 0 or not self.clear_log_odds < 0
                or self.clear_log_odds < -self.log_odds_limit
                or self.occupied_log_odds > self.log_odds_limit or self.min_free_frames < 1
                or not 0 < self.min_group_free_fraction <= self.min_free_fraction <= 1
                or self.lateral_hit_margin_m > self.lateral_margin_m
                or not 0. < self.lower_band_fraction < 1.):
            raise ValueError("Invalid tunnel evidence configuration")


class TunnelOccupancy:
    def __init__(self, feature, box, config=None, *, aperture_error_budget=None, sweep_heading_rad=0.,
                 aperture_diagnostics=True, precise_roof_recheck=False, observed_ball_crawl=False,
                 ball_landing_support=None):
        self.config = config or TunnelEvidenceConfig()
        self.center = np.asarray(feature["center_xy_m"], dtype=float)
        self.axis = np.asarray(feature["axis_xy"], dtype=float)
        self.box = np.asarray(box, dtype=float)
        self.half_cover = float(feature["covered_length_m"]) / 2.
        self.half_width = float(feature["roof_width_m"])/2.
        self.side_sweep = bool(sweep_heading_rad)
        self.precise_roof_recheck = precise_roof_recheck
        self.observed_ball_crawl = observed_ball_crawl and feature.get("underpass_type") == "level"
        self.ball_landing_support = ball_landing_support
        self.floor_z = float(feature["center_floor_z_m"])
        # Diagnostic band only. At millimetre-scale clearance the registered
        # endpoints cannot determine if the underside is clear of the body.
        roof_z = feature.get("center_roof_underside_z_m", feature.get("ceiling_z_m"))
        if roof_z is None and feature.get("max_sampled_centerline_slope_deg", math.inf) < 2.:
            clearance = feature.get("min_sampled_clearance_m")
            roof_z = self.floor_z+clearance if clearance is not None else None
        self.roof_z_local = float(roof_z)-self.floor_z if roof_z is not None else None
        self.min_headroom = float(feature.get("min_sampled_clearance_m", math.inf))-self.box[2]
        self.level_height_prior = cad_height_prior_for_tunnel(feature)
        self.side = np.array([-self.axis[1], self.axis[0]])
        if (not feature.get("traversable") or not np.isfinite(np.r_[self.center, self.axis, self.box,
                 self.floor_z, self.half_cover, self.half_width]).all() or min(self.box) <= 0
                or not math.isclose(float(self.axis @ self.axis), 1., abs_tol=1e-5)
                or self.half_cover <= 0 or self.half_width <= 0
                or self.config.floor_tolerance_m >= self.box[2]):
            raise ValueError("Tunnel grid requires a valid CAD-admitted corridor")
        # Keep observing beyond the nose position at which the rear clears.
        # Ending the observation grid at that exact position would stop the
        # braking guard short of the exit condition even with perfect scans.
        self.path_end = self.half_cover + self.config.observation_pad_m
        self.collision_top = self.box[2] + self.config.above_box_m
        self.lo = np.array([-self.path_end, -self.half_width, self.config.floor_tolerance_m])
        # Keep a band above the surveyed roof for registered endpoints.
        # Older CAD bundles can lack a roof value; use a fixed sensor ROI.
        grid_top = max(.50, (self.roof_z_local or 0.)+.04)
        self.hi = np.array([self.path_end, self.half_width, grid_top])
        self.floor_profile = None
        profile = feature.get("cad_support_profile_v1")
        if profile is not None:
            z = np.asarray(profile["z_local_m"], dtype=float)
            origin = np.asarray(profile["origin_local_xy_m"], dtype=float)
            step = float(profile["sample_step_m"])
            if (origin.shape != (2,) or not np.isfinite(origin).all() or z.ndim != 2 or min(z.shape) < 2
                    or not .005 <= step <= .02 or np.isinf(z).any() or np.any(np.abs(z[np.isfinite(z)]) > .066)):
                raise ValueError("Invalid local CAD tunnel support profile")
            self.floor_profile = (origin, step, z)
        cell_counts = np.ceil((self.hi-self.lo)/self.config.resolution_m).astype(int)
        self.step = (self.hi-self.lo)/cell_counts
        if self.roof_z_local is not None:
            # Retain identical cell boundaries below the ceiling while
            # avoiding rasterization of irrelevant rays far above the opening.
            cell_counts[2] = max(2, min(cell_counts[2],
                math.ceil((self.roof_z_local+.065-self.lo[2])/self.step[2])))
            self.hi[2] = self.lo[2]+self.step[2]*cell_counts[2]
        self.shape = tuple(cell_counts)
        self.x_left = self.lo[0] + np.arange(self.shape[0])*self.step[0]
        self.x_right = self.x_left + self.step[0]
        self.y_edges = np.linspace(self.lo[1], self.hi[1], self.shape[1]+1)
        self.z_edges = np.linspace(self.lo[2], self.hi[2], self.shape[2]+1)
        cad_floor_z = self._cad_floor_heights(
            np.column_stack((np.linspace(-self.half_cover, self.half_cover, 3), np.zeros((3, 2)))))
        self.aperture = (TunnelAperture(2*self.half_cover, feature["roof_width_m"], self.roof_z_local,
                                        self.config.radius_m, self.config.ray_endpoint_margin_m,
                                        self.config.near_sensor_m, error_budget=aperture_error_budget,
                                        cad_sampled_height=cad_height_prior_for_tunnel(feature),
                                        cad_floor_z_by_section=cad_floor_z)
                         if aperture_diagnostics and self.roof_z_local is not None and
                         .16 <= self.roof_z_local <= .50 else None)
        self.reset()

    def reset(self):
        self.log_odds = np.zeros(self.shape, np.float32)
        self.free_frames = np.zeros(self.shape, np.uint16)
        self.last_seen_ns = np.full(self.shape, -1, np.int64)
        self.unresolved_hits = np.zeros(self.shape, bool)
        self.hit_y_min = np.full(self.shape, np.inf)
        self.hit_y_max = np.full(self.shape, -np.inf)
        self.roof_edge_only = np.zeros(self.shape, bool)
        self.roof_edge_last_hit_ns = np.full(self.shape, -1, np.int64)
        self.unresolved_non_roof_hits = np.zeros(self.shape, bool)
        self.previous_solid_hits = np.zeros(self.shape, bool)
        self.repeated_solid_hits = np.zeros(self.shape, bool)
        self.solid_sample_ns = None
        # Nominal grid rays cannot clear this layer. Store the actual low
        # patches separately so only direct later observations can clear them.
        self.unresolved_below_grid_hits = np.zeros(self.shape[:2], bool)
        self.hard_below_grid_hits = self.unresolved_below_grid_hits.copy()
        self.below_grid_patches = {}
        self.below_grid_cleared_patches = 0
        self.roof_repeat_frames = np.zeros(self.shape, np.uint8)
        self.roof_last_hit_ns = np.full(self.shape, -1, np.int64)
        self.recent_roof_patches = {}
        self.confirmed_roof_patches = {}
        self.pending_roof_patches = {}
        self.last_sample_ns = None
        self.current_hits = np.empty((0, 3))
        self.current_hit_mask = np.empty(0, dtype=bool)
        self.portal_rays = None
        self.cad_floor_hits_rejected = 0
        self.low_ground_candidate_hits = 0
        self.headroom_conflict_hits = 0
        self.roof_body_above_hits = 0
        self.roof_body_restored_hits = 0
        self.low_patches = {}
        self.low_patch_direct_rechecks = {}
        self.ball_frames = deque()
        self.ball_center = None
        self.ball_sample_ns = None
        self.ball_contradiction_ns = None
        self.ball_last_fit_ns = None
        self.ball_dense_centers = deque(maxlen=5)
        self.ball_previous_centers = ()
        self.ball_retired = {"grid": 0, "below": 0}
        self.low_grid_hits_xyz = {}
        self.hard_below_hits_xyz = {}
        self.non_ball_grid_hits = np.zeros(self.shape, dtype=bool)
        self.low_recheck_ns = {}
        if self.aperture is not None:
            self.aperture.reset()

    def coordinates(self, xyz):
        """Tunnel-axis XY and height above the aligned nominal centre floor."""
        xyz = np.asarray(xyz, dtype=float)
        delta = xyz[..., :2] - self.center
        return np.stack((delta @ self.axis, delta @ self.side, xyz[..., 2] - self.floor_z), axis=-1)

    def _indices(self, xyz):
        # Round-off can put an in-grid endpoint at shape; boundaries are handled
        # by the caller's continuous-coordinate test before indexing.
        ids = np.clip(np.floor((xyz-self.lo)/self.step).astype(int), 0, np.asarray(self.shape)-1)
        return tuple(ids.T)

    def _inside(self, xyz):
        return ((xyz >= self.lo) & (xyz < self.hi)).all(axis=-1)

    def _cad_floor_heights(self, local_xyz):
        """Interpolate the CAD floor where all four corners are verified."""
        heights = np.full(len(local_xyz), np.nan)
        if self.floor_profile is None:
            return heights
        origin, step, floor = self.floor_profile
        xy = (local_xyz[:, :2]-origin)/step
        valid = ((xy >= 0.) & (xy < np.asarray(floor.shape)-1)).all(axis=1)
        xy_in = xy[valid]
        i, j = np.floor(xy_in).astype(int).T
        wx, wy = (xy_in-np.column_stack((i, j))).T
        # NaN means CAD did not verify this region. Any unsupported corner
        # makes the whole tile ineligible, including at its boundary.
        z = ((1.-wx)*((1.-wy)*floor[i, j] + wy*floor[i, j+1])
             + wx*((1.-wy)*floor[i+1, j] + wy*floor[i+1, j+1]))
        heights[valid] = z
        return heights

    def _cad_pose_aligned(self, vehicle):
        return abs(vehicle[2]-self._cad_floor_heights(vehicle[None])[0]) <= _CAD_FLOOR_POSE_LIMIT_M

    def side_sweep_roof_heights(self, vehicle_xyz, returns_xyz, firing_bases_xyz, body_heights, vertical_heights):
        """Use CAD support-normal height on locally planar transverse grades.

        Keep the firing-time chassis reference as a second bound. This is an
        endpoint check for the isolated side fixture, never a ray transform.
        """
        heights = np.minimum(body_heights, vertical_heights)
        if self.level_height_prior is None or self.floor_profile is None:
            return heights
        vehicle = self.coordinates(vehicle_xyz)
        if not self._cad_pose_aligned(vehicle):
            return heights
        baseline = self._cad_floor_heights(vehicle+np.array([[0, 0, 0], [.03, 0, 0], [0, .03, 0]]))
        slope = (baseline[1:]-baseline[0])/.03
        if not np.isfinite(slope).all() or abs(slope[0]) > .010 or not .007 <= abs(slope[1]) <= .035:
            return heights
        p, base = self.coordinates(returns_xyz), self.coordinates(firing_bases_xyz)
        support = self._cad_floor_heights(p)
        firing_support = self._cad_floor_heights(base)
        delta = p[:, :2]-base[:, :2]
        plane_rise = delta@slope
        credible = ((abs(support-firing_support-plane_rise) <= .003)
                    & (abs(base[:, 2]-firing_support) <= _CAD_FLOOR_POSE_LIMIT_M))
        normal_height = (vertical_heights-plane_rise)/math.sqrt(1.+float(slope@slope))
        return np.where(credible, np.minimum(body_heights, normal_height), heights)

    def _body_roof_hits(self, points, vehicle, heights):
        """Cross-check only the known level underpass near its roof band."""
        above = np.zeros(len(points), dtype=bool)
        intruding = above.copy()
        if (self.level_height_prior is None or self.floor_profile is None or self.roof_z_local is None
                or abs(vehicle[1]) > .07 or not self._cad_pose_aligned(vehicle)):
            return above, intruding, above.copy()
        # Separate the CAD floor's measured local tilt from actual rises
        # toward the roof. Carry any upward departure as extra body height.
        ground = self._cad_floor_heights(vehicle+np.array([[0, 0, 0], [.03, 0, 0], [0, .03, 0]]))
        if not np.isfinite(ground).all():
            return above, intruding, above.copy()
        slope = (ground[1:]-ground[0])/.03
        if np.linalg.norm(slope) > .04:
            return above, intruding, above.copy()
        support = self._cad_floor_heights(points)
        rise = support-ground[0]-(points[:, :2]-vehicle[:2])@slope
        # AMCL may shift the measured leading edge of the roof. The wider
        # lookup only applies to points above the body in the original ray;
        # it neither widens the free grid nor clears uncertain points.
        roof = ((abs(points[:, 0]) <= self.half_cover+_ROOF_BODY_EDGE_PAD_M) & (abs(points[:, 1]) < self.half_width)
                & (abs(points[:, 2]-self.roof_z_local) <= .032) & (abs(rise) <= .008)
                & np.isfinite(heights))
        body_height = heights-np.maximum(rise, 0.)
        above = roof & (body_height > self.box[2]+_ROOF_BODY_MARGIN_M)
        intruding = roof & (abs(points[:, 0]) <= self.half_cover+.035) & (body_height <= self.box[2])
        edge_ambiguous = (roof & (abs(points[:, 0]) > self.half_cover+.025)
                          & (body_height > self.box[2]) & ~above)
        return above, intruding, edge_ambiguous

    def _portal_through_rays(self, vehicle, eye, endpoints):
        """Report actual rays through the CAD opening, separately from voxel clearance."""
        if self.floor_profile is None or self.roof_z_local is None:
            return None
        cfg = self.config
        out = {}
        for sign in (1, -1):
            crosses = (sign*eye[:, 0] < -self.half_cover) & (sign*endpoints[:, 0] > -self.half_cover)
            first, rays = eye[crosses], endpoints[crosses]-eye[crosses]
            ray_length = np.linalg.norm(rays, axis=1)
            stations = sign*np.array([-self.half_cover, 0., self.half_cover])
            t = (stations-first[:, :1])/rays[:, :1]
            points = first[:, None, :]+t[:, :, None]*rays[:, None, :]
            floor = self._cad_floor_heights(points.reshape(-1, 3)).reshape(-1, 3)
            height = points[:, :, 2]-floor
            along_ray = t*ray_length[:, None]
            valid = ((along_ray >= cfg.near_sensor_m)
                     & (along_ray < ray_length[:, None]-cfg.ray_endpoint_margin_m)
                     & (np.square(points[:, :, :2]-vehicle[:2]).sum(axis=2) <= cfg.radius_m**2)
                     & (abs(points[:, :, 1]) < self.half_width)
                     & (height > _CAD_FLOOR_MATCH_M) & (points[:, :, 2] < self.roof_z_local))
            upper = cfg.passable_bump_height_m
            # Diagnostics per section allow a useful low return in a partial
            # ray without treating the rest of the tunnel as observed. Require
            # a valid entrance before counting witnesses farther into the roof.
            valid = np.logical_and.accumulate(valid, axis=1)
            low_at = valid & (height <= upper)
            complete = valid[:, -1]
            low = int(low_at.all(axis=1).sum())
            above = int((complete & (height > upper).all(axis=1)).sum())
            out[sign] = {"low_band": low, "above_low_band": above,
                         "mixed_height": int(complete.sum())-low-above,
                         "low_band_by_section": low_at.sum(axis=0).tolist(),
                         "all_by_section": valid.sum(axis=0).tolist()}
        return out

    def _ground_classes(self, points, vehicle):
        """Classify trusted CAD floor and low terrain in tunnel-local coordinates."""
        ground = self._cad_floor_heights(points)
        if not self._cad_pose_aligned(vehicle):
            ground[:] = np.nan
        height = points[:, 2]-ground
        floor = abs(height) <= _CAD_FLOOR_MATCH_M
        limit = self.config.passable_bump_height_m
        # Keep the exact limit inclusive for obstruction, including float32
        # ROS/replay coordinates that round down at the mathematical boundary.
        low = (height > _CAD_FLOOR_MATCH_M) & (height < limit-1e-7)
        under_roof = abs(points[:, 0]) <= self.half_cover+self.box[0]+self.config.lateral_margin_m
        headroom = (np.minimum(self.min_headroom, self.roof_z_local-ground-self.box[2])
                    if self.roof_z_local is not None else self.min_headroom)
        conflict = low & under_roof & ((height >= headroom-self.config.above_box_m)
                                       | (self.roof_z_local is None and not np.isfinite(self.min_headroom)))
        hard = (height >= limit-1e-7) & ~floor if limit > 0. else np.zeros(len(points), bool)
        return ground, floor, low, conflict, hard

    def _ball_floor_heights(self, points):
        heights = self._cad_floor_heights(points)
        if self.ball_landing_support is None:
            return heights
        # The tunnel fit table ends earlier than the landing; use the surveyed
        # CAD grid just outside it, only in an open continuous floor patch.
        missing = ~np.isfinite(heights) & (abs(points[:, 0]) > self.half_cover+.30)
        if not missing.any():
            return heights
        free, floor, origin, res = self.ball_landing_support
        xy = points[missing, :1]*self.axis+points[missing, 1:2]*self.side+self.center
        ij = np.floor((xy-origin)/res).astype(int)
        safe = ((ij >= 1) & (ij+1 < free.shape)).all(axis=1)
        rows = ij[safe]
        cells = rows[:, None, :]+np.indices((3, 3)).reshape(2, -1).T-1
        idx = tuple(np.moveaxis(cells, -1, 0))
        z = floor[idx]
        valid = free[idx].all(axis=1) & (np.ptp(z, axis=1) < .022) & (abs(z[:, 4]-self.floor_z) < .045)
        heights[np.flatnonzero(missing)[np.flatnonzero(safe)[valid]]] = z[valid, 4]-self.floor_z
        return heights

    def _observed_ball(self, endpoints, use, vehicle, stamp_ns):
        """Classify endpoints without granting free rays or waiving other hits."""
        matched = np.zeros(len(endpoints), dtype=bool)
        if not self.observed_ball_crawl or not self._cad_pose_aligned(vehicle):
            return matched
        while self.ball_frames and stamp_ns-self.ball_frames[0][0] > _BALL_FRAME_AGE_NS:
            self.ball_frames.popleft()
        local = ((abs(endpoints[:, 0]) < self.path_end+.12) & (abs(endpoints[:, 1]) < self.half_width)
                 & (endpoints[:, 2] > -.060) & (endpoints[:, 2] < .15))
        ids = np.flatnonzero(use & local)
        ground = self._ball_floor_heights(endpoints[ids])
        normalized = endpoints[ids].copy()
        normalized[:, 2] -= ground
        small = (normalized[:, 2] > .008) & (normalized[:, 2] <= .073)
        self.ball_frames.append((stamp_ns, normalized[small]))
        if stamp_ns-(self.ball_last_fit_ns or 0) >= 190_000_000 and small.any():
            self.ball_last_fit_ns = stamp_ns
            fit = measured_rolling_ball([pts for _, pts in self.ball_frames])
            if fit is not None:
                self.ball_center = fit
                self.ball_sample_ns = stamp_ns
                self.ball_previous_centers = ()
        # A fitted rolling object can traverse multiple 50 mm cells inside
        # one accumulation window. Fit the dense frames independently and
        # require a consistent trajectory before reclassifying its trail.
        if self.ball_center is not None and np.count_nonzero(small) >= 13:
            if (dense := measured_rolling_ball([normalized[small]], dense_scan=True)) is not None:
                self.ball_dense_centers.append((stamp_ns, dense))
                centers = [(t, p) for t, p in self.ball_dense_centers if stamp_ns-t <= 400_000_000]
                if len(centers) >= 3:
                    (t0, p0), (t2, p2) = centers[0], centers[-1]
                    span = (t2-t0)*1.e-9
                    pace = float(np.linalg.norm(p2[:2]-p0[:2]))/span
                    if (.10 <= pace <= 1.2 and all(
                            np.linalg.norm(p[:2]-p0[:2]-(p2[:2]-p0[:2])*((t-t0)/(t2-t0))) <= .016
                            for t, p in centers[1:-1])):
                        self.ball_center = dense
                        self.ball_sample_ns = stamp_ns
                        self.ball_previous_centers = tuple(p for _, p in centers[:-1])
        center = self.ball_center
        if center is None:
            return matched
        radial = np.linalg.norm(normalized-center, axis=1)
        ball = (small & (abs(radial-.025) <= _BALL_SHELL_TOL_M)
                & (abs(normalized[:, 0]-center[0]) <= .043)
                & (abs(normalized[:, 1]-center[1]) <= .043))
        if contradictory_ball_shape(normalized, center):
            self.ball_contradiction_ns = stamp_ns
            return matched
        # When the next accepted scan sees the sphere, renew the track;
        # a temporarily opaque view or self-occlusion does not confirm it.
        if np.count_nonzero(ball) >= 3 and stamp_ns-self.ball_sample_ns <= _BALL_RETRACK_AGE_NS:
            self.ball_sample_ns = stamp_ns
        if stamp_ns-self.ball_sample_ns > _BALL_FRAME_AGE_NS:
            return matched
        if ball.any():
            ball |= (small & (abs(radial-.025) <= _BALL_TRACK_SHELL_TOL_M)
                     & (np.max(abs(normalized[:, :2]-center[:2]), axis=1) <= .046))
        matched[ids[ball]] = True
        return matched

    def _retire_ball_veto(self, hits, stamp_ns):
        """Retire coarse locks whose stored endpoints also match the sphere."""
        if (self.ball_center is None or stamp_ns-self.ball_sample_ns > _BALL_FRAME_AGE_NS
                or self.ball_contradiction_ns == stamp_ns):
            return
        lower = self.ball_center[:2]-.047
        upper = self.ball_center[:2]+.047
        nearby = hits[((hits[:, :2] >= lower) & (hits[:, :2] <= upper)).all(axis=1)]
        if len(nearby) and np.any(nearby[:, 2]-self._ball_floor_heights(nearby) < .08):
            return

        def on_ball(points):
            q = np.asarray(tuple(points.values()) if isinstance(points, dict) else points, dtype=float).copy()
            q[:, 2] -= self._ball_floor_heights(q)
            centers = np.array([self.ball_center, *self.ball_previous_centers])
            delta = q[:, None]-centers
            return bool(np.all((q[:, 2] > .004) & (q[:, 2] < .073)
                               & ((abs(np.linalg.norm(delta, axis=2)-.025) <= _BALL_TRACK_SHELL_TOL_M)
                                  & (np.max(abs(delta[:, :, :2]), axis=2) <= .046)).any(axis=1)))

        for cell, points in tuple(self.low_grid_hits_xyz.items()):
            if len(points) and self.unresolved_hits[cell] and not self.non_ball_grid_hits[cell] and on_ball(points):
                self.ball_retired["grid"] += 1
                self.unresolved_hits[cell] = self.unresolved_non_roof_hits[cell] = False
                self.log_odds[cell] = min(self.log_odds[cell], 0.)
                del self.low_grid_hits_xyz[cell]
        for cell, points in tuple(self.hard_below_hits_xyz.items()):
            if len(points) and self.hard_below_grid_hits[cell] and on_ball(points):
                self.ball_retired["below"] += 1
                self.hard_below_grid_hits[cell] = False
                del self.hard_below_hits_xyz[cell]
        for patches in (self.below_grid_patches, self.low_patches):
            for key, record in tuple(patches.items()):
                if on_ball([record[0]]):
                    del patches[key]
                    if patches is self.low_patches:
                        self.low_patch_direct_rechecks.pop(key, None)

    def _record_low_hit_sources(self, hits, is_below):
        """Preserve fine source locations for locks touching the ball band."""
        if not self.observed_ball_crawl or not len(hits):
            return
        points = hits[hits[:, 2] < .073]
        if not len(points):
            return
        store = self.hard_below_hits_xyz if is_below else self.low_grid_hits_xyz
        for point, cell in zip(points, np.column_stack(self._indices(points)[:2 if is_below else 3])):
            cell = tuple(cell)
            locations = store.setdefault(cell, {})
            key = tuple(np.floor(point/.009).astype(int))
            if key not in locations and len(locations) < 90:
                locations[key] = point.copy()
            elif key not in locations:
                # A saturated cell loses the right to be cleared by shape.
                locations.setdefault(None, np.full(3, np.nan))

    def _recheck_low_grid(self, eyes, ends, grid_hits, vehicle, stamp):
        """Reobserve actual returns left behind by a rolling ball."""
        if self.ball_center is None or not self._cad_pose_aligned(vehicle):
            return
        current = {}
        for cell, point in zip(zip(*self._indices(grid_hits)), grid_hits):
            if cell in self.low_grid_hits_xyz:
                current.setdefault(cell, []).append(point)
        relevant = []
        for cell, references in self.low_grid_hits_xyz.items():
            if not self.non_ball_grid_hits[cell] and self.unresolved_hits[cell] and None not in references:
                q = np.asarray(list(references.values()))
                rise = q[:, 2]-self._ball_floor_heights(q)
                if np.all((rise > .004) & (rise < .073)
                          & (np.linalg.norm(q[:, :2]-vehicle[:2], axis=1) < self.config.radius_m)):
                    relevant.append((cell, references))
        if not relevant:
            return
        through = _low_endpoint_witness(eyes, ends, self.config.near_sensor_m)
        for cell, points in relevant:
            # Verify each retained patch at its measured height. Free space
            # elsewhere in the voxel does not erase a still-present return.
            witnessed = self.low_recheck_ns.setdefault(cell, {})
            latest = np.asarray(current.get(cell, ())).reshape(-1, 3)
            clear = cell not in current
            for key, q in points.items():
                if (abs(latest-q) <= .009).all(axis=1).any():
                    witnessed.pop(key, None)
                    clear = False
                elif not _record_low_witness(witnessed, key, stamp, through, q):
                    clear = False
            if clear:
                self.unresolved_hits[cell] = self.unresolved_non_roof_hits[cell] = False
                self.log_odds[cell] = min(self.log_odds[cell], 0.)

    def ground_projection_mask(self, vehicle_xyz, returns_xyz):
        """Leave selected-corridor floor/low returns to the 3D crossing gate."""
        points, vehicle = self.coordinates(returns_xyz), self.coordinates(vehicle_xyz)
        _, floor, low, conflict, _ = self._ground_classes(points, vehicle)
        return ((floor | (low & ~conflict)) & (abs(points[:, 0]) < self.path_end)
                & (abs(points[:, 1]) < self.half_width))

    def roof_projection_mask(self, vehicle_xyz, returns_xyz, body_heights):
        """Reject 2-D duplicates only after both roof-height references agree."""
        heights = np.asarray(body_heights, dtype=float)
        points, vehicle = self.coordinates(returns_xyz), self.coordinates(vehicle_xyz)
        # Use the same roof, support and body envelope tests as the ray gate.
        return self._body_roof_hits(points, vehicle, heights)[0]

    def _update_low_patches(self, points, ground, eye, endpoints, vehicle, stamp_ns):
        """Require two distinct scans through the volume directly above a low return."""
        keys = np.floor(points[:, :2]/_LOW_PATCH_M).astype(int)
        if len(keys):
            order = np.argsort(points[:, 2]-ground)[::-1]
            _, first = np.unique(keys[order], axis=0, return_index=True)
            for i in order[first]:
                key = tuple(keys[i])
                prev = self.low_patches.get(key)
                same = prev is not None and np.linalg.norm(prev[0]-points[i]) <= _LOW_PATCH_M
                self.low_patch_direct_rechecks.pop(key, None)
                self.low_patches[key] = (points[i].copy(), float(ground[i]), prev[2] if same else 0,
                                         prev[3] if same else -1, stamp_ns)
        if not self.low_patches:
            return
        cfg = self.config
        max_age_ns = int(cfg.max_age_s*1e9)
        if self.observed_ball_crawl and self.ball_center is not None:
            # A moving ball can leave a low return for which rays never
            # sample both heights above it. Two measured rays through the
            # old return itself prove it disappeared, without waiving the
            # top-height check on any return still there.
            abandoned = [(key, pt) for key, (pt, _, _, _, last) in self.low_patches.items()
                         if last < stamp_ns and np.linalg.norm(pt[:2]-vehicle[:2]) < cfg.radius_m]
            if abandoned:
                through = _low_endpoint_witness(eye, endpoints, cfg.near_sensor_m)
                for key, pt in abandoned:
                    if (abs(endpoints-pt) <= .009).all(axis=1).any():
                        self.low_patch_direct_rechecks.pop(key, None)
                    elif _record_low_witness(self.low_patch_direct_rechecks, key, stamp_ns, through, pt):
                        del self.low_patches[key]
                        del self.low_patch_direct_rechecks[key]
        keys = list(self.low_patches)
        ray = endpoints-eye
        length = np.linalg.norm(ray, axis=1)
        moving = abs(ray[:, 0]) > 1e-8
        eye, ray, length = eye[moving], ray[moving], length[moving]
        # Use the actual X of the return and restrict Y locally; a beam
        # through a neighbouring part of a 5 cm voxel is not top evidence.
        for start in range(0, len(keys), 32):
            subset = keys[start:start+32]
            rec = [self.low_patches[key] for key in subset]
            xyz = np.asarray([p[0] for p in rec])
            ground_z = np.asarray([p[1] for p in rec])
            t = (xyz[:, None, 0]-eye[:, 0])/ray[:, 0]
            s = t*length
            y = eye[:, 1]+t*ray[:, 1]
            z = eye[:, 2]+t*ray[:, 2]-ground_z[:, None]
            nearby = ((abs(y-xyz[:, None, 1]) <= _LOW_PATCH_M/2)
                      & (s >= cfg.near_sensor_m) & (s < length-cfg.ray_endpoint_margin_m))
            low = cfg.passable_bump_height_m
            witnessed = ((nearby & (z >= low) & (z <= low+.018)).any(axis=1)
                         & (nearby & (z >= low+.038) & (z <= low+.105)).any(axis=1))
            witnessed &= np.linalg.norm(xyz[:, :2]-vehicle[:2], axis=1) <= cfg.radius_m
            for key, (pt, gz, frames, seen, last_endpoint), witness in zip(subset, rec, witnessed):
                was_fresh = seen >= 0 and stamp_ns-seen <= max_age_ns
                frames = (frames if was_fresh else 0) + int(witness)
                seen = stamp_ns if witness else seen
                if frames >= 2 and stamp_ns-last_endpoint > max_age_ns:
                    del self.low_patches[key]
                    self.low_patch_direct_rechecks.pop(key, None)
                else:
                    self.low_patches[key] = (pt, gz, min(frames, 2), seen, last_endpoint)

    def _expire(self, stamp_ns):
        expired = stamp_ns-self.last_seen_ns > int(self.config.max_age_s*1e9)
        self.log_odds[expired] = 0.
        self.free_frames[expired] = 0
        self.last_seen_ns[expired] = -1
        # A margin-only glancing return can briefly stop the car, but a
        # single one must not latch a voxel forever. Once corroborated, or
        # after a true in-envelope endpoint, require measured clearing.
        isolated = (self.roof_edge_only & (self.roof_repeat_frames < 2)
                    & (stamp_ns-self.roof_edge_last_hit_ns > _ISOLATED_ROOF_EDGE_AGE_NS))
        self.unresolved_hits[isolated] = False
        self.roof_edge_only[isolated] = False
        self.log_odds[isolated] = np.minimum(0., self.log_odds[isolated])

    def _update_below_grid(self, hits, eye, endpoints, vehicle, stamp_ns):
        """Recheck a retained low hit with two distinct measured free prefixes."""
        patches = self.below_grid_patches
        self.below_grid_cleared_patches = 0
        size = np.asarray(_BELOW_GRID_PATCH_M)
        aligned = self._cad_pose_aligned(vehicle) if patches or len(hits) else False
        if len(hits):
            rise = hits[:, 2]-self._cad_floor_heights(hits)
            recoverable = (aligned & (rise > _CAD_FLOOR_MATCH_M)
                           & (rise < self.config.passable_bump_height_m-1.e-7))
            self.hard_below_grid_hits[self._indices(hits[~recoverable])[:2]] = True
            hits = hits[recoverable]
        # Keep one measured point in each small patch. A new hit consumes
        # any earlier clearing evidence, even in the current witness scan.
        for pt in hits:
            key = tuple(np.floor(pt/size).astype(int))
            if key not in patches or patches[key][1] != stamp_ns or pt[2] > patches[key][0][2]:
                patches[key] = (pt.copy(), stamp_ns, -1)
        if not patches:
            self.unresolved_below_grid_hits[:] = self.hard_below_grid_hits
            return
        if not aligned:
            # Do not combine witnesses across a pose change that invalidates
            # the support reference.
            for key, (pt, hit, previous) in patches.items():
                if previous >= 0:
                    patches[key] = (pt, hit, -1)
        # Suppress rechecks when the local CAD reference does not agree with
        # chassis height. Zero observed rays can never clear anything.
        if len(endpoints) and aligned:
            # A return ending in a patch is contradictory even if that
            # endpoint happened not to be classified as an intrusion.
            low = endpoints[:, 2] < self.lo[2]+size[2]
            terminal = {tuple(k) for k in np.floor(endpoints[low]/size).astype(int)}
            for key in terminal & patches.keys():
                pt, hit, _ = patches[key]
                patches[key] = (pt, hit, -1)
            keys = sorted(k for k, (_, hit, _) in patches.items() if hit < stamp_ns and k not in terminal)
            if keys:
                sites = np.asarray([patches[k][0] for k in keys])
                keep = np.square(sites[:, :2]-vehicle[:2]).sum(axis=1) <= self.config.radius_m**2
                keys, sites = [k for k, valid in zip(keys, keep) if valid], sites[keep]
            if keys:
                # A line segment cannot witness a patch outside the axis
                # bounds of that segment. In practice the Z check rejects
                # most of the high/rising returns before the per-patch test.
                pad = np.array([0., .004, .003])
                cand = ((np.minimum(eye, endpoints) < sites.max(axis=0)+pad).all(axis=1)
                        & (np.maximum(eye, endpoints) > sites.min(axis=0)-pad).all(axis=1))
                eye, endpoints = eye[cand], endpoints[cand]
            ray = endpoints-eye
            dist = np.linalg.norm(ray, axis=1)
            near = max(self.config.near_sensor_m, .12)
            margin = max(self.config.ray_endpoint_margin_m, _BELOW_GRID_RETURN_MARGIN_M)
            usable = (abs(ray[:, 0]) > 1.e-8) & (dist > near+margin)
            eye, ray, dist = eye[usable], ray[usable], dist[usable]
            run_per_x = np.flatnonzero(np.diff([k[0] for k in keys]))+1
            for a, b in zip(np.r_[0, run_per_x], np.r_[run_per_x, len(keys)]):
                if a == b:
                    continue
                q = sites[a:b]
                # Each group occupies a narrow axial band. Test rays at
                # the middle and expand by their exact variation in that
                # band, then perform the per-return check on survivors.
                lower, upper = q.min(axis=0), q.max(axis=0)
                dx = .5*(upper[0]-lower[0])
                t0 = (lower[0]+dx-eye[:, 0])/ray[:, 0]
                dt = dx/abs(ray[:, 0])
                ends = eye[:, 1:]+t0[:, None]*ray[:, 1:]
                spread = dt[:, None]*abs(ray[:, 1:])+[.004, .003]
                possible = (((ends+spread >= lower[1:]) & (ends-spread <= upper[1:])).all(axis=1)
                            & ((t0+dt)*dist >= near) & ((t0-dt)*dist < dist-margin))
                e, d, length = eye[possible], ray[possible], dist[possible]
                t = (q[:, None, 0]-e[:, 0])/d[:, 0]
                s = t*length
                y = e[:, 1]+t*d[:, 1]
                z = e[:, 2]+t*d[:, 2]
                through = ((s >= near) & (s < length-margin) & (abs(y-q[:, None, 1]) < .004)
                           & (abs(z-q[:, None, 2]) < .003)).any(axis=1)
                for key, witness in zip(keys[a:b], through):
                    if not witness:
                        continue
                    pt, hit, previous = patches[key]
                    if 0 < stamp_ns-previous <= _BELOW_GRID_WITNESS_AGE_NS and previous > hit:
                        del patches[key]
                        self.below_grid_cleared_patches += 1
                    else:
                        patches[key] = (pt, hit, stamp_ns)
        self.unresolved_below_grid_hits[:] = self.hard_below_grid_hits
        if patches:
            points = np.asarray([item[0] for item in patches.values()])
            self.unresolved_below_grid_hits[self._indices(points)[:2]] = True

    def _update_roof_confirmation(self, points, stamp_ns):
        """Corroborate a small return patch, not merely the same 50 mm cell."""
        age = int(self.config.max_age_s*1e9)
        recent = {key: (seen, cell) for key, (seen, cell) in self.recent_roof_patches.items()
                  if stamp_ns-seen <= age and self.unresolved_hits[cell]}
        if len(points):
            step = np.array([_ROOF_PATCH_XY_M, _ROOF_PATCH_XY_M, _ROOF_PATCH_Z_M])
            _, representatives = np.unique(np.floor(points/step).astype(int), axis=0, return_index=True)
            sample = points[representatives]
            keys = np.floor(sample/step).astype(int)
            for pt, row, cell in zip(sample, keys, zip(*self._indices(sample))):
                key = tuple(row)
                if key in recent or key in self.confirmed_roof_patches:
                    self.roof_repeat_frames[cell] = 2
                    self.confirmed_roof_patches[key] = (pt, cell, stamp_ns, None)
                    self.pending_roof_patches.pop(key, None)
                elif self.precise_roof_recheck:
                    self.pending_roof_patches[key] = (pt, cell, stamp_ns, None)
                recent[key] = (stamp_ns, cell)
        self.recent_roof_patches = recent

    def _roof_patch_locks(self, eye, endpoints, vehicle, stamp_ns, surveyed_roof):
        """A coarse vote cannot clear a repeatedly observed near-roof patch."""
        locked = np.zeros(self.shape, dtype=bool)
        released = np.zeros(self.shape, dtype=bool)
        if not (self.pending_roof_patches or self.confirmed_roof_patches):
            return locked, released
        ray = endpoints-eye
        distance = np.linalg.norm(ray, axis=1)
        direction = ray/np.maximum(distance[:, None], 1e-12)
        for patches in (self.pending_roof_patches, self.confirmed_roof_patches):
            for key, (pt, cell, hit, last_free) in list(patches.items()):
                witness = False
                delta = pt[:2]-vehicle[:2]
                if stamp_ns > hit and delta@delta <= self.config.radius_m**2:
                    v = pt-eye
                    along = np.einsum("ij,ij->i", v, direction)
                    deviation = abs(v-along[:, None]*direction)
                    witness = bool(np.any((along >= self.config.near_sensor_m)
                                          & (along < distance-self.config.ray_endpoint_margin_m)
                                          & (deviation[:, :2].max(axis=1) < .006)
                                          & (deviation[:, 2] < .003)))
                    if not witness and self.precise_roof_recheck and patches is self.pending_roof_patches:
                        # A measured ceiling return can run through an
                        # isolated candidate a few millimetres below it.
                        # The global endpoint exclusion is larger than the
                        # entire clearance there. Require a true ray past
                        # the small patch and a separately matched roof
                        # endpoint, in two frames. Confirmed hits keep the
                        # full endpoint exclusion.
                        witness = bool(np.any(surveyed_roof & (endpoints[:, 2] >= pt[2]+.0045)
                                              & (along >= self.config.near_sensor_m)
                                              & (along < distance-.004)
                                              & (deviation[:, :2].max(axis=1) < .004)
                                              & (deviation[:, 2] < .002)))
                if witness:
                    if last_free is not None and 0 < stamp_ns-last_free <= _BELOW_GRID_WITNESS_AGE_NS:
                        del patches[key]
                        self.recent_roof_patches.pop(key, None)
                        if self.precise_roof_recheck:
                            released[cell] = True
                        continue
                    patches[key] = (pt, cell, hit, stamp_ns)
                locked[cell] = True
        return locked, released

    def _free_indices(self, eye, endpoints, vehicle):
        """Sample only the measured ray segment within the box and centre-radius.

        Sub-voxel samples skip grazing cells rather than marking supercover cells
        which a beam might not traverse at all. The hit endpoint margin is removed
        before truncation at the query radius.
        """
        cfg = self.config
        d = endpoints-eye
        distance = np.linalg.norm(d, axis=1)
        t_lo = np.divide(cfg.near_sensor_m, distance, out=np.ones_like(distance), where=distance > 0)
        t_hi = np.maximum(1.-cfg.ray_endpoint_margin_m/np.maximum(distance, 1e-12), 0.)
        for j in range(3):
            moving = abs(d[:, j]) > 1e-12
            t_hi[~moving & ((eye[:, j] < self.lo[j]) | (eye[:, j] >= self.hi[j]))] = -1.
            dr = d[moving, j]
            a, b = (self.lo[j]-eye[moving, j])/dr, (self.hi[j]-eye[moving, j])/dr
            t_lo[moving] = np.maximum(t_lo[moving], np.minimum(a, b))
            t_hi[moving] = np.minimum(t_hi[moving], np.maximum(a, b))
        # True radial cutoff in the horizontal plane, centred on the vehicle.
        # The current sensor origin is inside the radius (checked by update).
        v = eye[:, :2]-vehicle[:2]
        a = np.square(d[:, :2]).sum(axis=1)
        b = np.sum(d[:, :2]*v, axis=1)
        c = np.square(v).sum(axis=1)-cfg.radius_m**2
        moving = a > 1e-12
        t_hi[moving] = np.minimum(t_hi[moving], (-b[moving]+np.sqrt(b[moving]**2-a[moving]*c[moving]))/a[moving])
        valid = t_hi > t_lo
        if not np.any(valid):
            return ()
        eye, d, t_lo, t_hi = eye[valid], d[valid], t_lo[valid], t_hi[valid]
        pieces = np.ceil((t_hi-t_lo)*distance[valid]/(min(self.step)*.5)).astype(int)
        native = midpoint_votes(eye, d, t_lo, t_hi, pieces, self.lo, self.hi, self.step, self.shape)
        if native is not None:
            return np.nonzero(native)
        # Avoid unbounded intermediate arrays for a dense frame. Flatten each
        # ragged ray batch and sample its open segment at piece midpoints.
        seen = np.zeros(self.shape, bool)
        for i in range(0, len(d), 512):
            end = i+512
            counts = pieces[i:end]
            which = np.repeat(np.arange(len(counts)), counts)
            offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts)-counts, counts)
            fraction = (offset+.5)/counts[which]
            progress = t_lo[i:end][which] + fraction*(t_hi[i:end]-t_lo[i:end])[which]
            samples = eye[i:end][which] + progress[:, None]*d[i:end][which]
            seen[self._indices(samples)] = True
        return np.nonzero(seen)

    def update(self, stamp_ns, vehicle_xyz, sensor_xyz, returns_xyz, obstacle_mask=None, *, body_heights=None,
               sensor_ids=None, cad_roof_matches=None):
        """Fuse one distinct scan. Endpoints may be beyond the radius; hits never are.

        obstacle_mask=False excludes trusted static endpoint matches, not their
        measured free ray prefixes. Drop self returns and bad data beforehand.
        A scan with no confirmed rays leaves unseen cells unknown.
        sensor_xyz is a fixed origin or one deskewed origin per return.
        A fused batch may label each return with its sensor ID. It still
        counts as one time sample for temporal occupancy confirmation.
        body_heights are conservative offsets from the firing poses' bases:
        use the minimum of body-axis Z and CAD-vertical height.
        """
        stamp_ns = int(stamp_ns)
        if stamp_ns < 0 or self.last_sample_ns is not None and stamp_ns <= self.last_sample_ns:
            return False
        eye = self.coordinates(sensor_xyz)
        vehicle = self.coordinates(vehicle_xyz)
        endpoints = self.coordinates(np.asarray(returns_xyz, dtype=float).reshape(-1, 3))
        if eye.shape == (3,):
            eye = np.broadcast_to(eye, endpoints.shape)
        if eye.shape != endpoints.shape:
            raise ValueError("Pass one ray origin or one origin per return")
        if sensor_ids is not None:
            sensor_ids = np.asarray(sensor_ids)
            if sensor_ids.shape != (len(endpoints),) or not np.issubdtype(sensor_ids.dtype, np.integer):
                raise ValueError("Expected one integer ID per return")
        if not np.isfinite(vehicle).all():
            return False
        self._expire(stamp_ns)
        self.last_sample_ns = stamp_ns
        accepted = np.isfinite(endpoints).all(axis=1) & np.isfinite(eye).all(axis=1)
        accepted &= np.square(eye[:, :2]-vehicle[:2]).sum(axis=1) < self.config.radius_m**2
        accepted &= np.linalg.norm(endpoints-eye, axis=1) >= self.config.near_sensor_m
        self.portal_rays = self._portal_through_rays(vehicle, eye[accepted], endpoints[accepted])
        if self.aperture is not None:
            self.aperture.update(stamp_ns, vehicle, eye[accepted], endpoints[accepted],
                                 sensor_ids=sensor_ids[accepted] if sensor_ids is not None else None)
        # Limit distance for the collision hit, while real far-return prefixes
        # may show free cells up to, but never past, the radial disk boundary.
        within = accepted & (np.square(endpoints[:, :2]-vehicle[:2]).sum(axis=1) <= self.config.radius_m**2)
        hit = within & self._inside(endpoints) & (endpoints[:, 2] < self.collision_top)
        use = within
        if obstacle_mask is not None:
            mask = np.asarray(obstacle_mask, dtype=bool)
            if mask.shape != accepted.shape:
                raise ValueError("Tunnel endpoint mask must have one entry per return")
            use = within & mask
        hit &= use
        ball = self._observed_ball(endpoints, use, vehicle, stamp_ns)
        self.cad_floor_hits_rejected = 0
        self.low_ground_candidate_hits = 0
        self.headroom_conflict_hits = 0
        self.roof_body_above_hits = 0
        self.roof_body_restored_hits = 0
        if self.floor_profile is not None:
            band = ((endpoints[:, :2] >= self.lo[:2]) & (endpoints[:, :2] < self.hi[:2])).all(axis=1)
            candidates = within & band & (endpoints[:, 2] < self.collision_top)
            if obstacle_mask is not None:
                candidates &= use
            ids = np.flatnonzero(candidates)
            ground, floor, low, conflict, hard = self._ground_classes(endpoints[ids], vehicle)
            self.cad_floor_hits_rejected = int(np.count_nonzero(hit[ids[floor]]))
            self.low_ground_candidate_hits = int(low.sum())
            self.headroom_conflict_hits = int(conflict.sum())
            hit[ids[floor | low]] = False
            hit[ids[conflict | hard]] = True
            low &= ~conflict & ~ball[ids]
            if self._cad_pose_aligned(vehicle):
                self._update_low_patches(endpoints[ids[low]], ground[low], eye[accepted],
                                         endpoints[accepted], vehicle, stamp_ns)
            else:
                self.low_patches = {key: (pt, gz, 0, -1, last) for key, (pt, gz, _, _, last)
                                    in self.low_patches.items()}
                self.low_patch_direct_rechecks.clear()
        edge_ambiguous = np.zeros(len(endpoints), dtype=bool)
        aligned_roof = False
        if cad_roof_matches is not None:
            cad_roof_matches = np.asarray(cad_roof_matches, dtype=bool)
            if cad_roof_matches.shape != accepted.shape:
                raise ValueError("Expected a CAD roof match flag per endpoint")
            if self.level_height_prior is not None and self.box[2] < self.level_height_prior:
                aligned_roof = self._cad_pose_aligned(vehicle)
                remote_roof = False
                if not aligned_roof and self.precise_roof_recheck and self.floor_profile is not None:
                    # The exact static roof can already be visible before
                    # the centre reaches the sampled floor table. Do not
                    # create a persistent obstacle from a matched surface
                    # there. Require the roof to be beyond even the widest
                    # projected braking preview before ignoring the missing
                    # floor sample. A present but inconsistent floor, or a
                    # closer unsupported pose, still keeps the return.
                    remote = self.half_cover + .5*math.hypot(*self.box[:2]) + self.config.horizon_m
                    remote_roof = (abs(vehicle[0]) > remote
                                   and not np.isfinite(self._cad_floor_heights(vehicle[None])[0]))
                if aligned_roof or remote_roof:
                    # All measured first returns still terminate their own rays.
                    hit[cad_roof_matches] = False
                    use &= ~cad_roof_matches
        if body_heights is not None:
            heights = np.asarray(body_heights, dtype=float)
            if heights.shape != accepted.shape:
                raise ValueError("Tunnel body height must have one entry per return")
            candidates = np.flatnonzero(use & (abs(endpoints[:, 2]-self.roof_z_local) <= .032)) if (
                self.roof_z_local is not None) else np.empty(0, dtype=int)
            above, intruding, ambiguous = self._body_roof_hits(endpoints[candidates], vehicle, heights[candidates])
            edge_ambiguous[candidates] = ambiguous
            self.roof_body_above_hits = int(hit[candidates[above]].sum())
            self.roof_body_restored_hits = int((~hit[candidates[intruding]]).sum())
            hit[candidates[above]] = False
            hit[candidates[intruding]] = True
        hit &= ~ball
        self.current_hit_mask = hit
        self.current_hits = endpoints[hit].copy()
        self._retire_ball_veto(self.current_hits, stamp_ns)
        below_grid = self.current_hits[:, 2] < self.lo[2]
        grid_hits = self.current_hits[~below_grid]
        self._record_low_hit_sources(self.current_hits[below_grid], True)
        self._record_low_hit_sources(grid_hits, False)
        if self.observed_ball_crawl:
            self.non_ball_grid_hits[self._indices(grid_hits[grid_hits[:, 2] >= .073])] = True
        self._update_below_grid(self.current_hits[below_grid], eye[accepted], endpoints[accepted], vehicle, stamp_ns)
        hit_ids = self._indices(grid_hits)
        np.minimum.at(self.hit_y_min, hit_ids, grid_hits[:, 1])
        np.maximum.at(self.hit_y_max, hit_ids, grid_hits[:, 1])
        if self.roof_z_local is not None:
            x, _, z = grid_hits.T
            margin_only = edge_ambiguous[hit][~below_grid]
            near_roof = (abs(x) <= self.half_cover+.025) & (abs(z-self.roof_z_local) <= .018)
            near_roof |= margin_only
            self._update_roof_confirmation(grid_hits[near_roof], stamp_ns)
            self.roof_last_hit_ns[self._indices(grid_hits[near_roof])] = stamp_ns
            self.unresolved_non_roof_hits[self._indices(grid_hits[~near_roof])] = True
            edge_ids = self._indices(grid_hits[margin_only])
            self.roof_edge_only[edge_ids] |= ~self.unresolved_hits[edge_ids]
            self.roof_edge_only[self._indices(grid_hits[~margin_only])] = False
            self.roof_edge_last_hit_ns[edge_ids] = stamp_ns
        # Keep the policy for route diversion separate from the stop gate. A
        # candidate must recur in consecutive scans away from floor and roof.
        solids = np.zeros(self.shape, bool)
        if self._cad_pose_aligned(vehicle):
            upper = min(self.box[2]-.035, (self.roof_z_local or self.box[2])-.045)
            z = grid_hits[:, 2]
            solids[self._indices(grid_hits[(z >= self.config.passable_bump_height_m+.020) & (z <= upper)])] = True
        self.repeated_solid_hits = (solids & self.previous_solid_hits
                                    if self.solid_sample_ns is not None and stamp_ns-self.solid_sample_ns <= 350_000_000
                                    else np.zeros(self.shape, bool))
        self.previous_solid_hits, self.solid_sample_ns = solids, stamp_ns
        free_ids = self._free_indices(eye[accepted], endpoints[accepted], vehicle)
        free = np.zeros(self.shape, bool)
        if free_ids:
            free[free_ids] = True
        # Do not clear any endpoint cell in its arrival frame, even for a
        # return attributed to a matched static roof/floor surface.
        endpoint_ids = self._indices(endpoints[accepted & self._inside(endpoints)])
        free[endpoint_ids] = False
        free[hit_ids] = False
        cfg = self.config
        self.log_odds[hit_ids] += cfg.hit_log_odds
        self.log_odds[free] += cfg.free_log_odds
        np.clip(self.log_odds, -cfg.log_odds_limit, cfg.log_odds_limit, out=self.log_odds)
        self.free_frames[hit_ids] = 0
        self.free_frames[free] = np.minimum(self.free_frames[free], 65534) + 1
        self.last_seen_ns[hit_ids] = stamp_ns
        self.last_seen_ns[free] = stamp_ns
        # A previously free voxel can still have low log-odds after a new
        # hit. It must be observed free again before permitting motion;
        # expiry or an occluded scan cannot erase a known intrusion.
        self.unresolved_hits[hit_ids] = True
        cleared = (self.free_frames >= cfg.min_free_frames) & (self.log_odds <= cfg.clear_log_odds)
        aligned_roof_witnesses = cad_roof_matches[accepted] if aligned_roof else (
            np.zeros(np.count_nonzero(accepted), dtype=bool))
        locked, released = self._roof_patch_locks(
            eye[accepted], endpoints[accepted], vehicle, stamp_ns, aligned_roof_witnesses)
        released &= ~locked & ~self.unresolved_non_roof_hits
        # The measured small patch is clear. Keep the rest of its coarse
        # cell unknown until the ordinary free-ray vote passes.
        self.log_odds[released] = np.minimum(self.log_odds[released], 0.)
        self.unresolved_hits &= ~((cleared & ~locked) | released)
        self._recheck_low_grid(eye[accepted], endpoints[accepted], grid_hits, vehicle, stamp_ns)
        self.hit_y_min[~self.unresolved_hits] = np.inf
        self.hit_y_max[~self.unresolved_hits] = -np.inf
        self.unresolved_non_roof_hits &= self.unresolved_hits
        self.non_ball_grid_hits &= self.unresolved_hits
        for cell in tuple(self.low_grid_hits_xyz):
            if not self.unresolved_hits[cell]:
                del self.low_grid_hits_xyz[cell]
                self.low_recheck_ns.pop(cell, None)
        self.roof_edge_only &= self.unresolved_hits
        self.roof_repeat_frames[~self.unresolved_hits] = 0
        return True

    @staticmethod
    def _overlap_weights(edges, sections):
        """Weight only the part of each cell lying in the requested band."""
        overlap = np.maximum(0., np.minimum(sections[1:, None], edges[None, 1:])
                             - np.maximum(sections[:-1, None], edges[None, :-1]))
        total = overlap.sum(axis=1, keepdims=True)
        return np.divide(overlap, total, out=np.zeros_like(overlap), where=total > 0.)

    def assess(self, vehicle_xyz, direction, stamp_ns=None, *, vehicle_yaw_rad=None, diagnostics=True):
        """Assess route obstruction and fresh clearance of the next forward sweep.

        direction is +1 or -1 relative to the CAD axis. It must be fixed by the
        route for the whole crossing. An unknown cell counts against coverage.
        `clear` is evidence for the returned forward interval only.
        """
        if direction not in (-1, 1):
            raise ValueError("Tunnel approach direction must be +1 or -1")
        cfg = self.config
        xx, lateral, _ = self.coordinates(vehicle_xyz)
        progress = direction*xx
        if vehicle_yaw_rad is None:
            yaw_error = 0.
        elif math.isfinite(vehicle_yaw_rad):
            yaw_error = vehicle_yaw_rad-math.atan2(self.axis[1], self.axis[0])
        else:
            raise ValueError("Expected finite vehicle yaw")
        half_along, half_across = planar_half_extents(self.box, yaw_error)
        nose = progress+half_along
        tail = progress-half_along
        fits_measured_width = abs(lateral)+half_across+cfg.lateral_hit_margin_m <= self.half_width+1.e-8
        y0 = max(-self.half_width, lateral-half_across-cfg.lateral_margin_m)
        y1 = min(self.half_width, lateral+half_across+cfg.lateral_margin_m)
        hit_y0, hit_y1 = lateral-half_across-cfg.lateral_hit_margin_m, lateral+half_across+cfg.lateral_hit_margin_m
        z1 = min(self.hi[2], self.collision_top)
        protected_start = -self.half_cover
        protected_end = self.path_end
        first = max(nose, protected_start-cfg.horizon_m)
        last = min(nose+cfg.horizon_m, protected_end)
        result = {"state": "unknown", "sample_ns": self.last_sample_ns,
                  "scan_radius_m": cfg.radius_m, "direction": int(direction),
                  "axis_progress_m": float(progress), "centerline_offset_m": float(lateral),
                  "sample_base_z_m": float(vehicle_xyz[2]),
                  "nose_axis_progress_m": float(nose), "tail_axis_progress_m": float(tail),
                  "sweep_half_width_m": self.half_width,
                  "sweep_lateral_interval_m": [float(y0), float(y1)],
                  # Lateral motion cannot be inferred from free votes outside
                  # this endpoint-checked band around the current footprint.
                  "endpoint_checked_lateral_interval_m": [float(hit_y0), float(hit_y1)],
                  "occupancy_cell_size_m": self.step.tolist(),
                  "nominal_cad_headroom_m": self.min_headroom if math.isfinite(self.min_headroom) else None,
                  "footprint_inside_sweep_width": bool(fits_measured_width),
                  "occupied_voxels": 0, "instant_hits": 0, "blocking_distance_m": None,
                  "unresolved_voxels": 0, "unresolved_below_grid_columns": 0,
                  "below_grid_cleared_patches": 0,
                  "cad_floor_hits_rejected": 0,
                  "passable_bump_height_m": cfg.passable_bump_height_m,
                  "confirmed_route_obstacle": False,
                  "low_ground_candidate_hits": 0, "headroom_conflict_hits": 0,
                  "low_ground_unverified_voxels": 0,
                  "free_fraction": 0., "minimum_group_free_fraction": 0.,
                  "free_ahead_m": 0., "beam_covered_ahead_m": 0.,
                  "intrusion_scope": "none", "scope": "protected_forward_sweep"}
        if self.last_sample_ns is None:
            return {**result, "reason": "no_observation"}
        if stamp_ns is None:
            stamp_ns = self.last_sample_ns
        if stamp_ns < self.last_sample_ns or stamp_ns-self.last_sample_ns > cfg.max_age_s*1e9:
            return {**result, "reason": "stale_observation"}
        if self.level_height_prior is not None and self.box[2] >= self.level_height_prior:
            return {**result, "reason": "nominal_cad_envelope_mismatch"}
        if self.collision_top > self.hi[2]:
            return {**result, "reason": "footprint_outside_observed_height"}
        self._expire(stamp_ns)
        if self.portal_rays is not None:
            result["cad_portal_through_rays"] = self.portal_rays[direction]
            result["cad_portal_pose_height_matches_support"] = bool(self._cad_pose_aligned(self.coordinates(vehicle_xyz)))
        if diagnostics and self.aperture is not None:
            result["aperture"] = self.aperture.assess(
                stamp_ns, direction, self.box, lateral_center=lateral, yaw_rad=yaw_error)
        lo, hi = (self.x_left, self.x_right) if direction == 1 else (-self.x_right, -self.x_left)
        ahead = hi >= tail
        in_sweep = ahead[:, None, None] & (self.hit_y_max >= hit_y0) & (self.hit_y_min <= hit_y1)
        occupied = (self.log_odds >= cfg.occupied_log_odds) & in_sweep
        unresolved = self.unresolved_hits & in_sweep
        sweep_columns = (self.y_edges[:-1] < hit_y1) & (self.y_edges[1:] > hit_y0)
        unresolved_below = self.unresolved_below_grid_hits & ahead[:, None] & sweep_columns
        hits = self.current_hits if stamp_ns == self.last_sample_ns else self.current_hits[:0]
        instant = (hits[:, 0]*direction >= tail) & (hits[:, 1] >= hit_y0) & (hits[:, 1] <= hit_y1)
        if (self.side_sweep and self.roof_z_local is not None and self._cad_pose_aligned(self.coordinates(vehicle_xyz))
                and not occupied.any() and not instant.any() and not unresolved_below.any()
                and np.count_nonzero(unresolved) == 1):
            i, j, k = np.argwhere(unresolved)[0]
            prior = self.roof_last_hit_ns[i, j, k]
            # A single old lip return under the current chassis is occluded
            # by the chassis itself. It cannot be re-scanned as if it were
            # ahead of the nose. The live forward slices must still be free.
            if (prior >= 0 and stamp_ns-prior > 600_000_000
                    and not self.unresolved_non_roof_hits[i, j, k] and self.roof_repeat_frames[i, j, k] < 2
                    and tail+.045 <= lo[i] <= hi[i] <= nose-.045
                    and abs(.5*(lo[i]+hi[i])+self.half_cover) <= .055):
                y0 = self.lo[1]+j*self.step[1]-lateral
                x = np.array([lo[i], hi[i]])*direction-xx
                y = np.array([y0, y0+self.step[1]])
                c, s = (1., 0.) if vehicle_yaw_rad is None else (math.cos(yaw_error), math.sin(yaw_error))
                if (np.max(abs(c*x[:, None]+s*y)) <= self.box[0]/2.-.008
                        and np.max(abs(-s*x[:, None]+c*y)) <= self.box[1]/2.-.008):
                    unresolved[i, j, k] = False
                    result["isolated_entrance_lip_under_body"] = True
        result.update(occupied_voxels=int(occupied.sum()), instant_hits=int(instant.sum()),
                      unresolved_voxels=int(unresolved.sum()),
                      unresolved_below_grid_columns=int(unresolved_below.sum()),
                      below_grid_cleared_patches=self.below_grid_cleared_patches
                      if stamp_ns == self.last_sample_ns else 0,
                      cad_floor_hits_rejected=self.cad_floor_hits_rejected if stamp_ns == self.last_sample_ns else 0,
                      roof_body_above_hits=self.roof_body_above_hits if stamp_ns == self.last_sample_ns else 0,
                      roof_body_restored_hits=self.roof_body_restored_hits if stamp_ns == self.last_sample_ns else 0,
                      low_ground_candidate_hits=self.low_ground_candidate_hits if stamp_ns == self.last_sample_ns else 0,
                      headroom_conflict_hits=self.headroom_conflict_hits if stamp_ns == self.last_sample_ns else 0)
        if (self.ball_center is not None and 0 <= stamp_ns-self.ball_sample_ns <= _BALL_FRAME_AGE_NS
                and self.ball_contradiction_ns != self.last_sample_ns):
            if (self.ball_center[0]*direction+.055 >= tail and
                    hit_y0-.045 <= self.ball_center[1] <= hit_y1+.045):
                result["observed_rolling_ball_xy_m"] = self.ball_center[:2].tolist()
                result["rolling_ball_speed_cap_mps"] = ROLLING_BALL_CRAWL_MPS
                result["rolling_ball_fit_age_s"] = (stamp_ns-self.ball_sample_ns)*1.e-9
                result["rolling_ball_retired_returns"] = dict(self.ball_retired)
        pending = np.asarray([direction*pt[0] for pt, _, frames, seen, _ in self.low_patches.values()
                              if direction*pt[0]+_LOW_PATCH_M/2 >= tail
                              and hit_y0-_LOW_PATCH_M/2 <= pt[1] <= hit_y1+_LOW_PATCH_M/2
                              and (frames < 2 or stamp_ns-seen > cfg.max_age_s*1e9)])
        result["low_ground_unverified_voxels"] = len(pending)
        blocked = occupied | unresolved
        stop_reason = None
        if np.any(blocked) or np.any(instant) or np.any(unresolved_below):
            edges = [*lo[blocked.any(axis=(1, 2)) | unresolved_below.any(axis=1)],
                     *(hits[instant, 0]*direction)]
            distance = float(min(edges)-nose)
            within_preview = distance <= cfg.horizon_m
            result.update(blocking_distance_m=distance,
                          intrusion_scope="within_preview" if within_preview else "beyond_preview")
            if diagnostics and instant.any():
                q = hits[instant]
                q = q[np.argsort(q[:, 0]*direction)[:6]]
                result["sweep_hit_samples_tunnel_xyz_m"] = q.round(5).tolist()
            if self.roof_z_local is not None and not np.any(instant):
                cells = np.argwhere(unresolved)[:6]
                result["retained_cells"] = [
                    {"center_tunnel_xyz_m": (self.lo+(cell+.5)*self.step).tolist(),
                     "roof_only": bool(not self.unresolved_non_roof_hits[tuple(cell)]),
                     "roof_repeat": int(self.roof_repeat_frames[tuple(cell)]),
                     **({"low_endpoints_xyz_m": [p.tolist() for p in list(
                         self.low_grid_hits_xyz.get(tuple(cell), {}).values())[:10] if np.isfinite(p).all()],
                         "low_rechecked_patches": sum(c >= 2 for _, c in
                                                      self.low_recheck_ns.get(tuple(cell), {}).values())}
                        if self.observed_ball_crawl and tuple(cell) in self.low_grid_hits_xyz else {})}
                    for cell in cells]
                if diagnostics and self.precise_roof_recheck:
                    result["unconfirmed_roof_patches_xyz_m"] = [
                        pt.tolist() for pt, cell, _, _ in self.pending_roof_patches.values()
                        if unresolved[cell]][:6]
            cause = "sweep_intrusion" if np.any(occupied) or np.any(instant) else "unresolved_intrusion"
            roof_only = (self.roof_z_local is not None
                         and not np.any(unresolved_below)
                         and not np.any(self.unresolved_non_roof_hits & in_sweep))
            low_only = (np.any(unresolved_below)
                        and not np.any(self.hard_below_grid_hits & ahead[:, None] & sweep_columns)
                        and not np.any(blocked) and not np.any(hits[instant, 2] >= self.lo[2]))
            result["intrusion_region"] = "near_floor_only" if low_only else (
                "near_roof_only" if roof_only else "sweep")
            if stamp_ns == self.last_sample_ns and self._cad_pose_aligned(self.coordinates(vehicle_xyz)):
                result["confirmed_route_obstacle"] = bool(np.any(
                    self.repeated_solid_hits & in_sweep & (lo <= nose+cfg.horizon_m)[:, None, None]))
            if low_only:
                stop_reason = ("unknown", "low_return_needs_rescan")
            elif roof_only and not np.any(unresolved & (self.roof_repeat_frames >= 2)):
                stop_reason = ("unknown", "roof_return_needs_rescan")
            else:
                stop_reason = ("blocked", cause)
        if stop_reason is None and tail >= self.half_cover+cfg.clearance_beyond_roof_m:
            return {**result, "state": "exited", "reason": "rear_clear_of_roof"}
        if stop_reason is None and not fits_measured_width:
            return {**result, "reason": "footprint_outside_observed_width"}
        inside = (lo < last) & (hi > first)
        if not np.any(inside) or last <= first:
            if stop_reason is not None:
                return {**result, "state": stop_reason[0], "reason": stop_reason[1]}
            return {**result, "state": "approach", "reason": "before_observation_gate"}
        grid = (self.log_odds <= cfg.clear_log_odds) & (self.free_frames >= cfg.min_free_frames)
        # Check the entrance, covered body and exit independently when any of
        # them lie in the current braking/preview window. No full-tunnel average.
        phases = {"entry": inside & (lo < -self.half_cover),
                  "covered": inside & (hi > -self.half_cover) & (lo < self.half_cover),
                  "exit": inside & (hi > self.half_cover)}
        y_sections = np.linspace(y0, y1, 4)
        z_sections = np.array([self.lo[2], self.lo[2]+cfg.lower_band_fraction*(z1-self.lo[2]), z1])
        wy = self._overlap_weights(self.y_edges, y_sections)
        wz = self._overlap_weights(self.z_edges, z_sections)
        per_slice = np.einsum("xyz,iy,jz->xij", grid, wy, wz, optimize=True)
        groups = {zone: per_slice[x].mean(axis=0).tolist() for zone, x in phases.items() if np.any(x)}
        band_weights = np.array([cfg.lower_band_fraction, 1.-cfg.lower_band_fraction])
        free_fraction = float((per_slice[inside]@band_weights).mean())
        minimum_group = min((v for zone in groups.values() for lane in zone for v in lane), default=0.)
        # A bright region farther ahead must not authorize a blind first
        # slice. Conversely, an unseen far slice need not consume the
        # contiguous, already measured braking distance close to the nose.
        window = np.flatnonzero(inside)
        window = window[np.argsort(lo[window])]
        slice_groups = per_slice[window]
        slice_fraction = (slice_groups@band_weights).mean(axis=1)
        weakest_group = slice_groups.min(axis=(1, 2))
        strict = (slice_fraction >= cfg.min_free_fraction) & (weakest_group >= cfg.min_group_free_fraction)
        # At the near lip a few missed cells can fail the volume average
        # although beams cover every lane and height. This only grants a
        # short braking prefix, and never substitutes for a missing group.
        balanced = ((slice_fraction >= max(cfg.min_free_fraction-.05, _BALANCED_MIN_FREE_FRACTION))
                    & (weakest_group >= max(cfg.min_group_free_fraction, _BALANCED_MIN_GROUP_FRACTION)))
        beam_clear = strict | balanced
        first_missing_beam = np.flatnonzero(~beam_clear)
        if len(first_missing_beam):
            i = first_missing_beam[0]
            k = window[i]
            coverage = slice_groups[i, ::-1] if direction == 1 else slice_groups[i]
            result["first_beam_gap"] = {
                "distance_from_nose_m": max(0., float(lo[k]-nose)),
                "free_fraction": float(slice_fraction[i]),
                "left_to_right_low_high_free_fraction": coverage.tolist(),
                "minimum_slice_fraction": cfg.min_free_fraction,
                "minimum_lane_height_fraction": cfg.min_group_free_fraction,
                "failed_lane_height_groups": [[lane, band] for lane, band in
                                              np.argwhere(coverage < cfg.min_group_free_fraction).tolist()],
                "zero_coverage_lane_height_groups": np.argwhere(coverage == 0.).tolist(),
                "height_bands_above_nominal_floor_m": np.column_stack((z_sections[:-1], z_sections[1:])).tolist(),
            }
        beam_prefix = int(first_missing_beam[0]) if len(first_missing_beam) else len(window)
        if beam_prefix and first <= nose:
            result["beam_covered_ahead_m"] = max(0., min(last, float(hi[window[beam_prefix-1]]))-nose)
        patch_clear = ~((lo[window, None] < pending+_LOW_PATCH_M/2)
                        & (hi[window, None] > pending-_LOW_PATCH_M/2)).any(axis=1)
        under_body = np.any(pending-_LOW_PATCH_M/2 <= nose+.025)
        slice_clear = beam_clear & patch_clear & ~under_body
        first_unseen = next((i for i, clear in enumerate(slice_clear) if not clear), len(window))
        # Free evidence applies only to the intersection of the forward
        # preview and measured cells; never bridge a gap before that preview.
        free_end = min(last, float(hi[window[first_unseen-1]])) if first_unseen and first <= nose else nose
        reduced = np.flatnonzero(~strict[:first_unseen])
        if len(reduced):
            limit = max(nose, float(lo[window[reduced[0]]]))+_BALANCED_CLEARANCE_CAP_M
            free_end = min(free_end, limit)
            result["balanced_coverage_speed_limited"] = True
        free_ahead = max(0., float(free_end-nose))
        known = free_ahead > 0.
        # Report lanes in vehicle left-to-right order, with bands low-to-high.
        if direction == 1:
            groups = {zone: coverage[::-1] for zone, coverage in groups.items()}
        # Only the already measured near segment may be used when a hit is
        # farther ahead than the braking preview. Keep the hit in the grid
        # and never grant travel to or beyond it.
        stop_limit = None
        if stop_reason is not None and result["intrusion_scope"] == "beyond_preview":
            stop_limit = result["blocking_distance_m"]-.025
        elif (stop_reason is not None and self.observed_ball_crawl and self.ball_center is not None
              and 0 <= stamp_ns-self.ball_sample_ns <= _BALL_FRAME_AGE_NS
              and self.ball_contradiction_ns != stamp_ns
              and stamp_ns == self.last_sample_ns and fits_measured_width
              and nose >= self.half_cover+cfg.clearance_beyond_roof_m
              and result["blocking_distance_m"] > .10
              and not np.any(blocked & self.non_ball_grid_hits)
              and not np.any(blocked & ~self.unresolved_non_roof_hits)):
            # A few recent partial returns from a moving ball may not fit
            # its sphere. Do not erase them. Past the roof lip, permit a
            # closer view only up to the observed stop distance. Require
            # every veto to be low and local to the recently fitted object.
            cells = [tuple(i) for i in np.argwhere(blocked)]
            sources = [list(self.low_grid_hits_xyz.get(cell, {}).values()) for cell in cells]
            # A column from the separate below-grid layer was previously
            # excluded even when its source was just as well localized.
            # Require the raw endpoints for every column, and never use
            # the finer stop estimate when there is also a current hit.
            if unresolved_below.any() and not instant.any():
                patches = {}
                for pt, _, _ in self.below_grid_patches.values():
                    cell = tuple(i.item() for i in self._indices(pt)[:2])
                    patches.setdefault(cell, []).append(pt)
                for row in np.argwhere(unresolved_below):
                    cell = tuple(row)
                    sources.append([*self.hard_below_hits_xyz.get(cell, {}).values(), *patches.get(cell, ())])
            elif unresolved_below.any():
                sources.append([])
            if all(sources):
                q = np.vstack((*sources, hits[instant]))
                if np.isfinite(q).all():
                    rise = q[:, 2]-self._ball_floor_heights(q)
                    if np.all((rise > .004) & (rise < .073)
                              & (np.linalg.norm(q[:, :2]-self.ball_center[:2], axis=1) <= .10)):
                        distance = result["blocking_distance_m"]
                        if unresolved_below.any():
                            distance = float(np.min(direction*q[:, 0])-nose)
                        stop_limit = distance-.065
                        result["rolling_ball_recheck_limit_m"] = stop_limit
        elif (self.precise_roof_recheck and stop_reason == ("unknown", "roof_return_needs_rescan")
              and fits_measured_width and stamp_ns == self.last_sample_ns and not instant.any() and not occupied.any()
              and self._cad_pose_aligned(self.coordinates(vehicle_xyz))):
            # Every held cell must have an exact pending endpoint. The
            # 50 mm voxel edge is not the measured location of a roof tip.
            # Preserve the hit and limit re-observation motion to the rays'
            # existing continuous prefix, before the first possible hit.
            cells = {tuple(i) for i in np.argwhere(unresolved)}
            patches = [(pt, cell) for pt, cell, _, _ in self.pending_roof_patches.values() if cell in cells]
            if cells and cells == {cell for _, cell in patches}:
                end = min(float(pt[0]*direction) for pt, _ in patches)
                stop_limit = end-nose-_ROOF_RECHECK_AXIAL_MARGIN_M
                result["roof_recheck_limit_m"] = max(0., stop_limit)
        if known and stop_limit is not None:
            free_ahead = min(free_ahead, stop_limit)
            # The controller still subtracts its independent 25 mm stopping
            # margin and budgets reaction plus deceleration inside this cap.
            if free_ahead > (.025 if ("roof_recheck_limit_m" in result
                                    or "rolling_ball_recheck_limit_m" in result) else 0.):
                result["deferred_intrusion_reason"] = stop_reason[1]
                stop_reason = None
        if stop_reason is not None:
            # Keep ray coverage visible even when the intrusion vetoes it.
            known, free_ahead = False, 0.
        reason = ("fresh_measured_free" if first_unseen == len(window) else "fresh_measured_prefix") if known else (
            "low_ground_top_unverified" if under_body or not patch_clear[0] else "insufficient_beam_coverage")
        state, reason = stop_reason if stop_reason is not None else ("clear" if known else "unknown", reason)
        return {**result, "state": state, "reason": reason,
                "free_fraction": free_fraction, "minimum_group_free_fraction": minimum_group,
                "free_ahead_m": free_ahead,
                "clear_prefix_slices": first_unseen if known else 0,
                "beam_prefix_before_intrusion_veto_m": max(0., float(free_end-nose)),
                "checked_longitudinal_slices": len(window),
                "phase_lane_height_free_fraction": groups,
                "checked_axis_interval_m": [float(first), float(last)]}
