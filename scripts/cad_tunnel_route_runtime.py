"""Execute a planned crossing using a continuous odom-frame centre line."""
import math
from collections import Counter

from rl_bt.tunnel_observation import planar_half_extents


# Verified physical fixtures only; aligned routes still use the CAD route yaw.
SIDE_HEADING_RAD = {"ul": math.radians(-100.), "uc": -math.pi/2.}
UC_EXACT_SIDE_HEADING_RAD = math.radians(-100.)
UC_MEASURED_SIDE_TUNNELS = frozenset((tid, sign) for tid in ("tunnel_01", "tunnel_06") for sign in (-1, 1))
UC_MEASURED_GRADE_VIEWS = {("tunnel_02", -1): -90., ("tunnel_02", 1): -65.,
                           ("tunnel_03", 1): -90., ("tunnel_03", -1): -90.,
                           ("tunnel_04", -1): -90., ("tunnel_04", 1): -90.,
                           ("tunnel_05", -1): -65., ("tunnel_05", 1): -90.}
UC_GRADE_SIDE_HEADINGS = {("tunnel_03", -1): -math.pi/2, ("tunnel_04", 1): -math.pi/2}
SIDE_HEADING_LIMIT_RAD = math.radians(4.)
SIDE_SPEED_LIMIT_MPS = .18
DUAL_PORTAL_SPEED_MPS = .38
DUAL_PORTAL_APPROACH_SPEED_MPS = .21
# MPPI aims within 80 mm. Allow one extra 20 mm of settling / TF drift
# after the controller releases its goal, then check the actual footprint.
PORTAL_STAGE_RADIUS_M = .10
PORTAL_APPROACH_LATERAL_RESERVE_M = .025
STAGE_ALIGN_REASON = "footprint_outside_observed_width"
STAGE_ALIGN_HORIZON_S = .82
STAGE_ALIGN_SPEED_MPS = .052


class OrdinaryClearWindow:
    """Require a run of newly paired scans before resuming a waiting route."""

    def __init__(self):
        self.first = self.last = None

    def update(self, stamp, open_route):
        if stamp is None or not open_route:
            self.first = self.last = None
            return False
        if self.last is not None and stamp <= self.last:
            return False
        if self.first is None or stamp-self.last > 800_000_000:
            self.first = stamp
        self.last = stamp
        return stamp-self.first >= 550_000_000


class TunnelViewWait:
    """Finish waiting early when repeated scans show the same blind pose."""

    def __init__(self):
        self.longest_scans = 0
        self.resets = Counter()
        self.reset()

    def reset(self, reason=None):
        if reason is not None and self.scans:
            self.resets[reason] += 1
        self.anchor = self.map_anchor = None
        self.first = self.last = None
        self.scans = 0

    def update(self, evidence, pose, *, outside, stationary_request, map_pose=None):
        """Use continuous odometry for motion, with a separate map drift limit."""
        # This can only stop waiting outside an opening. It never promotes
        # free space, clears a hit, or turns a blind scan into a blocked one.
        stamp = evidence.get("sample_ns")
        portal = evidence.get("cad_portal_through_rays") or {}
        if (pose is None or not outside or not stationary_request
                or evidence.get("state") != "unknown" or evidence.get("reason") != "insufficient_beam_coverage"
                or evidence.get("beam_covered_ahead_m") != 0.
                or evidence.get("footprint_inside_sweep_width") is not True
                or portal.get("low_band_by_section", [None, None, None]) != [0, 0, 0]
                or not any(portal.get("all_by_section", ())) or not isinstance(stamp, int)):
            self.reset("not_eligible")
            return False
        if self.last is not None and stamp == self.last:
            return False
        if self.anchor is not None:
            if stamp < self.last or stamp-self.last > 225_000_000:
                self.reset("scan_gap")
            elif (math.dist(pose[:2], self.anchor[:2]) > .012
                  or abs(angle_error(pose[2], self.anchor[2])) > math.radians(2.)):
                self.reset("odom_motion")
            elif map_pose is not None and self.map_anchor is not None and (
                    math.dist(map_pose[:2], self.map_anchor[:2]) > .035
                    or abs(angle_error(map_pose[2], self.map_anchor[2])) > math.radians(3.)):
                self.reset("map_shift")
        if self.anchor is None:
            self.anchor, self.map_anchor, self.first = tuple(pose), map_pose, stamp
        self.last = stamp
        self.scans += 1
        self.longest_scans = max(self.longest_scans, self.scans)
        return self.scans >= 14 and stamp-self.first >= 1_250_000_000


class GradeReanchorWindow:
    """Rebase one stationary odom milestone after repeated local CAD fits."""

    def __init__(self):
        self.rows = []

    def update(self, now, localization, map_pose, odom_pose, along_delta, side_delta, *, eligible):
        fit = localization.get("fit") or {}
        stamp = localization.get("sample_ns")
        if (not eligible or localization.get("state") != "tracking"
                or not isinstance(stamp, int) or not 0 <= now-stamp <= 600_000_000
                or fit.get("sample_ns") != stamp or not fit.get("accepted")
                or fit.get("overlap", 0.) < .65 or fit.get("rms_m", math.inf) > .030
                or fit.get("observability", 0.) < .003 or abs(side_delta) > .055
                or not .10 < abs(along_delta) <= .24):
            self.rows.clear()
            return None
        if self.rows and (stamp-self.rows[0][0] > 1_650_000_000
                          or math.dist(map_pose[:2], self.rows[0][1][:2]) > .036
                          or math.dist(odom_pose[:2], self.rows[0][2][:2]) > .030
                          or abs(angle_error(map_pose[2], self.rows[0][1][2])) > .045
                          or abs(along_delta-self.rows[0][3]) > .040):
            self.rows.clear()
        if not self.rows or stamp > self.rows[-1][0]:
            self.rows.append((stamp, map_pose, odom_pose, along_delta))
        if len(self.rows) >= 3 and self.rows[-1][0]-self.rows[0][0] >= 420_000_000:
            self.rows.clear()
            return along_delta
        return None


def angle_error(goal, actual):
    return math.remainder(goal-actual, math.tau)


def apply_local_cad_pose(pose, before, after):
    """Apply a bounded, time-paired CAD correction at the vehicle."""
    if (len(before) != 3 or len(after) != 3 or not all(map(math.isfinite, (*pose, *before, *after)))
            or math.dist(before[:2], after[:2]) > .14):
        return None
    turn = angle_error(after[2], before[2])
    if abs(turn) > .105 or math.dist(pose[:2], before[:2]) > .16:
        return None
    dx, dy = pose[0]-before[0], pose[1]-before[1]
    c, s = math.cos(turn), math.sin(turn)
    return after[0]+c*dx-s*dy, after[1]+s*dx+c*dy, math.remainder(pose[2]+turn, math.tau)


def propagate_cad_pose(odom_pose, anchor):
    """Propagate a recent, validated portal pose by relative odometry."""
    if not anchor:
        return None
    source, cad = anchor
    if not all(map(math.isfinite, (*odom_pose, *source, *cad))):
        return None
    dx, dy = odom_pose[0]-source[0], odom_pose[1]-source[1]
    dyaw = angle_error(odom_pose[2], source[2])
    if math.hypot(dx, dy) > .14 or abs(dyaw) > .16:
        return None
    turn = cad[2]-source[2]
    c, s = math.cos(turn), math.sin(turn)
    return cad[0]+c*dx-s*dy, cad[1]+s*dx+c*dy, math.remainder(cad[2]+dyaw, math.tau)


def axis_pose(pose, center, direction):
    """Pose in tunnel coordinates (longitudinal, lateral, heading error)."""
    dx, dy = pose[0]-center[0], pose[1]-center[1]
    ax, ay = direction
    return (dx*ax+dy*ay, -dx*ay+dy*ax, angle_error(math.atan2(ay, ax), pose[2]))


def manual_tunnel_selection(pose, twist, tunnels, box, *, observe_misaligned=False):
    """Find intent to enter; optionally start observation before the footprint fits."""
    vx, vy, _ = twist
    speed = math.hypot(vx, vy)
    if speed < .04 or not all(map(math.isfinite, (*pose, *twist))):
        return None
    c, s = math.cos(pose[2]), math.sin(pose[2])
    world = c*vx-s*vy, s*vx+c*vy
    matches = []
    for tid, hole in tunnels.items():
        half = .5*hole["covered_length_m"]
        for sign in (-1, 1):
            axis = tuple(sign*a for a in hole["axis_xy"])
            if world[0]*axis[0]+world[1]*axis[1] < (.64 if observe_misaligned else .80)*speed:
                continue
            along, lateral, yaw = axis_pose(pose, hole["center_xy_m"], axis)
            fore, across = planar_half_extents(box, yaw)
            # Selecting a corridor starts observation, not admission. The
            # registered, current footprint and the braking command are
            # verified again by the velocity guard.
            fits = abs(lateral)+across <= hole["roof_width_m"]/2.-.008
            approachable = (observe_misaligned and along+fore <= -half+.040
                            and abs(lateral) < min(.23, hole["roof_width_m"]/2. - min(box[:2])/2.+.035))
            # Do not start a reverse selection on a car already leaving the
            # opposite portal. An existing crossing handles its own landing.
            if (fits or approachable) and -.96 <= along+fore+half and along-fore <= half:
                matches.append((abs(along+fore+half)+2.*abs(lateral), tid, sign))
    return min(matches)[1:] if matches else None


def manual_portal_translation(pose, twist, hole, direction, box, mode):
    """Preserve driver yaw and reduce drift from an axial keyboard request."""
    axis = tuple(direction*a for a in hole["axis_xy"])
    along, lateral, heading = axis_pose(pose, hole["center_xy_m"], axis)
    c, s = math.cos(heading), math.sin(heading)
    vx, vy, wz = twist
    effort = c*vx+s*vy
    if math.hypot(vx, vy) < .04 or effort < .64*math.hypot(vx, vy) or abs(wz) >= .01:
        return twist
    fore, across = planar_half_extents(box, heading)
    cap = .14 if mode == "approach" else .17 if mode == "landing" else .21
    forward = min(cap, effort)
    room = hole["roof_width_m"]/2.-across
    drift = (0. if abs(lateral) < .012 else max(-.065, min(.065, -1.55*lateral)))
    if mode == "approach" and abs(lateral)+.012 > room and along+fore < -hole["covered_length_m"]/2.:
        # When the current path does not fit, stay on the apron and offer a
        # checked lateral correction. No auto-turn is applied.
        forward = 0.
    return c*forward-s*drift, s*forward+c*drift, 0.


def manual_portal_width_alignment(pose, twist, hole, direction, box):
    """On a wide-enough apron, separate an unsafe diagonal from a safe turn."""
    axis = tuple(direction*a for a in hole["axis_xy"])
    along, lateral, heading = axis_pose(pose, hole["center_xy_m"], axis)
    c, s = math.cos(heading), math.sin(heading)
    vx, vy, wz = twist
    effort = c*vx+s*vy
    fore, width = planar_half_extents(box, heading)
    right_angle = math.pi/2.
    cardinal = round(heading/right_angle)*right_angle
    correction = heading-cardinal
    if (effort < .04 or effort < .64*math.hypot(vx, vy) or abs(wz) >= .01
            or abs(lateral) > .12 or abs(correction) < .11
            or abs(lateral)+width < hole["roof_width_m"]/2.-.043
            or along+fore >= -hole["covered_length_m"]/2.-.050):
        return None
    return 0., 0., math.copysign(min(.46, max(.28, 1.8*abs(correction))), correction)


def navigation_heading_at_distance(start_yaw, target_yaw, distance_to_goal, align_distance):
    """Keep chassis yaw through the path and blend on the final approach."""
    if align_distance <= 0.:
        return start_yaw
    weight = min(1., max(0., 1.-distance_to_goal/align_distance))
    blend = weight*weight*(3.-2.*weight)
    return math.remainder(start_yaw+blend*angle_error(target_yaw, start_yaw), math.tau)


def grade_approach_alignment_distance(start_yaw, target_yaw):
    """Distribute a large verified portal-heading change over the approach."""
    return min(5., max(.85, 1.8*abs(angle_error(target_yaw, start_yaw))))


def ramp_handoff_speed_clear(yaw, body_twist, travel_yaw, *, needs_correction=False):
    """Check residual motion before changing from MPPI to a slope manoeuvre."""
    vx, vy, wz = body_twist
    error = angle_error(yaw, travel_yaw)
    across = math.sin(error)*vx+math.cos(error)*vy
    along = math.cos(error)*vx-math.sin(error)*vy
    if abs(wz) > .12:
        return False
    if needs_correction:
        return math.hypot(vx, vy) <= .13
    return abs(across) <= .07 and abs(along) <= .22


def ramp_precision_approach_distance(measured_speed):
    """Start changing profiles before the outgoing wheel speed can overrun the pad."""
    # Match the existing grade-side braking model. The final 20 cm is for
    # pose and control cadence error; the actual pad check remains separate.
    speed = max(0., measured_speed)
    return max(1.10, .20 + .35*speed + max(0., speed*speed-.13**2)/(2.*.65))


def ordinary_rejoin_heading(actual_yaw, route_yaw, distance_m, rejoin_distance_m):
    """Keep the detour heading until it rejoins, then restore the original heading."""
    return navigation_heading_at_distance(actual_yaw, route_yaw, 1.-(distance_m-rejoin_distance_m), 1.)


def remaining_path_at_pose(path, xy, maximum_offset=.25):
    """Trim to the closest continuous segment; vertices may be metres apart."""
    if not path:
        return []
    if len(path) == 1:
        return path if math.dist(path[0], xy) <= maximum_offset else []
    projected = []
    for index, (a, b) in enumerate(zip(path, path[1:])):
        dx, dy = b[0]-a[0], b[1]-a[1]
        norm = dx*dx+dy*dy
        weight = (min(1., max(0., ((xy[0]-a[0])*dx+(xy[1]-a[1])*dy)/norm))
                  if norm else 0.)
        p = [a[0]+weight*dx, a[1]+weight*dy]
        projected.append((math.dist(p, xy), index, weight, p))
    distance, index, weight, p = min(projected)
    if distance > maximum_offset:
        return []
    return ([p, *path[index+1:]] if weight < 1. else list(path[index+1:]))


def ordinary_precision_tail(path, xy, *, remaining_m=.46):
    """Return the original route suffix, only within the final approach."""
    if not path or math.dist(xy, path[-1]) > remaining_m+.02:
        return []
    tail = remaining_path_at_pose(path, xy, maximum_offset=.22)
    if len(tail) < 2 or sum(math.dist(a, b) for a, b in zip(tail, tail[1:])) > remaining_m:
        return []
    return tail


def tunnel_command_in_measured_width(box, lateral, yaw, twist, interval, *, horizon=.55):
    """Bound the translated, rotating footprint over the command horizon."""
    if interval is None or not all(map(math.isfinite, (lateral, yaw, *twist, *interval))):
        return False
    vx, vy, turn = twist
    # Use exact constant-body-twist integration at the samples. A bound on
    # corner speed accounts for the unsampled times between the samples.
    count = 8
    lateral_speed = abs(math.sin(yaw)*vx+math.cos(yaw)*vy)+math.hypot(vx, vy)*abs(turn)*horizon
    slack = (lateral_speed+math.hypot(*box[:2])*.5*abs(turn))*horizon/(2*count)
    for i in range(count+1):
        t = i*horizon/count
        a = yaw+turn*t
        y = (lateral+t*(math.sin(yaw)*vx+math.cos(yaw)*vy) if abs(turn) < 1e-7 else
             lateral+(vx*(math.cos(yaw)-math.cos(a))+vy*(math.sin(a)-math.sin(yaw)))/turn)
        _, extent = planar_half_extents(box, a)
        if y-extent-slack < interval[0] or y+extent+slack > interval[1]:
            return False
    return True


def odom_axis(center, direction, map_pose, odom_pose):
    """Freeze the tunnel's 2-D geometry relative to one paired robot pose."""
    delta = angle_error(odom_pose[2], map_pose[2])
    c, s = math.cos(delta), math.sin(delta)
    dx, dy = center[0]-map_pose[0], center[1]-map_pose[1]
    ax, ay = direction
    return ((odom_pose[0]+c*dx-s*dy, odom_pose[1]+s*dx+c*dy),
            (c*ax-s*ay, s*ax+c*ay))


def corridor_command(pose, center, direction, target_along, box, width, allowed_forward, *, heading_offset=0.,
                     measured=False):
    """Track the route; during a measured crossing heading is a steering preference."""
    along, lateral, yaw_error = axis_pose(pose, center, direction)
    length, body_width = box[:2]
    yaw = abs(yaw_error)
    turn_error = angle_error(heading_offset+yaw_error, 0.)
    heading_limit = SIDE_HEADING_LIMIT_RAD if heading_offset else .15
    lateral_extent = .5*(body_width*abs(math.cos(yaw))+length*abs(math.sin(yaw)))
    margin = width*.5 - lateral_extent - abs(lateral)
    aligned = (margin >= .005 if measured else
               abs(lateral) <= .060 and abs(turn_error) <= heading_limit and margin >= .025)
    forward = min(max(target_along-along, 0.)*1.5, max(allowed_forward, 0.)) if aligned else 0.
    side = max(-.065, min(.065, -1.30*lateral))
    turn = max(-.42, min(.42, 1.65*turn_error))
    if abs(lateral) <= .006:
        side = 0.
    if abs(turn_error) <= .010:
        turn = 0.
    cy, sy = math.cos(yaw_error), math.sin(yaw_error)
    return (cy*forward-sy*side, sy*forward+cy*side, turn), aligned


def side_stage_command(pose, center, direction, target_along, box, width, speed, heading_offset, *,
                       recenter_for_traction=False):
    """Build a traction-capable alignment command on the outside pad."""
    _, lateral, heading = axis_pose(pose, center, direction)
    error = angle_error(heading_offset+heading, 0.)
    if abs(error) > SIDE_HEADING_LIMIT_RAD:
        # A proportional crawl of ~0.18 rad/s stalls the wheeled chassis
        # about six degrees out. The independent guard checks this turn.
        return (0., 0., math.copysign(max(.32, min(.42, 1.65*abs(error))), error))
    command, aligned = corridor_command(pose, center, direction, target_along, box, width,
                                        speed, heading_offset=heading_offset)
    if recenter_for_traction and not aligned and abs(lateral) > .018:
        # A 30 mm lateral error leaves no forward margin at the UL staging
        # heading. The proportional strafe alone can sit below breakaway.
        # Recenter without advancing or turning, under the same CAD sweep.
        side = -math.copysign(.074, lateral)
        return -math.sin(heading)*side, math.cos(heading)*side, 0.
    return command


def grade_pad_recenter(lateral, heading, active):
    """Finish a pure strafe before resuming the linked-tunnel approach."""
    if abs(heading) > .10 or abs(lateral) <= (.028 if active else .048):
        return None
    # Keep enough request to break static wheel friction on the outside pad.
    # The independent grade-stage guard caps the speed and checks the sweep.
    side = -math.copysign(.085, lateral)
    return (-math.sin(heading)*side, math.cos(heading)*side, 0.)


def outside_alignment_command(pose, center, direction):
    """Recenter on the approach pad without any travel along the tunnel axis."""
    _, side, yaw_error = axis_pose(pose, center, direction)
    if abs(side) > .075 or abs(yaw_error) > math.radians(6.):
        return (0., 0., 0.)
    # Correct a dominant lateral offset before turning. Small noisy yaw
    # estimates must not prevent a needed strafe on either side of the pad.
    if abs(side) <= .022 and abs(yaw_error) > .022:
        return (0., 0., max(-.14, min(.14, 1.1*yaw_error)))
    # The wheeled UC06 fixture sticks at 0.044 m/s from one side. Above
    # 22 mm of offset this command can cross zero by at most 21 mm over
    # the checked horizon, and new scans stop it as soon as the width fits.
    lateral = (-math.copysign(STAGE_ALIGN_SPEED_MPS, side) if abs(side) > .022
               else -side if abs(side) > .009 else 0.)
    return (-math.sin(yaw_error)*lateral, math.cos(yaw_error)*lateral, 0.)


def outside_alignment_supported(pose, twist, box, center, direction, half_cover, grid, origin, resolution):
    """Independently bound an outside alignment command and its full CAD sweep."""
    if not all(map(math.isfinite, (*pose, *twist))) or not any(twist):
        return False
    allowed = outside_alignment_command(pose, center, direction)
    _, _, yaw_error = axis_pose(pose, center, direction)
    c, s = math.cos(yaw_error), math.sin(yaw_error)
    vx, vy, w = twist
    along, lateral = c*vx+s*vy, -s*vx+c*vy
    permitted_side = -s*allowed[0]+c*allowed[1]
    # Align by one axis at a time; a little numerical tolerance accounts for
    # independent TF samples in the action and guard nodes.
    speed = math.hypot(vx, vy)
    if (abs(along) > .0025 or speed > STAGE_ALIGN_SPEED_MPS+1.e-6
            or (abs(w) > 1.e-5 and speed > 1.e-5)):
        return False
    if abs(w) > 1.e-5:
        if w*allowed[2] <= 0. or abs(w) > abs(allowed[2])+.015:
            return False
    elif lateral*permitted_side <= 0. or abs(lateral) > abs(permitted_side)+.010:
        return False
    body_fore = (box[0]*abs(c)+box[1]*abs(s))/2.
    progress, _, _ = axis_pose(pose, center, direction)
    if not .080 <= -half_cover-progress-body_fore <= .350:
        return False
    cy, sy = math.cos(pose[2]), math.sin(pose[2])
    stop = (pose[0]+(cy*vx-sy*vy)*STAGE_ALIGN_HORIZON_S,
            pose[1]+(sy*vx+cy*vy)*STAGE_ALIGN_HORIZON_S, pose[2]+w*STAGE_ALIGN_HORIZON_S)
    return stage_motion_supported(grid, origin, resolution, pose, stop, box, center, direction, half_cover)


def guarded_speed(distance, *, maximum=.21, deceleration=.5, latency=.35, margin=.025):
    """Speed whose latency plus braking travel fits the observed lookahead."""
    available = max(0., distance-margin)
    return min(maximum, math.sqrt((deceleration*latency)**2+2.*deceleration*available)-deceleration*latency)


def grade_prefix_speed(evidence, nose_progress, *, side_on):
    """Use only the measured prefix that corresponds to the crossing geometry."""
    key = "measured_uphill_prefix_end_m" if side_on else "measured_downhill_prefix_end_m"
    end = evidence.get(key)
    restart = evidence.get("measured_resume_prefix_end_m")
    if end is None and isinstance(restart, (int, float)) and math.isfinite(restart):
        # Use the same braking envelope, but reserve enough wheel effort to
        # cross the shallow grade break when a long prefix has been measured.
        end, maximum = restart, .28
    else:
        maximum = .28 if side_on else .23
    if (evidence.get("state") == "blocked" or evidence.get("pending_body_returns")
            or not isinstance(end, (int, float)) or not math.isfinite(end)):
        return 0.
    return guarded_speed(end-nose_progress, maximum=maximum,
                         deceleration=.42, margin=.04)


def outside_inspection_advance_limit(evidence, remaining_m):
    """Limit the guarded outdoor approach to a stop before any distant intrusion."""
    target = max(0., remaining_m)
    if evidence.get("state") in ("approach", "clear", "unknown", "exited"):
        return target
    distance = evidence.get("blocking_distance_m")
    if (evidence.get("state") == "blocked" and evidence.get("intrusion_scope") == "beyond_preview"
            and isinstance(distance, (int, float)) and math.isfinite(distance)):
        return min(target, max(0., distance-.25))
    return 0.


def remaining_tunnel_clearance(evidence, center_progress, *, nose_progress=None):
    """Subtract motion since the scan from the observed forward interval."""
    if evidence.get("state") != "clear":
        return 0.
    ahead, sampled = evidence.get("free_ahead_m"), evidence.get("axis_progress_m")
    if "nose_axis_progress_m" in evidence or nose_progress is not None:
        sampled, center_progress = evidence.get("nose_axis_progress_m"), nose_progress
    if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in (ahead, sampled, center_progress)):
        return 0.
    return max(0., ahead-max(0., center_progress-sampled))


def rear_clear_for_landing(map_progress, odom_progress, fore, half_cover, beam_motion):
    """A failed fit can never start a crossing, or keep the rear under a roof."""
    return (beam_motion and all(map(math.isfinite, (map_progress, odom_progress, fore, half_cover)))
            and abs(map_progress-odom_progress) <= .105
            and min(map_progress, odom_progress)-fore >= half_cover+.085)


def side_landing_reached(map_progress, odom_progress, target, map_side, odom_side, fore, half_cover, beam_motion):
    """Release a cleared roof when the braking frame reaches the landing."""
    return (rear_clear_for_landing(map_progress, odom_progress, fore, half_cover, beam_motion)
            and max(abs(map_side), abs(odom_side)) <= .095
            and max(map_progress, odom_progress) >= target-.025)


def registered_landing_reached(map_axis, registered_axis, target, fore, half_cover, beam_motion):
    """Verify a clear handoff pad with the live map and portal-registered poses."""
    ms, my, mh = map_axis
    rs, ry, rh = registered_axis
    return (rear_clear_for_landing(ms, rs, fore, half_cover, beam_motion)
            and max(abs(my), abs(ry)) <= .075 and abs(angle_error(mh, rh)) <= .14
            and ms >= target-.15 and rs >= target-.10)


def unpaired_tunnel_status(current, previous, stamp_ns, *, maximum_gap_ns=180_000_000):
    """Tolerate one missed 10 Hz scan without refreshing or expanding free space."""
    if current.get("state") == "blocked":
        return current
    if previous and previous.get("state") == current.get("state") == "clear":
        t = previous.get("sample_ns")
        if isinstance(t, int) and 0 < stamp_ns-t <= maximum_gap_ns and current.get("sample_ns") == t:
            old_nose, new_nose = (row["nose_axis_progress_m"] for row in (previous, current))
            old_ahead, new_ahead = (row["free_ahead_m"] for row in (previous, current))
            remaining_end = min(old_nose+old_ahead, new_nose+new_ahead)
            if remaining_end > max(new_nose, old_nose):
                return {**previous, "free_ahead_m": remaining_end-old_nose,
                        "raw_scan_pairing": "held_previous"}
    return {**current, "state": "unknown", "reason": "unpaired_raw_scan", "free_ahead_m": 0.}


def keep_clear_tunnel_prefix(current, previous, stamp_ns):
    """Bridge a sparse dual-lidar packet without gaining distance or freshness."""
    if (not previous or previous.get("state") != "clear" or not current.get("portal_registration")
            or current.get("reason") != "insufficient_beam_coverage"
            or current.get("footprint_inside_sweep_width") is not True
            or current.get("direction") != previous.get("direction")
            or any(current.get(k, 0) for k in (
                "instant_hits", "occupied_voxels", "unresolved_voxels",
                "unresolved_below_grid_columns", "headroom_conflict_hits", "confirmed_route_obstacle"))):
        return current
    at = previous.get("sample_ns")
    if not isinstance(at, int) or not 0 < stamp_ns-at <= 220_000_000:
        return current
    previous_nose, nose = previous.get("nose_axis_progress_m"), current.get("nose_axis_progress_m")
    old_width = previous.get("endpoint_checked_lateral_interval_m")
    width = current.get("endpoint_checked_lateral_interval_m")
    if (old_width is None or width is None or previous_nose is None or nose is None
            or nose < previous_nose
            or abs(current["centerline_offset_m"]-previous["centerline_offset_m"]) > .025):
        return current
    bound = (max(width[0], old_width[0]), min(width[1], old_width[1]))
    prefix = remaining_tunnel_clearance(previous, current["axis_progress_m"], nose_progress=nose)
    if bound[0] >= bound[1] or prefix <= .045:
        return current
    return {**current, "state": "clear", "reason": "held_measured_prefix",
            "sample_ns": at, "free_ahead_m": prefix,
            "endpoint_checked_lateral_interval_m": bound}


def portal_clear_run(count, status, *, active_dual_crossing, last_clear_ns=None):
    """A sparse packet adds no evidence but needn't repeat first-entry warm-up."""
    if status["state"] in ("clear", "exited"):
        return count+1
    sample_ns = status.get("sample_ns")
    if (count >= 3 and active_dual_crossing and status.get("reason") == "insufficient_beam_coverage"
            and isinstance(sample_ns, int) and isinstance(last_clear_ns, int)
            and 0 < sample_ns-last_clear_ns <= 450_000_000
            and status.get("footprint_inside_sweep_width") is True
            and not any(status.get(k, 0) for k in ("instant_hits", "occupied_voxels", "unresolved_voxels",
                        "unresolved_below_grid_columns", "headroom_conflict_hits", "confirmed_route_obstacle"))):
        return count
    return 0


def ramp_stop_extent(center_axis, target_axis, heading_extent, speed, *,
                     horizon=.68, latency=.35, deceleration=.6, padding=.025):
    """Window to the active landing or the current physical braking limit."""
    braking = speed*latency + speed*speed/(2.*deceleration)
    nose = heading_extent+padding
    return max(min(horizon, target_axis-center_axis+nose), braking+nose)


def level_portal_stage_ready(pose, entry_xy, feature, direction, box, *, approach=None):
    """A safe outside handoff can keep either a front or a side-facing body."""
    if (pose is None or not all(map(math.isfinite, pose))
            or math.dist(pose[:2], entry_xy) > PORTAL_STAGE_RADIUS_M):
        return False
    along, lateral, heading = axis_pose(pose, feature["center_xy_m"], direction)
    fore, side = planar_half_extents(box, heading)
    half_cover = feature["covered_length_m"]/2.
    if (along+fore > -half_cover-.025
            or abs(lateral)+side+.025 > feature["roof_width_m"]/2.):
        return False
    if approach is None:
        return True
    inspection_xy, grid, origin, resolution = approach
    # The approaching controller corrects lateral error while moving.
    # Check both sides of the lead-in so a marginal sideways fit cannot
    # start a manoeuvre that small wheel slip will later stop.
    advance = max(0., sum((x-p)*u for x, p, u in zip(inspection_xy, pose, direction)))
    side = (-direction[1], direction[0])
    reserve = min(PORTAL_APPROACH_LATERAL_RESERVE_M, .25*advance)
    for offset in (0., -reserve, reserve):
        stop = (pose[0]+advance*direction[0]+offset*side[0],
                pose[1]+advance*direction[1]+offset*side[1], pose[2])
        if not stage_motion_supported(grid, origin, resolution, pose, stop, box,
                                      feature["center_xy_m"], direction, half_cover, margin_m=.017):
            return False
    return True


def stage_motion_supported(grid, origin, resolution, start, stop, box, center, direction, half_cover, *, margin_m=.012):
    """Check the entire low-speed recovery back to an outside staging pose."""
    import numpy as np

    if not np.isfinite([*start, *stop]).all():
        return False
    angle = angle_error(stop[2], start[2])
    n = max(2, math.ceil(max(math.dist(start[:2], stop[:2]), abs(angle)*max(box[:2]))/(resolution/2.))+1)
    fore, left = box[0]/2.+margin_m, box[1]/2.+margin_m
    sample = np.array([(x, y) for x in np.linspace(-fore, fore, math.ceil(4.*fore/resolution)+1)
                       for y in np.linspace(-left, left, math.ceil(4.*left/resolution)+1)])
    for f in np.linspace(0., 1., n):
        pose = (start[0]+f*(stop[0]-start[0]), start[1]+f*(stop[1]-start[1]), start[2]+f*angle)
        along, _, heading = axis_pose(pose, center, direction)
        nose = along+fore*abs(math.cos(heading))+left*abs(math.sin(heading))
        if nose >= -half_cover-.018:
            return False
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xy = sample @ np.array([[c, s], [-s, c]])+pose[:2]
        ij = np.floor((xy-np.asarray(origin))/resolution).astype(int)
        if np.any(ij < 0) or np.any(ij >= grid.shape) or np.any(grid[tuple(ij.T)] != 0):
            return False
    return True
