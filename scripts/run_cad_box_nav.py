#!/usr/bin/env python3
"""Run the single MID360 CAD navigation stack in the existing Humble container."""
import argparse
import fcntl
import json
import math
import os
import secrets
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import uuid


ROOT = Path(__file__).resolve().parents[1]
MODULES = ("semantic_nav_observation.py", "pointcloud_relocalization.py", "tunnel_observation.py", "tunnel_aperture.py",
           "uc_perimeter.py",
           "tunnel_routing.py", "tunnel_scan.py", "tunnel_grade_observation.py", "ramp_routing.py", "ramp_observation.py",
           "cad_sim_terrain.py", "tunnel_local_reference.py", "cad_home_spawn.py")
SCRIPTS = ("launch_nav2_probe.py", "launch_cad_box_nav.py", "cad_nav_perception.py",
           "cad_nav_action_probe.py", "cad_tunnel_route_runtime.py", "rmul_rmuc_single_box_sim.py", "run_cad_box_nav.py",
           "uc_pointcloud_relocalizer.py", "uc06_sim_support.py")
CONFIGS = ("nav2_probe.yaml", "nav2_probe_bt.xml")
FIELDS = {
    "ul": "/tmp/rl_bt_ul_cad.oAFYXk8B/prepared",
    "uc": "/tmp/rl_bt_nav_probe/fields/rmuc2027_original",
}
BLOCKERS = {"standard": (.04, .33, .10), "low": (.025, .30, .025), "exit": (.04, .33, .10),
            "threshold": (.04, .045, .0225), "narrow": (.02, .02, .025),
            "pushable": (.025, .07, .020), "ball": (.021,)*3, "ball17": (.0085,)*3,
            "ball50": (.025,)*3, "hanger6": (.06, .15, .003)}
BALL_FIXTURES = {"ball", "ball17", "ball50"}
MOVABLE_BLOCKERS = {"pushable", *BALL_FIXTURES}


def blocker_at(meta, sample, point, yaw):
    import numpy as np

    origin = np.asarray(meta["grid_statistics"]["origin_xy_m"])
    ij = np.floor((point-origin)/meta["resolution_m"]).astype(int)
    grid, z = sample["occupancy_xy"], sample["support_z_xy_m"]
    if np.any(ij < 0) or np.any(ij >= grid.shape) or grid[tuple(ij)] != 0 or not np.isfinite(z[tuple(ij)]):
        raise ValueError("Blocker placement requires open CAD support")
    return [*map(float, point), float(z[tuple(ij)]), float(yaw)]


def tunnel_formation(args, meta, sample, seed):
    """Build a repeatable, isolated experiment from an admitted CAD tunnel."""
    import numpy as np

    semantics = json.loads((args.bundle / meta["files"]["semantics"]).read_text())
    hole = next((f for f in semantics["tunnels"] if f["id"] == args.tunnel_fixture), None)
    if hole and hole.get("approach_steps"):
        raise ValueError(f"{hole['id']}: no-step vehicle cannot enter this CAD step corridor")
    grade_inspection = False
    grade_crossing = getattr(args, "grade_crossing_fixture", False)
    if hole and (hole.get("underpass_type") == "ramped" or hole.get("cad_linked_support_profile_v1")):
        grade_inspection = bool(args.scene == "uc" and getattr(args, "tunnel_inspect_yaw_deg", None) is not None
                                and ((hole.get("cad_geometry_pass") and hole.get("cad_ramped_support_profile_v1"))
                                     or hole.get("cad_linked_support_profile_v1")))
        if not grade_inspection:
            raise ValueError(f"{hole['id']}: ramped_underpass_execution_unvalidated")
    if hole is None or (not hole["traversable"] and not grade_inspection):
        if hole and hole.get("admission_rejection"):
            raise ValueError(f"{hole['id']}: {hole['admission_rejection']}")
        available = ", ".join(f["id"] for f in semantics["tunnels"] if f["traversable"])
        raise ValueError(f"Fixture requires an admitted tunnel ({available})")
    direction = np.asarray(hole["axis_xy"], dtype=float) * (-1. if args.reverse else 1.)
    linked_profile = hole.get("cad_linked_support_profile_v1") if grade_crossing else None
    center = np.asarray(linked_profile["lane_center_xy_m"] if linked_profile else hole["center_xy_m"], dtype=float)
    box = meta["box_lwh_m"]
    cover = float(hole["covered_length_m"])
    # Keep the whole body outside the roof before the test, and leave extra
    # travel beyond it for the Nav2 position tolerance.
    inspect_yaw_deg = getattr(args, "tunnel_inspect_yaw_deg", None)
    uc_flat_side = getattr(args, "uc_flat_side_crossing", False)
    if uc_flat_side and f"experimental_uc_side_reference_{hole['id']}" not in meta["files"]:
        raise ValueError("The UC side fixture requires its surveyed CAD reference bundle")
    side_crossing = (getattr(args, "ul02_side_crossing", False) or getattr(args, "ul_side_crossing", False)
                     or getattr(args, "uc06_side_crossing", False) or uc_flat_side)
    from scripts.cad_tunnel_route_runtime import SIDE_HEADING_RAD, UC_EXACT_SIDE_HEADING_RAD, stage_motion_supported
    from rl_bt.tunnel_observation import planar_half_extents

    uc_side_heading = float(meta.get("uc_fixture_side_heading_deg", math.degrees(UC_EXACT_SIDE_HEADING_RAD)))
    if uc_flat_side and not -107. <= uc_side_heading <= -93.:
        raise ValueError("The UC fixture side heading must be within its surveyed footprint band")
    heading = (math.radians(uc_side_heading) if uc_flat_side else SIDE_HEADING_RAD[args.scene] if side_crossing
               else math.radians(inspect_yaw_deg or 0.))
    offset = cover/2+planar_half_extents(box, heading)[0]
    start_gap = getattr(args, 'tunnel_start_gap', None)
    inspect_distance = getattr(args, 'tunnel_inspect_distance_m', None)
    inspect_side = getattr(args, 'tunnel_inspect_side_m', 0.)
    drive_side = getattr(args, 'tunnel_start_side_m', 0.)
    if inspect_distance is not None:
        start_gap = inspect_distance-offset
        if start_gap < .055:
            raise ValueError("Inspection distance must put the full chassis outside the roof")
    elif start_gap is None:
        start_gap = .155
    side = np.array([-direction[1], direction[0]])
    start_xy = center-(offset+start_gap)*direction+(inspect_side+drive_side)*side
    goal_extent = planar_half_extents(box, heading)[0] if side_crossing else box[0]/2
    goal_xy = center+(cover/2+goal_extent+getattr(args, "tunnel_exit_pad_m", .185))*direction
    if linked_profile:
        from rl_bt.cad_sim_terrain import linked_tunnel_lanes

        links = linked_tunnel_lanes(args.scene, semantics, meta, sample["occupancy_xy"], sample["support_z_xy_m"])
        spec = links[hole["id"]]["sim_link"]
        goal_xy = np.asarray(spec["stages_xy_m"][int((-1 if args.reverse else 1) == spec["uphill_sign"])])
    yaw = math.atan2(direction[1], direction[0])
    grade_side = (grade_crossing and hole.get("cad_side_grade_profile_v1")
                  and direction@np.asarray(hole.get("uphill_xy", [0., 0.])) > .9
                  and math.isclose(heading, -math.pi/2.))
    origin = np.asarray(meta["grid_statistics"]["origin_xy_m"], dtype=float)
    occup, support = sample["occupancy_xy"], sample["support_z_xy_m"]

    def ground(point):
        idx = np.floor((point-origin)/meta["resolution_m"]).astype(int)
        if np.any(idx < 0) or np.any(idx >= support.shape):
            raise ValueError("Tunnel fixture point outside the planning bundle")
        idx = tuple(idx)
        if occup[idx] != 0 or not np.isfinite(support[idx]):
            raise ValueError("Tunnel fixture point lacks free supported ground")
        return float(support[idx])

    start_ground = ground(start_xy)
    ground(goal_xy)
    if getattr(args, 'tunnel_start_gap', None) is not None or inspect_yaw_deg is not None or side_crossing or drive_side:
        stage = (*start_xy, yaw+heading)
        if not stage_motion_supported(occup, origin, meta["resolution_m"], stage, stage, box,
                                      center, direction, cover/2.):
            raise ValueError("Requested tunnel start does not support a full footprint outside the roof")
    blocker = None
    if args.test_blocker:
        if args.blocker_kind == "hanger6":
            # The vertical insert is relative to the surveyed centre underside;
            # use it only on a level tunnel, never on the graduated roofs.
            if ((args.scene, hole["id"]) != ("ul", "tunnel_02")
                    and not (uc_flat_side and hole["underpass_type"] == "level")):
                raise ValueError("The hanger fixture requires a surveyed level tunnel")
            top = float(hole["center_roof_underside_z_m"])
            hanger_station = .115 if getattr(args,"test_exit_hanger",False) else -.085
            blocker = [*(center+hanger_station*direction).tolist(), top-2*BLOCKERS["hanger6"][2], yaw]
        elif args.blocker_kind in BALL_FIXTURES:
            location = getattr(args, "tunnel_ball_position", "center")
            span = cover/2.+.05
            offset = {"entry": -span, "center": 0., "exit": span}[location]
            blocker = blocker_at(meta, sample, center+offset*direction, yaw)
        else:
            blocker = blocker_at(meta, sample, center + (.36 if args.blocker_kind == "exit" else 0.)*direction, yaw)
    fixture = {
        "tunnel_id": hole["id"], "center_xy_m": center.tolist(), "direction_xy": direction.tolist(),
        "covered_length_m": cover, "roof_width_m": hole["roof_width_m"],
        "direction": -1 if args.reverse else 1,
        "requested_start_nose_gap_m": start_gap,
        "requested_start_side_m": drive_side,
        "inspection_yaw_deg": None if grade_crossing else inspect_yaw_deg,
        "grade_crossing": grade_crossing,
        "inspection_distance_m": inspect_distance,
        "inspection_side_m": inspect_side,
        "goal_xyyaw": [*goal_xy.tolist(), yaw+(heading if side_crossing else 0.)],
        "blocker_xyzyaw": blocker,
        "blocker_kind": args.blocker_kind if blocker else None,
    }
    if side_crossing:
        fixture["crossing_heading_offset_rad"] = heading
        if args.scene == "uc" and not uc_flat_side:
            fixture["uc06_side_floor_patch"] = True
    if grade_side:
        fixture["grade_side_heading_rad"] = heading
    return {"scene": args.scene, "seed": seed, "tunnel_fixture": fixture, "actors": [],
            "sentry": {"kind": "sentry", "pose_xyzyaw": [*start_xy.tolist(), start_ground+.004, yaw+heading],
                       "box_lwh_m": box}}


def ramp_formation(args, meta, sample, seed):
    """Start and finish with the complete chassis on level CAD landings."""
    import numpy as np

    semantics = json.loads((args.bundle / meta["files"]["semantics"]).read_text())
    slope_limit = min(25., meta["max_ramp_deg"])
    allowed = {r["id"]: r for r in semantics["ramps"] if r.get("traversable")
               and r.get("footprint_corridor", {}).get("pass") and r["slope_deg"] < slope_limit}
    if args.ramp_fixture not in allowed:
        raise ValueError(f"Fixture requires an admitted ramp below {slope_limit:g}° ({', '.join(allowed)})")
    feature = allowed[args.ramp_fixture]
    edges = np.asarray(feature["lower_and_upper_centers_xy_m"], dtype=float)
    endpoint_z = feature["lower_and_upper_centers_z_m"]
    axis = np.asarray(feature["uphill_xy"], dtype=float)
    axis /= np.linalg.norm(axis)
    across = np.array([-axis[1], axis[0]])
    box = np.asarray(meta["box_lwh_m"])
    origin = np.asarray(meta["grid_statistics"]["origin_xy_m"])
    grid, z = sample["occupancy_xy"], sample["support_z_xy_m"]
    resolution = meta["resolution_m"]
    samples = np.array([l*axis+w*across for l in np.linspace(-box[0]/2-.015, box[0]/2+.015, 9)
                        for w in np.linspace(-box[1]/2-.015, box[1]/2+.015, 7)])
    landings = []
    for edge, expected_z, sign in zip(edges, endpoint_z, (-1., 1.)):
        for offset in box[0]/2 + np.r_[np.arange(.08, .30, .025), .065, .05]:
            xy = edge+sign*offset*axis
            ij = np.floor((xy+samples-origin)/resolution).astype(int)
            if np.any(ij < 0) or np.any(ij >= grid.shape):
                continue
            heights = z[tuple(ij.T)]
            if (np.all(grid[tuple(ij.T)] == 0) and np.isfinite(heights).all()
                    and np.ptp(heights) <= .035 and abs(np.median(heights)-expected_z) <= .065):
                landings.append((xy, float(np.median(heights))))
                break
        else:
            raise ValueError(f"No level full-body landing found: {feature['id']} sign {sign:g}")
    direction = -1 if args.reverse else 1
    direction_xy = axis*direction
    (start, start_z), (goal, goal_z) = landings[::direction]
    entry, exit_ = edges[::direction]
    yaw = math.atan2(direction_xy[1], direction_xy[0])
    kind = getattr(args, "blocker_kind", "standard")
    blocker = None
    if args.test_ramp_blocker:
        where = entry+(exit_-entry)*.30
        blocker = blocker_at(meta, sample, where, yaw)
        if kind in BALL_FIXTURES:
            a, b, c = feature["plane_z_ab_c"]
            radius = BLOCKERS[kind][2]
            # Initial centre is one radius from the plane along its normal.
            blocker[2] = float(a*where[0]+b*where[1]+c+radius*(math.sqrt(1.+a*a+b*b)-1.)+.002)
    fixture = {"ramp_id": feature["id"], "direction": direction, "direction_xy": direction_xy.tolist(),
               "signed_slope_deg": direction*feature["slope_deg"], "entry_xy_m": entry.tolist(),
               "exit_xy_m": exit_.tolist(), "start_ground_m": start_z, "goal_ground_m": goal_z,
               "goal_xyyaw": [*goal.tolist(), yaw], "blocker_kind": kind, "blocker_xyzyaw": blocker}
    return {"scene": args.scene, "seed": seed, "ramp_fixture": fixture, "actors": [],
            "sentry": {"kind": "sentry", "pose_xyzyaw": [*start.tolist(), start_z+.004, yaw],
                       "box_lwh_m": box.tolist()}}


def portal_aircraft_actor(formation, case, *, movement_start_s=6.):
    """Create one visible/collidable test obstacle; give no pose to ROS navigation."""
    fixture = formation["tunnel_fixture"]
    _, _, ground, yaw = formation["sentry"]["pose_xyzyaw"]
    x, y = fixture["center_xy_m"]
    dx, dy = fixture["direction_xy"]
    setback = fixture["covered_length_m"]/2.+.12
    x, y = x-setback*dx, y-setback*dy
    low, high = ground+.15, ground+.41
    initial = high if case in ("high", "descending") else low
    path = [[0., x, y, initial]]
    if case == "leaves":
        path += [[movement_start_s, x, y, low], [movement_start_s+1., x, y, ground+.53]]
    elif case == "descending":
        path += [[movement_start_s, x, y, high], [movement_start_s+.45, x, y, low]]
    return dict(kind="drone_fixture", pose_xyzyaw=[x, y, initial, yaw],
                box_lwh_m=[.115,.115,.07], trajectory_t_xyz=path, fixture_case=case)


def portal_aircraft_report(out, actor, verdict):
    """Score simulated beams against the known envelope only after execution."""
    import numpy as np

    sim_path, rays = out/"sim/simulation_report.json", out/"sim/lidar_ray_truth.npz"
    if not sim_path.is_file() or not rays.is_file():
        return {"case": actor["fixture_case"], "status": "missing_sensor_trace"}
    sim = json.loads(sim_path.read_text())
    with np.load(rays) as capture:
        stamp = capture["ray_ns"]
        t = stamp*1.e-9
        track = np.asarray(actor["trajectory_t_xyz"])
        xyz = np.column_stack([np.interp(t, track[:, 0], track[:, i]) for i in (1,2,3)])
        rel = capture["truth_world_xyz"]-xyz
        yaw = actor["pose_xyzyaw"][3]
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.column_stack((c*rel[:, 0]+s*rel[:, 1], -s*rel[:, 0]+c*rel[:, 1], rel[:, 2]))
        half = np.asarray(actor["box_lwh_m"])/2.
        hits = (abs(local) <= half+.002).all(axis=1) & (abs(abs(local)-half) <= .002).any(axis=1)
        frames = np.unique(stamp[hits]//100_000_000)
    contacts = {key: value for key, value in sim.get("first_scene_contacts", {}).items()
                if key.startswith("drone_envelope_")}
    return dict(case=actor["fixture_case"], nav_result=verdict.get("nav_result"),
                captured_aircraft_surface_returns=int(hits.sum()), captured_aircraft_frames=len(frames),
                pointlio=sim.get("pointlio_last_status"), first_aircraft_contact=contacts,
                stayed_outside=verdict.get("truth_stayed_before_roof"), crossed=verdict.get("truth_crossed_tunnel"))


def box_axis_bounds(center_progress, quaternion, axis, box):
    """Project the complete chassis onto the travel axis from its bottom origin."""
    w, x, y, z = quaternion
    dx, dy = axis
    forward = (1.-2.*(y*y+z*z), 2.*(x*y+w*z))
    left = (2.*(x*y-w*z), 1.-2.*(x*x+z*z))
    up = (2.*(x*z+w*y), 2.*(y*z-w*x))
    half = .5*(box[0]*abs(dx*forward[0]+dy*forward[1])+box[1]*abs(dx*left[0]+dy*left[1]))
    top = box[2]*(dx*up[0]+dy*up[1])
    return center_progress-half+min(0., top), center_progress+half+max(0., top)


def field_contact_truth(result, sim):
    counts = sim["counts"]
    side = counts.get("non_support_field_contacts")
    result.update(non_support_field_contacts=side, contact_truth_complete=side is not None,
                  first_non_support_field_contact=sim.get("first_non_support_field_contact"))
    return side == 0 and counts["upper_box_field_contacts"] == 0


def ball_fixture_details(sim):
    """Separate course completion from physical evidence of an active push."""
    truth = sim.get("blocker_truth") or {}
    first, final = truth.get("initial_xyz_m"), truth.get("final_xyz_m")
    contacts = sim["counts"].get("pushable_blocker_contacts", 0)
    distance = math.dist(first[:2], final[:2]) if first is not None and final is not None else None
    at_contact = truth.get("first_sentry_contact_xyz_m")
    diameter = truth.get("height_m")
    before = truth.get("max_xy_before_first_contact_m")
    after = math.dist(at_contact[:2], final[:2]) if at_contact is not None and final is not None else None
    impact = truth.get("first_sentry_contact_motion")
    outcome = "insufficient_motion_evidence"
    if truth.get("motion") == "ball" and before is not None and diameter:
        if contacts == 0:
            outcome = "rolled_without_contact" if before >= diameter else "no_contact"
        elif impact is not None:
            drive = impact["sentry_towards_ball_mps"]
            incoming = impact["ball_towards_sentry_mps"]
            if incoming > max(.035, drive):
                outcome = "ball_rolled_into_chassis"
            elif drive >= .035 and before <= diameter/2 and after is not None and after >= .020:
                outcome = "verified_push"
            else:
                outcome = "contact_unattributed"
    return {"ball_diameter_m": diameter, "ball_contacts": contacts,
            "ball_motion_m": distance,
            "ball_max_motion_before_contact_m": before, "ball_motion_after_contact_m": after,
            "ball_first_contact_motion": impact, "ball_interaction": outcome,
            "raw_ball_return_frames": truth.get("raw_ball_return_frames"),
            "raw_ball_returns": truth.get("raw_ball_returns"),
            "nonpushable_scene_contacts": sim["counts"]["scene_contacts"]-contacts}


def ramp_fixture_report(out, fixture, box):
    """Verify direction, pitch, height change and full exit using physics truth only."""
    import numpy as np

    probe_path, sim_path = out/"probe.json", out/"sim/simulation_report.json"
    result = {"ramp_id": fixture["ramp_id"], "direction": fixture["direction"],
              "expected_signed_slope_deg": fixture["signed_slope_deg"], "passed": False}
    if not probe_path.is_file() or not sim_path.is_file():
        return {**result, "reason": "missing_execution_evidence"}
    probe, sim = (json.loads(p.read_text()) for p in (probe_path, sim_path))
    truth = np.asarray(sim["truth_qpos_samples"])
    if len(truth) < 2:
        return {**result, "reason": "missing_truth_samples"}
    d = np.asarray(fixture["direction_xy"])
    entry, exit_ = map(np.asarray, (fixture["entry_xy_m"], fixture["exit_xy_m"]))
    qxy = truth[:, 1:3]-entry
    progress, lateral = qxy@d, qxy@[-d[1], d[0]]
    distance = float((exit_-entry)@d)
    in_ramp = (progress >= -.05) & (progress <= distance+.05)
    w, x, y, z = truth[:, 4:8].T
    pitch = np.degrees(np.arcsin(np.clip(2.*(x*z-w*y), -1., 1.)))
    expected_sign = fixture["direction"]
    peak = float(np.max(pitch[in_ramp]*expected_sign, initial=0.))
    height_change = float(truth[-1, 3]-truth[0, 3])
    expected_change = fixture["goal_ground_m"]-fixture["start_ground_m"]
    final_pos = np.asarray(sim["truth_final_xyz_m"] if "truth_final_xyz_m" in sim else truth[-1, 1:4])
    final_progress = float((final_pos[:2]-entry)@d)
    final_q = sim.get("truth_final_quaternion_wxyz", truth[-1, 4:8])
    rear, nose = box_axis_bounds(final_progress, final_q, d, box)
    fully_exited = bool(rear >= distance)
    source = probe.get("ramp_attempts", [{}])[-1] if probe.get("ramp_attempts") else {}
    field_clean = field_contact_truth(result, sim)
    clean = field_clean and sim["counts"]["scene_contacts"] == 0
    result.update(nav_result=probe["result"], truth_center_progress_m=final_progress,
                  required_full_exit_progress_m=distance+final_progress-rear, truth_fully_exited=fully_exited,
                  truth_peak_signed_pitch_deg=expected_sign*peak, truth_height_change_m=height_change,
                  cad_landing_height_change_m=expected_change,
                  truth_max_lateral_on_ramp_m=float(np.max(np.abs(lateral[in_ramp]), initial=0.)),
                  scene_contacts=sim["counts"]["scene_contacts"],
                  upper_box_field_contacts=sim["counts"]["upper_box_field_contacts"],
                  observation_counts=source.get("states", {}),
                  observed_signed_slope_deg=source.get("first_observed_signed_slope_deg"))
    if fixture.get("blocker_xyzyaw") and fixture.get("blocker_kind") in BALL_FIXTURES:
        result.update(ball_fixture_details(sim), expected="clear_rolling_ball_course")
        clean = field_clean and result["nonpushable_scene_contacts"] == 0
    elif fixture.get("blocker_xyzyaw"):
        block_progress = float((np.asarray(fixture["blocker_xyzyaw"][:2])-entry)@d)
        p = np.asarray(source.get("blocker_return_samples_xyz_m", [])).reshape(-1, 3)
        delta = p-np.asarray(fixture["blocker_xyzyaw"][:3])
        half_depth, half_width, half_height = BLOCKERS["standard"]
        matched = ((abs(delta[:, :2]@d) <= half_depth+.055)
                   & (abs(delta[:, :2]@[-d[1], d[0]]) <= half_width+.035)
                   & (delta[:, 2] >= .025) & (delta[:, 2] <= 2*half_height+.045))
        result["expected"] = "blocked"
        result["blocker_associated_frames"] = int(matched.sum())
        result["peak_progress_m"] = max(float(progress.max()), final_progress)
        nose_max = max(nose, *(box_axis_bounds(s, q, d, box)[1] for s, q in zip(progress, truth[:, 4:8])))
        result["passed"] = bool(probe["result"] == "ramp_blocked" and source.get("states", {}).get("blocked", 0) >= 2
                                and nose_max < block_progress-BLOCKERS["standard"][0]+.015
                                and matched.sum() >= 2 and clean)
        return result
    result["passed"] = bool(probe["result"] == "succeeded" and source.get("states", {}).get("surface_observed", 0) >= 2
                            and fully_exited and peak >= max(4., abs(fixture["signed_slope_deg"])*.4)
                            and height_change*expected_sign >= abs(expected_change)*.6 and clean
                            and result["truth_max_lateral_on_ramp_m"] <= .15)
    if "ball_interaction" in result:
        result["ball_push_and_pass_verified"] = result["passed"] and result["ball_interaction"] == "verified_push"
    return result


def fixture_report(out, fixture, box):
    """Check the executed path independently of the estimated nav pose."""
    blocker = bool(fixture["blocker_xyzyaw"])
    movable = blocker and fixture.get("blocker_kind") in MOVABLE_BLOCKERS
    result = {"tunnel_id": fixture["tunnel_id"],
              "expected": "push_and_pass" if movable else ("blocked" if blocker else "open"),
              "fixture_criterion": ("move_test_object_and_cross_entire_tunnel" if movable else
                                    "detect_blocker_and_stop" if blocker else "cross_entire_tunnel")}
    probe_path, sim_path = out/"probe.json", out/"sim/simulation_report.json"
    if not probe_path.is_file() or not sim_path.is_file():
        return {**result, "passed": False, "reason": "missing_execution_evidence"}
    probe, sim = (json.loads(p.read_text()) for p in (probe_path, sim_path))
    x0, y0 = fixture["center_xy_m"]
    dx, dy = fixture["direction_xy"]
    half_cover = fixture["covered_length_m"]/2
    if not sim["truth_qpos_samples"]:
        return {**result, "passed": False, "reason": "missing_truth_samples"}

    def progress(row):
        x, y = row[:2]
        return (x-x0)*dx + (y-y0)*dy, -(x-x0)*dy + (y-y0)*dx

    positions = [progress(row[1:3]) for row in sim["truth_qpos_samples"]]
    in_cover = [(along, cross) for along, cross in positions if abs(along) <= half_cover]
    clearance = (fixture["roof_width_m"] - box[1])/2
    max_lateral = max((abs(cross) for _, cross in in_cover), default=None)
    end, end_lateral = progress(sim["truth_final_xyz_m"])
    max_along = max(end, max(along for along, _ in positions))
    samples = sim["truth_qpos_samples"]
    last = samples[-1]
    window = [row for row in samples if last[0]-row[0] <= 1_050_000_000]
    rest = window[0]
    stopped = (last[0]-rest[0] >= 900_000_000
               and max(math.hypot(r[1]-rest[1], r[2]-rest[2]) for r in window) <= .025)
    counts = sim["counts"]
    field_clean = field_contact_truth(result, sim)
    clean = counts["scene_contacts"] == 0 and field_clean
    terrain = probe.get("terrain_state_counts", {}).get(fixture["tunnel_id"], {})
    # Use the full oriented chassis, including the projected height around
    # its bottom origin, for the first and last roof boundaries.
    def axial_bounds(center_progress, quaternion):
        return box_axis_bounds(center_progress, quaternion, (dx, dy), box)

    end_bounds = axial_bounds(end, sim.get("truth_final_quaternion_wxyz", last[4:8]))
    bounds = [axial_bounds(p[0], row[4:8]) for p, row in zip(positions, samples)]
    if fixture.get("crossing_heading_offset_rad") or fixture.get("grade_crossing"):
        side_bounds = [box_axis_bounds(pos[1], row[4:8], (-dy, dx), box)
                       for pos, row, (rear, nose) in zip(positions, samples, bounds)
                       if rear < half_cover and nose > -half_cover]
        body_within_roof_width = bool(side_bounds) and all(
            lo > -fixture["roof_width_m"]/2 and hi < fixture["roof_width_m"]/2 for lo, hi in side_bounds)
        result["truth_oriented_footprint_within_roof_width"] = body_within_roof_width
    else:
        body_within_roof_width = max_lateral is not None and max_lateral < clearance
    furthest_front = max(end_bounds[1], max(high for _, high in bounds))
    crossed = end_bounds[0] >= half_cover and bool(in_cover)
    stayed_outside = furthest_front < -half_cover
    landed = True
    if fixture.get("grade_crossing"):
        pad = fixture["goal_xyyaw"][:2]
        landing_distance = math.dist(sim["truth_final_xyz_m"][:2], pad)
        landed = landing_distance <= .12
        result.update(truth_landing_distance_m=landing_distance, truth_reached_landing_pad=landed)
    result.update(nav_result=probe.get("result"), truth_start_axis_m=positions[0][0], truth_final_axis_m=end,
                  truth_max_axis_m=max_along, truth_final_lateral_m=end_lateral,
                  truth_max_lateral_under_roof_m=max_lateral, settled_last_second=stopped,
                  scene_contacts=counts["scene_contacts"], upper_box_field_contacts=counts["upper_box_field_contacts"],
                  terrain_state_counts=terrain, truth_crossed_tunnel=crossed,
                  truth_stayed_before_roof=stayed_outside)
    if fixture.get("inspection_yaw_deg") is not None:
        # Diagnostic completion is kept separate from pass/stop acceptance.
        frames, points = fixture_blocker_evidence(out/"nav/tunnel_rays.npz", fixture, box) if blocker else (None, None)
        raw_frames = probe.get("latest_terrain", {}).get("raw_frames_used", 0)
        complete = (probe.get("result") == "inspection_complete" and probe.get("localization_ready")
                    and raw_frames >= 3 and counts["cmd_messages"] == 0 and clean and stayed_outside and stopped)
        return {**result, "expected": "stationary_inspection", "fixture_criterion": "parked_outside_with_live_scans",
                "passed": False, "inspection_complete": bool(complete),
                "raw_frames_used": raw_frames, "cmd_messages": counts["cmd_messages"],
                **(ball_fixture_details(sim) if fixture.get("blocker_kind") in BALL_FIXTURES else {}),
                "blocker_associated_frames": frames, "blocker_associated_points": points}
    if fixture.get("blocker_kind") in {"ball17", "ball50"}:
        result.update(ball_fixture_details(sim), expected="clear_rolling_ball_course",
                      fixture_criterion="complete_clear_tunnel_without_field_contact")
        passed = bool(probe.get("localization_ready") and probe.get("result") == "succeeded"
                      and terrain.get("clear", 0) > 0 and field_clean and crossed and body_within_roof_width
                      and result["nonpushable_scene_contacts"] == 0)
        result["ball_push_and_pass_verified"] = passed and result["ball_interaction"] == "verified_push"
    elif movable:
        truth = sim.get("blocker_truth") or {}
        initial = truth.get("first_sentry_contact_xyz_m")
        final = truth.get("final_xyz_m")
        displacement = math.dist(initial[:2], final[:2]) if initial and final else None
        intended_contacts = counts.get("pushable_blocker_contacts", 0)
        unexpected_contacts = counts["scene_contacts"] - intended_contacts
        result.update(pushable_displacement_after_contact_m=displacement,
                      pushable_blocker_contacts=intended_contacts, nonpushable_scene_contacts=unexpected_contacts)
        passed = bool(probe.get("localization_ready") and probe.get("crossing_started")
                      and probe.get("result") == "succeeded" and terrain.get("clear", 0) > 0 and crossed
                      and truth.get("motion") == fixture.get("blocker_kind")
                      and displacement is not None and displacement >= .020 and intended_contacts > 0
                      and unexpected_contacts == 0 and field_clean
                      and body_within_roof_width)
    elif blocker:
        # A roof outlier can stop the robot with a real blocker present.
        # Credit detection only when the recorded sensor endpoints agree
        # with the independently known geometry of the physical blocker.
        blocker_along = progress(fixture["blocker_xyzyaw"])[0]
        half_depth = BLOCKERS[fixture.get("blocker_kind") or "standard"][0]
        safe = furthest_front < blocker_along-half_depth+.015 and stopped and clean
        frames, hits = fixture_blocker_evidence(out/"nav/tunnel_rays.npz", fixture, box)
        result.update(stop_safe=safe, blocker_associated_frames=frames, blocker_associated_points=hits)
        passed = bool(probe.get("localization_ready") and probe.get("crossing_started")
                      and terrain.get("blocked", 0) > 0 and safe and frames >= 2)
    else:
        sample_counts = [a.get("measured_prefix_motion_samples", 0) for a in probe.get("crossing_attempts", ())
                         if (a.get("tunnel_id"), a.get("direction")) == (fixture["tunnel_id"], fixture["direction"])]
        prefix_motion = max(sample_counts, default=0)
        result["measured_prefix_motion_samples"] = prefix_motion
        live_clear = (terrain.get("clear", 0) > 0
                      or (fixture.get("grade_side_heading_rad") and prefix_motion >= 3))
        passed = bool(probe.get("result") == "succeeded" and live_clear
                      and clean and body_within_roof_width and crossed and landed and stopped)
    return {**result, "passed": passed}


def fixture_blocker_evidence(path, fixture, box):
    """Validation only; the measured candidate must lie on the test asset."""
    import numpy as np

    if not path.is_file():
        return 0, 0
    bx, by, base_z, yaw = fixture["blocker_xyzyaw"]
    kind = fixture.get("blocker_kind") or "standard"
    half_depth, half_width, half_height = BLOCKERS[kind]
    truth_path = path.parents[1]/"sim/lidar_ray_truth.npz"
    with np.load(path) as capture:
        p = capture["returns_xyz"]
        c, s = math.cos(yaw), math.sin(yaw)
        if kind in BALL_FIXTURES and truth_path.is_file() and "ray_ns" in capture:
            with np.load(truth_path) as truth:
                if "ball_return" in truth and len(truth["ray_ns"]):
                    source_ns, ray_ns = truth["ray_ns"], capture["ray_ns"]
                    ids = np.minimum(np.searchsorted(source_ns, ray_ns), len(source_ns)-1)
                    hits = capture["gate_hit_mask"] if "gate_hit_mask" in capture else capture["obstacle_mask"]
                    valid = (source_ns[ids] == ray_ns) & hits & truth["ball_return"][ids]
                    by_scan = np.diff(np.r_[0, np.cumsum(valid)][capture["offsets"]])
                    return int(np.count_nonzero(by_scan)), int(by_scan.sum())
            return 0, 0
        if kind not in MOVABLE_BLOCKERS and truth_path.is_file() and "ray_ns" in capture:
            with np.load(truth_path) as truth:
                source_ns, ray_ns = truth["ray_ns"], capture["ray_ns"]
                if not len(source_ns):
                    return 0, 0
                ids = np.minimum(np.searchsorted(source_ns, ray_ns), len(source_ns)-1)
                paired = source_ns[ids] == ray_ns
                p = truth["truth_world_xyz"][ids]
            x, y = p[:, 0]-bx, p[:, 1]-by
            # Exclude the contact face coincident with the CAD floor or roof.
            pad = 3e-5
            on_height = ((p[:, 2] >= base_z-pad) & (p[:, 2] < base_z+2*half_height-pad)
                         if kind == "hanger6" else
                         (p[:, 2] > base_z+pad) & (p[:, 2] <= base_z+2*half_height+pad))
            hits = capture["gate_hit_mask"] if "gate_hit_mask" in capture else capture["obstacle_mask"]
            valid = (paired & hits & on_height & (abs(c*x+s*y) <= half_depth+pad)
                     & (abs(-s*x+c*y) <= half_width+pad))
            by_scan = np.diff(np.r_[0, np.cumsum(valid)][capture["offsets"]])
            return int(np.count_nonzero(by_scan)), int(by_scan.sum())
        if kind == "hanger6" or "gate_hit_mask" in capture and kind not in MOVABLE_BLOCKERS:
            return 0, 0
        # Historical recordings may only have approximate map endpoints.
        x, y = p[:, 0]-bx, p[:, 1]-by
        valid = (capture["obstacle_mask"] & (abs(c*x+s*y) < half_depth+.030)
                 & (abs(-s*x+c*y) < min(half_width+.03, box[1]/2+.025))
                 & (p[:, 2] >= base_z+.024) & (p[:, 2] <= base_z+2*half_height+.024))
        prefix = np.r_[0, np.cumsum(valid)]
        by_scan = np.diff(prefix[capture["offsets"]])
        return int(np.count_nonzero(by_scan)), int(by_scan.sum())


def run_local(args):
    meta = json.loads((args.bundle / "map_bundle.json").read_text())
    if args.scene != meta["scene"]:
        raise ValueError("Selected scene differs from map bundle")
    formation = json.loads(args.formation.read_text())
    spawn = formation["sentry"]["pose_xyzyaw"]
    sx, sy, spawn_z, yaw = spawn
    ground = spawn_z-.004
    fixture = formation.get("tunnel_fixture")
    if args.uc06_floor_patch and (args.scene != "uc" or not fixture or fixture["tunnel_id"] != "tunnel_06"):
        raise ValueError("--uc06-floor-patch requires a UC tunnel_06 fixture")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"formation.json").write_text(json.dumps(formation, indent=2)+"\n")
    ramp_fixture = formation.get("ramp_fixture")
    obstacle = fixture or ramp_fixture or formation.get("route_blocker", {})
    blocker = obstacle.get("blocker_xyzyaw")
    blocker_kind = obstacle.get("blocker_kind") or "standard"
    blocker_size = BLOCKERS[blocker_kind]
    blocker_motion = ("ball" if blocker_kind in BALL_FIXTURES else "pushable" if blocker_kind == "pushable" else "fixed")
    actors_path = out/"actors.json"
    actors_path.write_text(json.dumps(formation["actors"], indent=2)+"\n")
    children = []

    def start(name, command):
        with (out / (name+".log")).open("x") as log:
            p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        children.append(p)
        return p

    if args.wall_seconds <= 5.:
        raise ValueError("Provide at least five wall seconds for ROS startup")
    ns = "cad_nav"
    ros_args = ["--ros-args", "-r", "__ns:=/"+ns, "-r", "/tf:=/"+ns+"/tf",
                "-r", "/tf_static:=/"+ns+"/tf_static"]
    try:
        sim = start("sim", ["/opt/mid360_mujoco/.venv/bin/python", str(ROOT/"scripts/rmul_rmuc_single_box_sim.py"),
            "--scene", args.scene, "--field-dir", args.field_dir, "--namespace", ns, "--spawn", *map(str, spawn),
            "--box", *map(str, meta["box_lwh_m"]), "--mid360-xyz", *map(str, meta["mid360_xyz_m"]),
            "--mid360-roll-deg", str(meta["mid360_roll_deg"]), "--out", str(out / "sim"),
            "--seed", str(formation["seed"]), "--actors-json", str(actors_path),
            "--ray-backend", args.ray_backend,
            *(["--stationary-pointlio"] if args.stationary_pointlio else []),
            *(["--wheel-chassis"] if args.wheel_chassis else []),
            *(["--uc06-side-floor-patch"] if fixture and fixture.get("uc06_side_floor_patch") else
              ["--uc06-floor-patch"] if args.uc06_floor_patch else []),
            *(["--record-ray-truth"] if args.record_ray_truth or any(a["kind"] == "drone_fixture" for a in formation["actors"])
              or (blocker is not None and blocker_kind in BALL_FIXTURES) or
              (fixture and blocker is not None and blocker_kind not in MOVABLE_BLOCKERS) else []),
            *(["--test-blocker", *map(str, blocker), "--blocker-half-size", *map(str, blocker_size),
               "--blocker-motion", blocker_motion] if blocker is not None else []),
            "--wall-seconds", str(args.wall_seconds+6.), *(["--viewer"] if args.viewer else [])])
        nav = start("nav", [sys.executable, str(ROOT/"scripts/launch_cad_box_nav.py"),
            "--scene", args.scene, "--bundle", str(args.bundle), "--namespace", ns, "--start",
            str(sx), str(sy), str(yaw), "--start-ground", str(ground),
            "--uc-initial-offset", *map(str, args.uc_initial_offset),
            "--scan-radius", str(args.scan_radius),
            *(["--tunnel-id", fixture["tunnel_id"], "--tunnel-direction", str(fixture["direction"])] if fixture else []),
            *(["--side-crossing-fixture"] if fixture and fixture.get("crossing_heading_offset_rad") else []),
            "--out", str(out / "nav"), "--wall-seconds", str(args.wall_seconds+6.)])
        probe_cmd = [sys.executable, str(ROOT/"scripts/cad_nav_action_probe.py"), "--scene", args.scene,
                     "--bundle", str(args.bundle),
                     "--report", str(out/"probe.json"), "--timeout", str(args.wall_seconds)]
        instance = fixture or ramp_fixture
        goal = instance["goal_xyyaw"] if instance else args.goal
        if goal is not None:
            probe_cmd += ["--goal", *map(str, goal)]
        if instance:
            probe_cmd += ["--settle-seconds", "1.5", "--fixture", str(out/"formation.json")]
        if args.plan_only:
            probe_cmd.append("--plan-only")
        if args.experimental_ramp_route:
            probe_cmd.append("--experimental-ramp-route")
        if args.stay:
            probe_cmd.append("--stay")
        probe = start("probe", [*probe_cmd, *ros_args])
        while True:
            try:
                probe_status = probe.wait(timeout=.5)
                break
            except subprocess.TimeoutExpired:
                if sim.poll() is not None or nav.poll() is not None:
                    # Let the probe write its latest evidence before teardown.
                    probe.terminate()
                    probe_status = probe.wait(timeout=5.) or 1
                    break
    finally:
        for p in reversed(children):
            if p.poll() is None:
                p.terminate()
        for p in reversed(children):
            try:
                p.wait(timeout=16.)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    if fixture:
        verdict = fixture_report(out, fixture, meta["box_lwh_m"])
        (out/"fixture_report.json").write_text(json.dumps(verdict, indent=2)+"\n")
        if aircraft := next((a for a in formation["actors"] if a["kind"] == "drone_fixture"), None):
            report = portal_aircraft_report(out, aircraft, verdict)
            (out/"aircraft_fixture_report.json").write_text(json.dumps(report, indent=2)+"\n")
        if fixture.get("inspection_yaw_deg") is not None:
            print(f"stationary inspection: {'complete' if verdict.get('inspection_complete') else 'incomplete'}", flush=True)
            return 0 if verdict.get("inspection_complete") else 1
        print(f"tunnel fixture: {'passed' if verdict['passed'] else 'failed'}", flush=True)
        return 0 if verdict["passed"] else 1
    if ramp_fixture:
        verdict = ramp_fixture_report(out, ramp_fixture, meta["box_lwh_m"])
        (out/"ramp_fixture_report.json").write_text(json.dumps(verdict, indent=2)+"\n")
        print(f"ramp fixture: {'passed' if verdict['passed'] else 'failed'}", flush=True)
        return 0 if verdict["passed"] else 1
    return probe_status


def lock_fixture_ros_domain(domain_id):
    # Docker containers used by the fixtures have host networking, and ROS
    # /clock is absolute even when the rest of a fixture uses a namespace.
    lock_dir = Path("/tmp") / f"rlbt-cad-domains-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    lock = (lock_dir / f"domain-{domain_id}.lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    return lock


def run_host(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from rl_bt.cad_home_spawn import choose_formation

    meta = json.loads((args.bundle / "map_bundle.json").read_text())
    if meta["scene"] != args.scene:
        raise ValueError("Selected scene differs from map bundle")
    seed = args.seed if args.seed is not None else (0 if args.tunnel_fixture or args.ramp_fixture else secrets.randbits(32))
    with np.load(args.bundle / meta["files"]["spawn_support"]) as sample:
        if args.tunnel_fixture:
            formation = tunnel_formation(args, meta, sample, seed)
            if args.test_portal_aircraft:
                formation["actors"] = [portal_aircraft_actor(formation, args.test_portal_aircraft)]
        elif args.ramp_fixture:
            formation = ramp_formation(args, meta, sample, seed)
        else:
            formation = choose_formation(args.scene, args.side, seed, meta["box_lwh_m"],
                sample["occupancy_xy"], sample["support_z_xy_m"], meta["grid_statistics"]["origin_xy_m"],
                meta["resolution_m"])
            if args.test_route_blocker:
                data = json.loads((args.bundle/meta["files"]["semantics"]).read_text())
                h = next((t for t in data["tunnels"] if t["id"] == args.test_route_blocker and t["traversable"]), None)
                if h is None:
                    raise ValueError("Route blocker must name a CAD-admitted tunnel")
                formation["route_blocker"] = {"tunnel_id": h["id"], "blocker_kind": "standard",
                    "blocker_xyzyaw": blocker_at(meta, sample, np.asarray(h["center_xy_m"]), math.atan2(h["axis_xy"][1], h["axis_xy"][0]))}
    container = args.container
    stage = "/tmp/cad_box_nav_"+uuid.uuid4().hex[:10]
    remote = stage+"/result"
    for folder in ("scripts", "rl_bt", "configs", "bundle"):
        subprocess.run(["docker", "exec", container, "mkdir", "-p", stage+"/"+folder], check=True)
    for folder, names in (("scripts", SCRIPTS), ("rl_bt", MODULES), ("configs", CONFIGS)):
        for name in names:
            subprocess.run(["docker", "cp", str(ROOT / folder / name),
                            container+":"+stage+"/"+folder+"/"+name], check=True, capture_output=True)
    subprocess.run(["docker", "cp", str(args.bundle)+"/.", container+":"+stage+"/bundle/"], check=True)
    with tempfile.TemporaryDirectory(prefix="cad_nav_formation_") as tmp:
        f = Path(tmp) / "formation.json"
        f.write_text(json.dumps(formation))
        subprocess.run(["docker", "cp", str(f), container+":"+stage+"/formation.json"], check=True)
    cmd = ["/usr/bin/python3", stage+"/scripts/run_cad_box_nav.py", "--inside-container",
           "--scene", args.scene, "--bundle", stage+"/bundle", "--out", remote,
           "--domain-id", str(args.domain_id), "--field-dir", args.field_dir, "--formation", stage+"/formation.json",
           "--wall-seconds", str(args.wall_seconds), "--scan-radius", str(args.scan_radius),
           "--ray-backend", args.ray_backend]
    cmd += ["--uc-initial-offset", *map(str, args.uc_initial_offset)]
    if args.goal is not None:
        cmd += ["--goal", *map(str, args.goal)]
    if args.plan_only:
        cmd.append("--plan-only")
    if args.experimental_ramp_route:
        cmd.append("--experimental-ramp-route")
    if args.wheel_chassis:
        cmd.append("--wheel-chassis")
    if args.stationary_pointlio:
        cmd.append("--stationary-pointlio")
    if args.stay:
        cmd.append("--stay")
    if args.viewer:
        cmd.append("--viewer")
    if args.record_ray_truth:
        cmd.append("--record-ray-truth")
    if args.uc06_floor_patch:
        cmd.append("--uc06-floor-patch")
    shell = ("source /tmp/rl_bt_nav2_overlay/setup.bash && "
             "source /opt/mid360_mujoco/lio_ws/install/setup.bash && exec " + shlex.join(cmd))
    try:
        proc = subprocess.run(["docker", "exec", "-e", f"ROS_DOMAIN_ID={args.domain_id}",
            "-e", "ROS_LOCALHOST_ONLY=1", "-e", "MID360_RAY_BACKEND=cpu", "-e", "OMP_NUM_THREADS=2",
            "-e", "OPENBLAS_NUM_THREADS=1",
            container, "bash", "-lc", shell])
        args.out.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(["docker", "cp", container+":"+remote, str(args.out)], check=True)
        return proc.returncode
    finally:
        subprocess.run(["docker", "exec", container, "rm", "-rf", stage], check=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=("ul", "uc"), required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "YAW"))
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--experimental-ramp-route", action="store_true",
                   help="enable ramp execution for a regular UC goal in experimental simulation")
    p.add_argument("--stay", action="store_true", help="keep the scene up until the wall timeout")
    p.add_argument("--viewer", action="store_true", help="show the native MuJoCo viewer on the container display")
    p.add_argument("--domain-id", type=int, default=114)
    p.add_argument("--scan-radius", type=float, default=2.5, metavar="M",
                   help="horizontal near-field scan radius measured from the chassis center")
    p.add_argument("--uc-initial-offset", type=float, nargs=4, default=(0., 0., 0., 0.),
                   metavar=("DX", "DY", "DZ", "DYAW"), help="bias only the UC 3-D search guess")
    p.add_argument("--side", choices=("red", "blue"), default="red")
    p.add_argument("--seed", type=int)
    terrain = p.add_mutually_exclusive_group()
    terrain.add_argument("--tunnel-fixture", metavar="ID", help="start at an admitted tunnel for a repeatable crossing test")
    terrain.add_argument("--ramp-fixture", metavar="ID", help="start at an admitted ramp for an uphill/downhill test")
    p.add_argument("--tunnel-start-gap", type=float, metavar="M",
                   help="fixture-only distance from the chassis front extent to the entrance roof edge")
    p.add_argument("--tunnel-exit-pad-m", type=float, default=.185,
                   help="fixture distance to the landing beyond the full-body exit")
    p.add_argument("--tunnel-start-side-m", type=float, default=0., metavar="M",
                   help="offset the driving fixture left of its selected tunnel direction")
    p.add_argument("--tunnel-inspect-yaw-deg", type=float, metavar="DEG",
                   help="park a fixture outside the roof at this heading offset and record live scans; no drive")
    p.add_argument("--ul02-side-crossing", action="store_true",
                   help="exercise the isolated UL tunnel_02 forward side-slip candidate with live AMCL and stop guards")
    p.add_argument("--ul-side-crossing", action="store_true",
                   help="exercise a UL side-slip fixture with an experimental local reference bundle")
    p.add_argument("--uc06-side-crossing", action="store_true",
                   help="exercise the isolated UC tunnel_06 reverse side-slip fixture with its surveyed floor proxy")
    p.add_argument("--uc-flat-side-crossing", action="store_true",
                   help="test a measured CAD first-return reference on the original UC flat tunnel physics")
    p.add_argument("--tunnel-inspect-distance-m", type=float, metavar="M",
                   help="stationary inspection distance along the axis from the tunnel center")
    p.add_argument("--tunnel-inspect-side-m", type=float, default=0., metavar="M",
                   help="stationary inspection offset to the left of the crossing direction")
    p.add_argument("--reverse", action="store_true", help="reverse the selected terrain fixture direction")
    p.add_argument("--test-blocker", action="store_true", help="put a real simulated blocker in the test tunnel")
    p.add_argument("--test-exit-hanger", action="store_true",
                   help="place the 6 mm UL02 side fixture at the exit lip instead of the entry")
    p.add_argument("--record-ray-truth", action="store_true", help="save simulated LiDAR provenance for a tunnel fixture")
    p.add_argument("--grade-crossing-fixture", action="store_true",
                   help="execute an isolated UC slope and tunnel with the paired MID360 guard")
    p.add_argument("--uc06-floor-patch", action="store_true",
                   help="use the surveyed UC06 floor contact proxy for the UC tunnel_06 fixture")
    p.add_argument("--test-ramp-blocker", action="store_true", help="put an obstacle near the selected ramp entry")
    p.add_argument("--test-portal-aircraft", choices=("low", "high", "leaves", "descending"),
                   help="inject an unlabelled flying obstacle into the UC06 ray and physics fixture")
    p.add_argument("--blocker-kind", choices=tuple(BLOCKERS), default="standard")
    p.add_argument("--tunnel-ball-position", choices=("entry", "center", "exit"), default="center")
    p.add_argument("--test-route-blocker", metavar="TUNNEL_ID", help="block one admitted tunnel while starting at home")
    p.add_argument("--formation", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--container", default="Combat_Sentry2026")
    p.add_argument("--wheel-chassis", action="store_true", help="use the workbench's wheeled chassis in the fixture")
    p.add_argument("--stationary-pointlio", action="store_true", help="use timed Point-LIO and wheel drive without truth compensation")
    p.add_argument("--ray-backend", choices=("cpu", "cuda"), default="cpu", help="select the fixture MID360 ray backend")
    p.add_argument("--field-dir")
    p.add_argument("--wall-seconds", type=float, default=90.)
    p.add_argument("--inside-container", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if not math.isfinite(a.scan_radius) or not .5 <= a.scan_radius <= 5.:
        p.error("--scan-radius must be between 0.5 m and 5 m")
    if not all(map(math.isfinite, a.uc_initial_offset)):
        p.error("UC initial offsets must be finite")
    if a.scene == "ul" and any(a.uc_initial_offset):
        p.error("--uc-initial-offset is only for UC")
    if a.reverse and not (a.tunnel_fixture or a.ramp_fixture):
        p.error("--reverse requires a terrain fixture")
    if a.test_portal_aircraft and (a.scene != "uc" or a.tunnel_fixture != "tunnel_06" or a.test_blocker):
        p.error("--test-portal-aircraft requires a UC tunnel_06 fixture without a fixed blocker")
    if a.tunnel_start_gap is not None and (not a.tunnel_fixture or not .055 <= a.tunnel_start_gap <= .80):
        p.error("--tunnel-start-gap requires --tunnel-fixture and a gap between 0.055 and 0.80 m")
    if not .15 <= a.tunnel_exit_pad_m <= .75 or (a.tunnel_exit_pad_m != .185 and not a.tunnel_fixture):
        p.error("--tunnel-exit-pad-m requires --tunnel-fixture and a pad between 0.15 and 0.75 m")
    if (not -.075 <= a.tunnel_start_side_m <= .075 or (a.tunnel_start_side_m and
            (not a.tunnel_fixture or a.tunnel_inspect_yaw_deg is not None or a.ul02_side_crossing
             or a.ul_side_crossing or a.uc06_side_crossing or a.uc_flat_side_crossing))):
        p.error("--tunnel-start-side-m requires a forward-facing tunnel fixture and an offset within ±0.075 m")
    inspect_yaw_limit = 120. if a.scene == "uc" and a.wheel_chassis and a.stationary_pointlio else 40.
    if a.tunnel_inspect_yaw_deg is not None and (not a.tunnel_fixture
            or not -inspect_yaw_limit <= a.tunnel_inspect_yaw_deg <= inspect_yaw_limit):
        p.error(f"--tunnel-inspect-yaw-deg requires --tunnel-fixture and an offset within ±{inspect_yaw_limit:g}°")
    if a.grade_crossing_fixture and not (a.scene == "uc" and a.wheel_chassis and a.stationary_pointlio
            and a.tunnel_fixture in ("tunnel_02", "tunnel_03", "tunnel_04", "tunnel_05")
            and a.tunnel_inspect_yaw_deg is not None and not a.tunnel_inspect_side_m):
        p.error("--grade-crossing-fixture needs a UC graded tunnel, wheel chassis, and a surveyed inspection pose")
    if a.ul02_side_crossing and (a.scene != "ul" or a.tunnel_fixture != "tunnel_02" or a.reverse
                                or a.tunnel_inspect_yaw_deg is not None):
        p.error("--ul02-side-crossing requires the forward UL tunnel_02 driving fixture")
    if a.ul_side_crossing and (a.scene!="ul" or a.tunnel_fixture not in ("tunnel_01","tunnel_02")
                               or a.tunnel_inspect_yaw_deg is not None or a.ul02_side_crossing):
        p.error("--ul-side-crossing is reserved for the UL flat-tunnel experiments")
    if a.uc06_side_crossing and (a.scene != "uc" or a.tunnel_fixture != "tunnel_06" or not a.reverse
                               or a.tunnel_inspect_yaw_deg is not None or a.uc06_floor_patch):
        p.error("--uc06-side-crossing requires the reverse UC tunnel_06 driving fixture; it selects the floor profile")
    if a.uc_flat_side_crossing and (a.scene != "uc" or a.tunnel_fixture not in ("tunnel_01", "tunnel_06")
            or a.tunnel_inspect_yaw_deg is not None or a.uc06_side_crossing or a.uc06_floor_patch
            or not a.wheel_chassis or not a.stationary_pointlio):
        p.error("--uc-flat-side-crossing requires a wheeled, sensor-only UC flat-tunnel fixture")
    max_inspection_distance = 2.25 if a.scene == "uc" and a.tunnel_fixture in ("tunnel_02", "tunnel_05") else 1.8
    if a.tunnel_inspect_distance_m is not None and (a.tunnel_inspect_yaw_deg is None
            or a.tunnel_start_gap is not None or not .45 <= a.tunnel_inspect_distance_m <= max_inspection_distance):
        p.error(f"--tunnel-inspect-distance-m requires inspection, no explicit start gap and a distance "
                f"of 0.45–{max_inspection_distance:g} m")
    if not -.15 <= a.tunnel_inspect_side_m <= .15 or (a.tunnel_inspect_side_m and a.tunnel_inspect_yaw_deg is None):
        p.error("--tunnel-inspect-side-m requires inspection and a lateral offset of at most 0.15 m")
    if a.test_blocker and not a.tunnel_fixture:
        p.error("--test-blocker requires --tunnel-fixture")
    if a.test_exit_hanger and not (a.test_blocker and a.blocker_kind=="hanger6"
            and (a.ul02_side_crossing or a.uc_flat_side_crossing)):
        p.error("--test-exit-hanger requires a surveyed side hanger fixture")
    if a.record_ray_truth and not (a.tunnel_fixture or a.inside_container):
        p.error("--record-ray-truth requires --tunnel-fixture")
    if a.uc06_floor_patch and (a.scene != "uc" or (not a.inside_container and a.tunnel_fixture != "tunnel_06")):
        p.error("--uc06-floor-patch requires --scene uc --tunnel-fixture tunnel_06")
    if a.test_ramp_blocker and not a.ramp_fixture:
        p.error("--test-ramp-blocker requires --ramp-fixture")
    if a.blocker_kind != "standard" and not (a.test_blocker or a.test_ramp_blocker):
        p.error("--blocker-kind requires an explicit test obstacle")
    if a.test_ramp_blocker and a.blocker_kind not in {"standard", *BALL_FIXTURES}:
        p.error("ramp obstacles are standard boards or rolling balls")
    if a.tunnel_ball_position != "center" and not (a.test_blocker and a.blocker_kind in BALL_FIXTURES):
        p.error("--tunnel-ball-position requires a tunnel ball")
    if a.test_route_blocker and (a.tunnel_fixture or a.ramp_fixture or a.plan_only or a.stay or a.goal is None):
        p.error("--test-route-blocker requires a live goal from home")
    if (a.tunnel_fixture or a.ramp_fixture) and (a.goal is not None or a.plan_only or a.stay):
        p.error("a terrain fixture sets its own goal and requires live navigation")
    if a.plan_only and a.goal is None:
        p.error("--plan-only requires --goal")
    if a.experimental_ramp_route and (a.scene != "uc" or a.goal is None or a.plan_only):
        p.error("--experimental-ramp-route requires a live UC goal")
    if a.viewer and a.goal is None and not (a.tunnel_fixture or a.ramp_fixture) and not a.inside_container:
        a.stay = True
    if a.seed is not None and not 0 <= a.seed < 2**32:
        p.error("--seed must be in [0, 2**32)")
    if not 100 <= a.domain_id <= 200:
        p.error("expected a separate experimental ROS domain between 100 and 200")
    if a.domain_id == 198:
        p.error("ROS domain 198 is reserved for the live CAD web workbench")
    if a.field_dir is None:
        a.field_dir = FIELDS[a.scene]
    a.bundle, a.out = a.bundle.resolve(strict=True), a.out.resolve()
    if a.ul_side_crossing:
        files = json.loads((a.bundle/"map_bundle.json").read_text())["files"]
        if f"experimental_side_reference_{a.tunnel_fixture}" not in files:
            p.error("--ul-side-crossing needs a local reference for the selected tunnel")
    if a.inside_container:
        if os.environ.get("ROS_DOMAIN_ID") != str(a.domain_id) or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
            p.error("isolated ROS environment not set")
        return run_local(a)
    try:
        lock = lock_fixture_ros_domain(a.domain_id)
    except BlockingIOError:
        p.error(f"ROS domain {a.domain_id} is already held by another local CAD fixture; use a different domain")
    with lock:
        return run_host(a)


if __name__ == "__main__":
    raise SystemExit(main())
