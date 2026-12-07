"""Seeded, clearance checked home formations for the two CAD scenes."""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from rl_bt.semantic_nav_observation import inside_polygon

# UL: CAD supply/start face. UC: inner trace of the white hex in Rule V1.0.0
# Fig. 4-4 (base-centre registration against the prepared STL), engineering only.
HOME = {
    "ul": ([[0., 6.], [2.5, 6.], [2.5, 8.], [0., 8.]], [12., 8.],
           "ul_cad_supply_start_polygon"),
    "uc": ([[.89, 9.19], [2.46, 10.11], [4.27, 9.02], [4.27, 7.00],
            [2.46, 5.91], [.89, 6.83]], [28., 16.003],
           "uc_rules_figure_4_4_base_hex_registered_approximate"),
}
PATROL_COUNTS = {"ul": (2, 3), "uc": (3, 4)}


def choose_formation(scene, side, seed, box, occupancy, floor, origin, resolution,
                     *, wall_margin=.23, sentry_allowed=None, include_actors=True):
    if side not in {"red", "blue"} or scene not in HOME:
        raise ValueError("Expected ul/uc and red/blue")
    if not (math.isfinite(wall_margin) and wall_margin > 0):
        raise ValueError("Positive wall margin required")
    raw, span, source = HOME[scene]
    polygon = np.asarray(raw)
    if side == "blue":
        polygon = np.asarray(span)-polygon
    rng = np.random.default_rng(seed)
    occ = np.asarray(occupancy)
    support = np.asarray(floor)
    if support.shape != occ.shape:
        raise ValueError("Occupancy and support must have the same XY geometry")
    clear = distance_transform_edt(np.pad(occ == 0, 1))[1:-1, 1:-1] * resolution
    idx = np.argwhere(np.isfinite(support) & (occ == 0))
    xy = np.asarray(origin)+(idx+.5)*resolution
    radius = math.hypot(box[0], box[1])/2
    clear_at = clear[tuple(idx.T)]
    eligible = clear_at >= radius+wall_margin+resolution
    inside = inside_polygon(xy, polygon)

    def room_inside():
        d = np.full(len(xy), np.inf)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = b-a
            t = np.clip((xy-a) @ edge / (edge @ edge), 0., 1.)
            d = np.minimum(d, np.linalg.norm(xy-(a+t[:, None]*edge), axis=1))
        return d >= radius+.035

    yaw0 = 0. if side == "red" else math.pi
    home = eligible & inside & room_inside()
    if sentry_allowed is not None:
        allowed = np.asarray(sentry_allowed, dtype=bool)
        if allowed.shape != occ.shape:
            raise ValueError("Sentry spawn mask must match the CAD grid")
        home &= allowed[tuple(idx.T)]
    home_ids = np.flatnonzero(home)
    if not len(home_ids):
        raise RuntimeError("No clear footprint inside the registered home polygon")
    people = int(rng.integers(2, 4)) if scene == "ul" else 0
    teammates = 2 if scene == "ul" else 3
    if not include_actors:
        people = teammates = 0
    person_radius = .24
    actor_ids = np.flatnonzero(clear_at >= person_radius+wall_margin+resolution)
    teammate_ids = np.flatnonzero(eligible)
    for attempt in range(100):
        ego_id = int(rng.choice(home_ids))
        placed = [(ego_id, radius, "sentry")]
        for pool, q, kind, count in ((teammate_ids, radius, "teammate", teammates),
                                    (actor_ids, person_radius, "person", people)):
            for i in range(count):
                points = xy[pool]
                good = np.linalg.norm(points-xy[ego_id], axis=1) <= 2.35
                for j, r, _ in placed:
                    good &= np.linalg.norm(points-xy[j], axis=1) >= q+r+(.28 if j == ego_id else .14)
                if not np.any(good):
                    break
                placed.append((int(rng.choice(pool[good])), q, kind))
        if len(placed) == 1+people+teammates:
            break
    else:
        raise RuntimeError("Could not place complete non-overlapping home formation")
    values = []
    for i, r, kind in placed:
        yaw = rng.uniform(-math.pi, math.pi) if kind == "person" else yaw0+rng.uniform(-.6,.6)
        values.append({"kind": kind, "pose_xyzyaw": [*xy[i].tolist(), float(support[tuple(idx[i])]+.004), float(yaw)],
                       "box_lwh_m": list(box) if kind != "person" else None,
                       "sampled_wall_clearance_m": float(clear_at[i]-r-resolution)})
    return {"scene": scene, "seed": int(seed), "side": side, "home_polygon_xy_m": polygon.tolist(),
            "home_geometry": source, "min_wall_margin_m": wall_margin,
            "sentry": values[0], "actors": values[1:]}
def moving_traffic(formation, occupancy, support, origin, resolution, terrain):
    """Allocate the scene's non-intersecting patrol lanes on ordinary CAD support."""
    from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

    origin = np.asarray(origin, dtype=float)
    box = (.50, .38, .30)
    padding = .5*np.hypot(*box[:2])+.065
    floor = (occupancy == 0) & np.isfinite(support)
    for feature in (*terrain["ramps"], *terrain["tunnels"]):
        xy = np.asarray(feature.get("polygon_xy_m", []), dtype=float)
        if xy.shape[0] < 3:
            continue
        lo = np.maximum(0, np.floor((xy.min(0)-origin)/resolution).astype(int))
        hi = np.minimum(floor.shape, np.ceil((xy.max(0)-origin)/resolution).astype(int)+1)
        floor[lo[0]:hi[0], lo[1]:hi[1]] = False
    width = 2*int(np.ceil(padding/resolution))+1
    high = maximum_filter(np.where(floor, support, -np.inf), width)
    low = minimum_filter(np.where(floor, support, np.inf), width)
    usable = (distance_transform_edt(floor)*resolution >= padding) & (high-low <= .025)
    cells = np.argwhere(usable)
    if not len(cells):
        raise ValueError("没有足够的连续平地可放置移动机器人")
    rng = np.random.default_rng(np.random.SeedSequence([formation["seed"], 0xCA71]))
    home = np.asarray(formation["sentry"]["pose_xyzyaw"][:2])
    midpoint = origin+np.asarray(floor.shape)*resolution/2.
    # Keep the spawn apron clear. Teammates start in nearby available
    # lanes; the other four are spread across the opposite half.
    home_side = 1 if home[0] >= midpoint[0] else -1
    envelope = [(*home, *home)]
    rows = []
    teammates, opponents = PATROL_COUNTS[formation["scene"]]
    for index in range(teammates+opponents):
        same_side = index < teammates
        order = rng.permutation(len(cells))
        chosen = None
        for j in order:
            start = cells[j]
            along = int(rng.integers(2))
            step = max(1, round(rng.uniform(.85, 1.65)/resolution))
            delta = np.zeros(2, dtype=int)
            delta[along] = 1 if rng.integers(2) else -1
            line = start+np.arange(step+1)[:, None]*delta
            if np.any(line < 0) or np.any(line >= floor.shape) or not usable[tuple(line.T)].all():
                continue
            xy = origin+(line[[0,-1]]+.5)*resolution
            center = xy.mean(axis=0)
            if (((center[0]-midpoint[0])*home_side >= 0.) != same_side
                    or (same_side and np.linalg.norm(center-home) > 4.5)):
                continue
            z = support[tuple(line.T)]
            if np.ptp(z) > .020:
                continue
            lo, hi = xy.min(axis=0), xy.max(axis=0)
            if any(np.linalg.norm(np.maximum(0., np.maximum(
                    lo-np.asarray(old[2:]), np.asarray(old[:2])-hi))) < (.97 if i == 0 else .75)
                   for i, old in enumerate(envelope)):
                continue
            kind = "teammate" if same_side else "opponent"
            yaw = float(np.arctan2(delta[1], delta[0]))
            period = float(np.pi*np.linalg.norm(xy[1]-xy[0])/rng.uniform(.40, .70))
            chosen = dict(kind=kind, box_lwh_m=list(box),
                          pose_xyzyaw=[*xy[0].tolist(), float(z[0]), yaw],
                          patrol_end_xyz_m=[*xy[1].tolist(), float(z[-1])], patrol_period_s=period,
                          patrol_start_s=float(rng.uniform(5., 8.)))
            envelope.append((*lo, *hi))
            break
        if chosen is None:
            raise ValueError(f"无法放置 {teammates+opponents} 台互不相交的移动机器人，请换一个出生种子")
        rows.append(chosen)
    return rows
