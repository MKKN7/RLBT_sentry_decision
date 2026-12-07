"""Read-only planner observations for offline, neutral inspection tasks."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from rl_bt.tunnel_routing import plan_tunnel_route


CRUISE_MPS = .45


def _time(value):
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative time in seconds")


def _xy(point):
    point = tuple(point)
    if len(point) != 2 or not all(math.isfinite(x) for x in point):
        raise ValueError("Expected finite XY coordinates in metres")
    return point


@dataclass(frozen=True)
class MapIdentity:
    scene: str
    map_id: str
    map_hash: str
    frame_id: str


@dataclass(frozen=True)
class SnapshotKey:
    map: MapIdentity
    session_id: str
    sequence: int

    def __post_init__(self):
        if not self.session_id or type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("Expected a session and a nonnegative snapshot sequence")


@dataclass(frozen=True)
class InspectionTarget:
    task_id: str
    goal_xy_m: tuple[float, float]
    deadline_s: float
    service_s: float = 0.

    def __post_init__(self):
        if not self.task_id:
            raise ValueError("Expected a task ID")
        object.__setattr__(self, "goal_xy_m", _xy(self.goal_xy_m))
        _time(self.deadline_s)
        _time(self.service_s)


@dataclass(frozen=True)
class OrdinaryRoute:
    length_m: float
    eta_s: float
    path_xy_m: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class PlannedInspection:
    target: InspectionTarget
    ordinary: OrdinaryRoute | None


@dataclass(frozen=True)
class InspectionSnapshot:
    key: SnapshotKey
    generated_at_s: float
    valid_for_s: float
    proposals: tuple[PlannedInspection, ...]


@dataclass(frozen=True)
class PlanningDiagnostic:
    task_id: str
    planner_status: str
    planner_prefers_managed_terrain: bool
    managed_terrain_options: int


@dataclass(frozen=True)
class InspectionRanking:
    reason: str
    ordered_task_ids: tuple[str, ...] = ()
    finish_estimates_s: tuple[tuple[str, float], ...] = ()
    excluded: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class InspectionMap:
    identity: MapIdentity
    occupancy_xy: np.ndarray
    support_z_xy_m: np.ndarray
    origin_xy_m: tuple[float, float]
    resolution_m: float
    box_lwh_m: tuple[float, float, float]
    tunnels: tuple[dict, ...]
    ramps: tuple[dict, ...]

    def snapshot(self, key, *, start_xy_m, targets, generated_at_s, valid_for_s, compare_managed=True):
        """Plan from one pose on one frozen map; call once per snapshot, not per policy step."""
        if key.map != self.identity:
            raise ValueError("Planning request map identity or frame mismatch")
        _time(generated_at_s)
        _time(valid_for_s)
        if not valid_for_s or not math.isfinite(generated_at_s + valid_for_s):
            raise ValueError("Expected a finite positive snapshot validity interval")
        start = _xy(start_xy_m)
        targets = tuple(targets)
        if len({t.task_id for t in targets}) != len(targets):
            raise ValueError("Duplicate inspection task ID")

        proposals, diagnostics = [], []
        closed_tunnels = tuple(f["id"] for f in self.tunnels)
        plain_only = dict(excluded=closed_tunnels, allow_ramp_crossings=False, best_only=True)
        mode = dict(allow_ramp_crossings=True) if compare_managed else plain_only
        support = dict(ramps=self.ramps, support_z_xy_m=self.support_z_xy_m, cruise_mps=CRUISE_MPS)
        for target in targets:
            args = (self.occupancy_xy, self.origin_xy_m, self.resolution_m, self.tunnels,
                    self.box_lwh_m, start, target.goal_xy_m)
            plan = plan_tunnel_route(*args, **support, **mode)
            detour = next((c for c in plan["candidates"]
                           if c["choice"] == "detour" and c["available"]), None)
            if not compare_managed and plan.get("selected") == "detour":
                detour = dict(length_m=sum(s["length_m"] for s in plan["segments"]),
                              estimated_time_s=sum(s["estimated_time_s"] for s in plan["segments"]))
            managed = plan.get("selected") not in (None, "detour")
            ordinary = None
            if detour is not None:
                # The planner materializes only its winner. Recover the plain
                # path without removing the existing ramp and roof masks.
                plain = plan if not managed else plan_tunnel_route(*args, **support, **plain_only)
                if plain.get("selected") != "detour" or any(
                        s["kind"] != "ordinary" for s in plain["segments"]):
                    raise ValueError("Planner failed to reproduce its ordinary candidate")
                path = tuple(_xy(p) for p in plain["path_xy_m"])
                length = sum(s["length_m"] for s in plain["segments"])
                eta = sum(s["estimated_time_s"] for s in plain["segments"])
                if not (math.isclose(length, detour["length_m"], rel_tol=0., abs_tol=1e-8)
                        and math.isclose(eta, detour["estimated_time_s"], rel_tol=0., abs_tol=1e-8)):
                    raise ValueError("Fast and exhaustive ordinary route costs disagree")
                if (not path or math.dist(path[0], start) > 1e-8
                        or math.dist(path[-1], target.goal_xy_m) > 1e-8
                        or not math.isclose(sum(math.dist(a, b) for a, b in zip(path, path[1:])), length,
                                            rel_tol=0., abs_tol=1e-8)
                        or not math.isfinite(eta) or eta < 0.):
                    raise ValueError("Invalid ordinary route witness or ETA")
                ordinary = OrdinaryRoute(length, eta, path)
            proposals.append(PlannedInspection(target, ordinary))
            diagnostics.append(PlanningDiagnostic(target.task_id, plan["status"], managed,
                sum(c["choice"] != "detour" and c["available"] for c in plan["candidates"])))
        return InspectionSnapshot(key, generated_at_s, valid_for_s, tuple(proposals)), tuple(diagnostics)


def rank_by_eta(snapshot, *, expected_key, now_s):
    """Rank feasible tasks for a shadow suggestion; this never emits an intent."""
    _time(now_s)
    if snapshot.key.map != expected_key.map:
        return InspectionRanking("map_or_frame_mismatch")
    if snapshot.key != expected_key:
        return InspectionRanking("session_or_sequence_mismatch")
    if not snapshot.generated_at_s <= now_s <= snapshot.generated_at_s + snapshot.valid_for_s:
        return InspectionRanking("stale_or_future_snapshot")
    usable, excluded = [], []
    for proposal in snapshot.proposals:
        task, route = proposal.target, proposal.ordinary
        if route is None:
            excluded.append((task.task_id, "no_ordinary_route"))
            continue
        finish = now_s + route.eta_s + task.service_s
        if finish > task.deadline_s:
            excluded.append((task.task_id, "deadline_missed"))
        else:
            usable.append((finish, task.deadline_s, task.task_id))
    usable.sort()
    return InspectionRanking("shadow_ranked" if usable else "no_feasible_task",
                             tuple(task_id for _, _, task_id in usable),
                             tuple((task_id, finish) for finish, _, task_id in usable),
                             tuple(excluded))
