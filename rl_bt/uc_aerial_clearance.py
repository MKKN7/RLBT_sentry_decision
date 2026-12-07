"""Translate navigation clearance reports into a UC route admission mask."""
from __future__ import annotations

from dataclasses import dataclass, replace

from rl_bt.inspection_planner_bridge import MapIdentity
from rl_bt.match_decision_replay import HOLD
from rl_bt.match_timeline import ROUND_PROFILES, TimedField, replay


def edge_name(source, target):
    if any(not isinstance(key, str) or not key or ">" in key for key in (source, target)) or source == target:
        raise ValueError("Expected a directed, nonself clearance edge")
    return f"{source}>{target}"


@dataclass(frozen=True, slots=True)
class AerialClearance:
    map: MapIdentity
    monitored: tuple[tuple[str, str], ...]
    reports: tuple[TimedField, ...]  # True = confirmed clear, False = blocked
    ttl_ms: int

    def frames(self, profile, identity, route_slots, *, snapshot_times_ms=None):
        if profile != "uc" or self.map != identity:
            raise ValueError("Aerial clearance requires the matching UC map")
        names = tuple(edge_name(*edge) for edge in self.monitored)
        if (type(self.ttl_ms) is not int or self.ttl_ms <= 0 or not names or len(set(names)) != len(names)
                or not set(self.monitored).issubset(route_slots)):
            raise ValueError("Expected unique monitored directed routes and a positive TTL")
        if any(e.name not in names or type(e.value) is not bool for e in self.reports):
            raise ValueError("Expected a Boolean clearance for a monitored route")
        return replay(ROUND_PROFILES[profile], self.reports, ttl_ms=dict.fromkeys(names, self.ttl_ms),
                      snapshot_times_ms=snapshot_times_ms)

    def admit(self, prepared, source, frame):
        """Require a fresh clearance on configured edges; HOLD stays available."""
        options = prepared.actor.routes
        samples = {}
        for row in options:
            if (source, row.task_id) in self.monitored:
                k = edge_name(source, row.task_id)
                samples[row.task_id] = frame.fields[k].value if k in frame.fields else None
        legal = (*(ok and (r.task_id not in samples or samples[r.task_id] is True)
                   for r, ok in zip(options, prepared.actor.legal[:-1], strict=True)), True)
        permitted = tuple(r for r, ok in zip(options, legal[:-1], strict=True) if ok)
        allowed_ids = {r.task_id for r in permitted} | {HOLD}
        action = prepared.bt_action
        if action not in allowed_ids:
            # Fallback takes the shortest ETA among already legal survivors.
            action = min(permitted, key=lambda r: r.eta_s).task_id if permitted else HOLD
        limited = legal != prepared.actor.legal
        return (replace(prepared, actor=replace(prepared.actor, legal=legal), bt_action=action,
                        gate="aerial_clearance_limited" if limited else prepared.gate), tuple(samples.items()))
