"""Read-only shadow scoring for non-contact teammate check-ins."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import erfc, isfinite, sqrt
from struct import pack, unpack


HOLD = "HOLD"
TTL_MS = 1500
SERVICE_MS = 1500
OFFSETS_MS = (4500, 3000, 1500, 0)
FEATURES = ("trip_s/30", "budget_s/30", "nominal_finish_slack_s/30", "peer_count/3",
            "current_reports/peers", "current_age_s/1.5", "ready_fraction", "history_coverage",
            "seconds_since_reconnect/8", "farthest_forecast_s/30", "baseline_expected_reward",
            "mean_forecast_s/30", "min_forecast_s/30", "nominal_coverage")


@dataclass(frozen=True)
class Stamp:
    sample_ms: int
    receipt_ms: int

    def state(self, now, epoch):
        if (type(self.sample_ms) is not int or type(self.receipt_ms) is not int
                or not 0 <= self.sample_ms <= self.receipt_ms <= now):
            return "invalid_time"
        if self.sample_ms < epoch:
            return "before_recovery"
        return "fresh" if now-self.sample_ms <= TTL_MS else "expired"


@dataclass(frozen=True)
class Status:
    stamp: Stamp
    confirmed: bool


@dataclass(frozen=True)
class PeerReport:
    stamp: Stamp
    ready: bool
    eta_ms: int | None = None  # Remaining time at the decision cutoff, aligned upstream.


@dataclass(frozen=True)
class Route:
    goal: int
    eta_ms: int | None
    clearance: Status | None
    peers: tuple[tuple[PeerReport | None, ...], ...]
    bt_admitted: bool

    @property
    def action(self):
        return f"station_{self.goal:02}"


@dataclass(frozen=True)
class Frame:
    scene: str
    map_hash: str
    frame_id: str
    route_sha256: str
    session_id: str
    task_id: str
    snapshot_seq: int
    decision_ms: int
    deadline_ms: int
    recovery_ms: int | None
    origin: int
    phase: Status | None
    preview_allowed: bool
    bt_selected: str
    routes: tuple[Route, ...]


@dataclass(frozen=True)
class FrozenLinear:
    coefficients: tuple[float, ...]
    margin: float | None

    def __post_init__(self):
        if len(self.coefficients) != len(FEATURES)+1 or not all(map(isfinite, self.coefficients)):
            raise ValueError("Invalid coefficients")
        if self.margin is not None and (not isfinite(self.margin) or self.margin < 0):
            raise ValueError("Invalid margin")

    def rank(self, bt, rows):
        """Score only admitted moves, retaining the original choice within the margin."""
        scores = {HOLD: 0.}
        for action, vector in rows:
            if action in scores or len(vector) != len(FEATURES) or not all(map(isfinite, vector)):
                raise ValueError("Invalid candidate row")
            scores[action] = self.coefficients[0] + sum(
                a*b for a, b in zip(self.coefficients[1:], vector, strict=True))
            if not isfinite(scores[action]):
                raise ValueError("Nonfinite score")
        if bt not in scores:
            return None, "bt_outside_admission", scores
        if self.margin is None:
            return None, "model_disabled", scores
        if len(scores) == 1:
            return None, "no_admitted_route", scores
        best = max(scores, key=scores.__getitem__)
        if best == bt:
            return None, "agrees_with_bt", scores
        if scores[best]-scores[bt] <= self.margin:
            return None, "below_margin", scores
        return best, "alternative_scored_higher", scores


@dataclass(frozen=True)
class Scene:
    name: str
    map_hash: str
    frame_id: str
    route_sha256: str
    peer_count: int
    ordinary_pairs: frozenset[tuple[int, int]]
    model: FrozenLinear


def load_artifact(path):
    raw = path.read_bytes()
    artifact = json.loads(raw)
    if (artifact["schema"] != "team_rendezvous_linear_shadow_v1" or artifact["execution_authorized"] is not False
            or tuple(artifact["features"]) != FEATURES):
        raise ValueError("Unsupported shadow artifact")
    scenes = {}
    for name, spec in artifact["scenes"].items():
        peers = {"ul": 2, "uc": 3}.get(name)
        if peers is None or spec["peer_count"] != peers:
            raise ValueError("Wrong peer count for this scene")
        scenes[name] = Scene(name, spec["map_hash"], spec["frame_id"], spec["route_sha256"], peers,
                             frozenset(tuple(p) for p in spec["ordinary_pairs"]),
                             FrozenLinear(tuple(artifact["coefficients"]), spec["margin"]))
    return scenes, sha256(raw).hexdigest()


def status_reason(status, now, epoch):
    if status is None:
        return "missing"
    freshness = status.stamp.state(now, epoch)
    return ("fresh" if status.confirmed is True else "not_confirmed") if freshness == "fresh" else freshness


def _float32(value):
    return unpack("<f", pack("<f", value))[0]


def features(route, now, deadline, epoch, peer_count):
    if len(route.peers) != peer_count or any(len(p) != len(OFFSETS_MS) for p in route.peers):
        raise ValueError("Expected one four-cutoff history per configured peer")
    seen = ready = 0
    etas, ages, priors = [], [], []
    budget = deadline-now
    for reports in route.peers:
        valid = positive = 0
        eta = None
        newest_source = -1
        for offset, report in zip(OFFSETS_MS, reports, strict=True):
            if report is None or report.stamp.state(now-offset, epoch) != "fresh":
                continue
            if type(report.ready) is not bool:
                raise ValueError("Readiness must be Boolean")
            # Rematerializing a prior view does not turn the same packet into
            # an independent heartbeat. A history slot is a new receipt.
            if offset != OFFSETS_MS[0] and report.stamp.receipt_ms <= now-offset-1500:
                continue
            if report.stamp.sample_ms <= newest_source:
                continue
            newest_source = report.stamp.sample_ms
            valid += 1
            positive += report.ready
            if offset == 0 and report.eta_ms is not None:
                if type(report.eta_ms) is not int or report.eta_ms < 0:
                    raise ValueError("ETA must be a nonnegative integer")
                eta = report.eta_ms
                etas.append(eta)
                ages.append(now-report.stamp.sample_ms)
        seen += valid
        ready += positive
        value = .25 if eta is None else .5*erfc(-(budget-SERVICE_MS-eta-2500)/(5500*sqrt(2)))
        priors.append(value*(.35+.65*(positive+1)/(valid+2)))
    count = len(etas)
    return tuple(map(_float32, (route.eta_ms/30_000, budget/30_000, (budget-SERVICE_MS-route.eta_ms)/30_000,
        peer_count/3, count/peer_count, sum(ages)/max(1, count)/TTL_MS, (ready+1)/(seen+2),
        seen/(4*peer_count), (now-epoch)/8000, max(etas, default=0)/30_000,
        sum(priors)/peer_count-.08, sum(etas)/max(1, count)/30_000, min(etas, default=0)/30_000,
        sum(eta <= budget-SERVICE_MS for eta in etas)/peer_count)))


def observe(frame, scene, *, artifact_sha256):
    """Build a diagnostic record; neither commands nor fallback actions are issued."""
    now, epoch = frame.decision_ms, frame.recovery_ms
    common = dict(schema="team_rendezvous_shadow_v1", scene=frame.scene, map_hash=frame.map_hash,
                  frame_id=frame.frame_id, route_sha256=frame.route_sha256, artifact_sha256=artifact_sha256,
                  session_id=frame.session_id, task_id=frame.task_id, snapshot_seq=frame.snapshot_seq,
                  decision_ms=now, deadline_ms=frame.deadline_ms, origin=frame.origin, recovery_ms=epoch,
                  bt_selected=frame.bt_selected, execution_authorized=False,
                  phase=None if frame.phase is None else asdict(frame.phase))

    def reject(reason):
        return dict(common, shadow_suggestion=None, reason=reason, candidates={}, scores={})

    if scene is None or (scene.name, scene.map_hash, scene.frame_id, scene.route_sha256) != (
            frame.scene, frame.map_hash, frame.frame_id, frame.route_sha256):
        return reject("profile_or_route_mismatch")
    if (not all(isinstance(s, str) and s for s in (frame.session_id, frame.task_id, frame.bt_selected))
            or type(frame.snapshot_seq) is not int or frame.snapshot_seq < 0):
        return reject("invalid_snapshot_identity")
    if not all(type(t) is int for t in (epoch, now, frame.deadline_ms)) or not 0 <= epoch <= now < frame.deadline_ms:
        return reject("invalid_clock_or_unknown_recovery")
    phase = status_reason(frame.phase, now, epoch)
    if phase != "fresh":
        return reject(f"phase_{phase}")
    if frame.preview_allowed is not True:
        return reject("bt_preview_disabled")
    if not 14_000 <= frame.deadline_ms-now <= 40_000 or not 500 <= now-epoch <= 8000:
        return reject("outside_calibrated_time_window")
    if (len(frame.routes) != 3 or any(type(r.goal) is not int for r in frame.routes)
            or type(frame.origin) is not int or len({r.goal for r in frame.routes}) != len(frame.routes)):
        return reject("candidate_shape_mismatch")

    rows, review = [], {}
    for route in frame.routes:
        reason, vector = "admitted", None
        if route.bt_admitted is not True:
            reason = "bt_candidate_denied"
        elif (frame.origin, route.goal) not in scene.ordinary_pairs:
            reason = "ordinary_route_unavailable"
        elif type(route.eta_ms) is not int or route.eta_ms <= 0:
            reason = "invalid_eta"
        elif now+route.eta_ms+SERVICE_MS > frame.deadline_ms:
            reason = "deadline"
        else:
            status = status_reason(route.clearance, now, epoch)
            if status != "fresh":
                reason = f"clearance_{status}"
        if reason == "admitted":
            try:
                vector = features(route, now, frame.deadline_ms, epoch, scene.peer_count)
            except (ValueError, OverflowError):
                return reject("invalid_peer_features")
            rows.append((route.action, vector))
        review[route.action] = dict(goal=route.goal, eta_ms=route.eta_ms, reason=reason, features=vector,
                                    bt_admitted=route.bt_admitted,
                                    clearance=None if route.clearance is None else asdict(route.clearance))
    suggestion, reason, scores = scene.model.rank(frame.bt_selected, rows)
    return dict(common, shadow_suggestion=suggestion, reason=reason, candidates=review, scores=scores)


def from_record(record):
    """Decode one local JSON frame; link- and task-scoping happens upstream."""
    def status(row):
        return None if row is None else Status(Stamp(**row["stamp"]), row["confirmed"])

    def peer(row):
        return None if row is None else PeerReport(Stamp(**row["stamp"]), row["ready"], row.get("eta_ms"))

    row = dict(record)
    row["phase"] = status(row["phase"])
    row["routes"] = tuple(Route(r["goal"], r["eta_ms"], status(r["clearance"]),
                                tuple(tuple(map(peer, p)) for p in r["peers"]), r["bt_admitted"])
                          for r in row["routes"])
    return Frame(**row)


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scenes, digest = load_artifact(args.artifact)
    with args.frames.open(encoding="utf-8") as incoming, args.out.open("x", encoding="utf-8") as output:
        for line in incoming:
            if line.strip():
                frame = from_record(json.loads(line))
                result = observe(frame, scenes.get(frame.scene), artifact_sha256=digest)
                output.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
