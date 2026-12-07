"""Offline UC candidate admission with explicit match telemetry and route semantics."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from rl_bt.match_decision_replay import HOLD, PreparedDecision
from rl_bt.match_timeline import Frame, TimedField
from rl_bt.referee_protocol import RobotBuff

PRESSURE = "pressure_highland"
PUSH = "push_base"
BASE_FIELDS = ("enemy_base_status", "other_base_hp")
BUFF_FIELDS = ("own_recovery_pct_per_s", "own_cooling_per_s", "own_defense_pct",
               "own_vulnerability_pct", "own_attack_pct")


class BaseStatus(IntEnum):
    PROTECTED = 0
    ARMOR_CLOSED = 1
    ARMOR_OPEN = 2


@dataclass(slots=True)
class FortressArmor:
    """§5.6.4.9 for a confirmed, single attacking-side activation trace.

    Updates apply to the following interval. The caller supplies ownership
    and activation events, not nearby poses. This models the fortress trigger;
    a confirmed opening from another source can be provided at construction.
    """
    opened: bool = False
    _last_ms: int = 0
    _active: bool = False
    _paused_since: int = 0
    _progress_ms: int = 0

    def step(self, at_ms, *, opponent_outpost_ours, confirmed_activation):
        if type(at_ms) is not int or at_ms < self._last_ms:
            raise ValueError("Expected a monotonic round clock")
        if type(opponent_outpost_ours) is not bool or type(confirmed_activation) is not bool:
            raise ValueError("Fortress tracker requires explicit activation and ownership")
        if self._active:
            self._progress_ms += at_ms - self._last_ms
            self.opened |= self._progress_ms >= 10_000
            self._paused_since = at_ms
        elif at_ms - self._paused_since >= 3000:
            self._progress_ms = 0
        self._last_ms = at_ms
        self._active = at_ms >= 180_000 and opponent_outpost_ours and confirmed_activation
        return self.opened

    @property
    def fortress_vulnerability_pct(self):
        return 100 if self._active and not self.opened else 0

    def status(self, *, has_full_base_defense):
        if has_full_base_defense:
            return BaseStatus.PROTECTED
        return BaseStatus.ARMOR_OPEN if self.opened else BaseStatus.ARMOR_CLOSED


def base_samples(*, status, hp, at_ms, source_ms):
    """Normalize already-decoded optional fields from GlobalUnitStatus (§2.2.4)."""
    if status is not None and (type(status) not in (int, BaseStatus) or status not in tuple(BaseStatus)):
        raise ValueError("Invalid enemy_base_status")
    if hp is not None and (type(hp) is not int or not 0 <= hp <= 10_000):
        raise ValueError("Invalid enemy base HP")
    values = (None if status is None else int(status), hp)
    return tuple(TimedField(at_ms, k, v, source_ms) for k, v in zip(BASE_FIELDS, values, strict=True) if v is not None)


def buff_samples(buff: RobotBuff, *, at_ms, source_ms):
    values = (buff.recovery_pct_per_s, buff.cooling_per_s, buff.defense_pct, buff.vulnerability_pct, buff.attack_pct)
    return tuple(TimedField(at_ms, k, v, source_ms) for k, v in zip(BUFF_FIELDS, values, strict=True))


def incoming_multiplier(defense_sources, vulnerability_sources):
    """§5.6.4: max each class, then 1 - defense + vulnerability."""
    defense, vulnerability = tuple(defense_sources), tuple(vulnerability_sources)
    if (any(type(v) is not int or not 0 <= v <= 100 for v in defense)
            or any(type(v) is not int or not 0 <= v <= 255 for v in vulnerability)):
        raise ValueError("Expected nonnegative percentage points from each buff source")
    return (100 - max(defense, default=0) + max(vulnerability, default=0)) / 100


@dataclass(frozen=True, slots=True)
class AdvantageDecision:
    action: str
    pressure_reason: str | None
    push_reason: str | None
    incoming_multiplier: float | None


def choose(prepared: PreparedDecision, frame: Frame, *, ttl_ms: int, control_lead=10,
           max_incoming_pct=150, require_push_control_lead=False):
    """Add permission only for named, prebound goals already admitted by the BT.

    Reevaluate this on live input whenever a task is considered. This is a
    shadow decision, with no transport, trajectory, or firing side effects.
    """
    actor = prepared.actor
    if (actor.profile != "uc" or actor.at_ms != frame.at_ms or frame.kind != "decision"
            or type(ttl_ms) is not int or ttl_ms <= 0 or type(control_lead) is not int or control_lead < 1
            or type(max_incoming_pct) is not int or max_incoming_pct < 100
            or type(require_push_control_lead) is not bool):
        raise ValueError("Expected synchronized live UC observations and valid thresholds")

    def reported(key):
        sample = frame.fields.get(key)
        if sample is None or not 0 <= sample.source_ms <= sample.received_ms <= frame.at_ms:
            return None
        return sample.value if frame.at_ms - sample.source_ms <= ttl_ms else None

    ally, other = (reported(k) for k in ("ally_control", "other_control"))
    hp_now, hp_max = (reported(k) for k in ("own_hp", "own_max_hp"))
    fresh_health = (reported("phase") == 4 and type(hp_now) is int and type(hp_max) is int
                    and 0 < hp_now <= hp_max)
    defense, vulnerability = (reported(k) for k in BUFF_FIELDS[2:4])
    multiplier = (incoming_multiplier((defense,), (vulnerability,))
                  if type(defense) is int and 0 <= defense <= 100
                  and type(vulnerability) is int and 0 <= vulnerability <= 255 else None)
    legal = {r.task_id: ok and r.known for r, ok in zip(actor.routes, actor.legal[:-1], strict=True)}
    def common(task, *, needs_lead):
        if not legal.get(task):
            return "route_or_health_gate"
        if not fresh_health:
            return "status_unknown"
        if reported(f"{task}_clear") is not True:
            return "site_clearance_unconfirmed"
        if needs_lead:
            if any(type(s) is not int or s < 0 for s in (ally, other)):
                return "advantage_unknown"
            if ally - other < control_lead:
                return "no_control_lead"
        if multiplier is None:
            return "buff_unknown"
        if 100 - defense + vulnerability > max_incoming_pct:
            return "high_exposure"
        return None

    status, hp = (reported(k) for k in BASE_FIELDS)
    if type(status) is not int or status not in tuple(BaseStatus):
        push = "base_status_unknown"
    elif status == BaseStatus.PROTECTED:
        push = "base_protected"
    elif status == BaseStatus.ARMOR_CLOSED:
        push = "base_armor_closed"
    elif type(hp) is not int or not 0 <= hp <= 10_000:
        push = "base_hp_unknown"
    elif hp == 0:
        push = "base_destroyed"
    else:
        push = common(PUSH, needs_lead=require_push_control_lead)
    pressure = common(PRESSURE, needs_lead=True)
    fallback = prepared.bt_action if prepared.bt_action not in (PRESSURE, PUSH) else HOLD
    return AdvantageDecision(PUSH if push is None else PRESSURE if pressure is None else fallback,
                             pressure, push, multiplier)
