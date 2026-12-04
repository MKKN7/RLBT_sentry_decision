"""A public-state estimate of the cost of waiting for a second return cue."""
from __future__ import annotations

from math import ceil

from rl_bt.uc_rules import rule_facts

FACTS = rule_facts()
RESET_MS = 1000 * FACTS["position_capture_transition_time"]["value"]
OUTPOST_RATE = FACTS["both_outpost_positions_control_rate"]["value"]
BASE_RATE = FACTS["both_base_positions_control_rate"]["value"]
CONTROL_KEYS = ("ally_control", "other_control", "remaining_s", "r_outpost_position_control",
                "b_outpost_position_control", "r_base_position_control", "b_base_position_control")
CADENCE_MS = 1000
QUANTIZATION_MILLI = 999


def return_forecast(frame, outbound, checkpoint, checkpoints, candidate_eta_ms):
    """Estimate continuing under persistent blockage, returning now, and waiting.

    Only the current public frame, committed route, and static future checkpoint
    geometry are inputs. The estimated next checkpoint is not authorization.
    """
    fields = frame.fields
    if not all(k in fields for k in CONTROL_KEYS):
        return None
    stamp = fields["remaining_s"].source_ms
    if not all(fields[k].source_ms == stamp for k in CONTROL_KEYS) or stamp < outbound.depart_ms:
        return None
    ally, other, seconds, own_outpost, target_outpost, own_base, target_base = (
        fields[k].value for k in CONTROL_KEYS)
    # One-course forecast: when these two ownership patterns don't match the
    # geometry, the paired settlement is not a defensible forecast.
    reset = outbound.depart_ms + RESET_MS
    expected_outpost = 1 if stamp < reset else 2
    if (own_outpost, target_outpost, own_base, target_base) != (0, expected_outpost, 0, 2):
        return None
    nominal_end = stamp + round(seconds * 1000)
    carried_until = min(nominal_end, max(stamp, reset))
    # During this course there is only one route-dependent presence. The
    # estimate accrues no unseen future opponent score; score can change in
    # the real replay and the audit treats this prediction as conditional.
    blocked = 1000 * (ally - other) + OUTPOST_RATE * (carried_until - stamp)

    def margin(arrival_ms):
        resumed = arrival_ms + RESET_MS if arrival_ms >= reset else reset
        return blocked + OUTPOST_RATE * max(0, nominal_end - resumed)

    now = frame.at_ms
    next_return = None
    for later in sorted(checkpoints):
        depart = outbound.depart_ms + later
        if later <= checkpoint.elapsed_ms or depart < now + CADENCE_MS or depart >= outbound.arrive_ms:
            continue
        route = checkpoints[later].snapshot.proposals[0].ordinary
        if route is not None:
            next_return = depart + ceil(route.eta_s * 1000)
            break

    immediate = margin(now + candidate_eta_ms)
    delayed = margin(next_return) if next_return is not None else blocked
    clear_margin = blocked + BASE_RATE * max(0, nominal_end - outbound.arrive_ms - RESET_MS)
    return dict(sampled_ms=stamp, remaining_ms=nominal_end-now, return_eta_ms=candidate_eta_ms,
                 blocked_margin_milli=blocked, clear_margin_milli=clear_margin,
                 immediate_margin_milli=immediate, next_margin_milli=delayed,
                 next_return_ms=next_return, score_quantization_milli=QUANTIZATION_MILLI)


def review_return(frame, outbound, checkpoint, checkpoints, certified, candidate_eta_ms):
    audit = return_forecast(frame, outbound, checkpoint, checkpoints, candidate_eta_ms)
    if audit is None:
        return ("return" if certified >= 2 else "value_unavailable"), None
    blocked, immediate, delayed = (audit[k] for k in ("blocked_margin_milli", "immediate_margin_milli",
                                                       "next_margin_milli"))
    if blocked > QUANTIZATION_MILLI or immediate <= blocked:
        return "continue_if_blocked", audit
    if certified >= 2:
        return "return", audit
    if immediate > QUANTIZATION_MILLI >= delayed:
        return "return", audit
    return "await_value_confirmation", audit
