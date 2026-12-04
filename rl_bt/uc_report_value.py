"""One bounded look at a new report, with no authority to admit a return."""
from dataclasses import dataclass
from math import isfinite

from rl_bt.uc_utility_shadow import MIN_CONFIRM_MS, SWITCH_MARGIN, estimate_rule


@dataclass(frozen=True)
class Recheck:
    started_ms: int
    first_sample_ms: int
    epoch_ms: int
    deadline_ms: int

    def step(self, at_ms, epoch_ms, frame):
        if epoch_ms != self.epoch_ms:
            return "lock_lost"
        if at_ms > self.deadline_ms:
            return "deadline"
        if frame is not None:
            sample, receipt = frame["sampled_motion_ms"], frame["received_motion_ms"]
            if frame["at_ms"] != at_ms or not epoch_ms <= sample <= receipt <= at_ms:
                raise ValueError("Expected a same-epoch report already received at this checkpoint")
            if at_ms-self.started_ms >= MIN_CONFIRM_MS and sample > self.first_sample_ms and receipt > self.started_ms:
                return "return" if estimate_rule(frame) > SWITCH_MARGIN else "keep_after_report"
        return "deadline" if at_ms == self.deadline_ms else "pending"


def choose(gains, threshold, mode):
    """Expected terminal gains relative to returning now, on an admitted branch."""
    if mode not in ("wait", "continue", "both"):
        raise ValueError("Unknown option space")
    wait, carry = gains
    if not all(isfinite(x) for x in (wait, carry, threshold)) or threshold < 0.:
        raise ValueError("Expected finite option values and a nonnegative margin")
    # Break equal scores in favor of continuing, which avoids paying for a
    # report that is not predicted to improve the planned action.
    if mode != "wait" and carry > threshold and (mode == "continue" or carry >= wait):
        return "continue"
    if mode != "continue" and wait > threshold:
        return "wait"
    return "now"
