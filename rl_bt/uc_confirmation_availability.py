"""Predict a fresh confirmation from observations already available at the checkpoint."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

FEATURES = ("bias", "receipt_room", "sample_age", "packet_delay", "epoch_age", "prior_sample_gap",
            "prior_gap_known", "recent_usable_fraction")


@dataclass
class ObservedLink:
    """History at the route checkpoints; no transport-specific clock or ground truth."""
    epoch: int | None = None
    latest: int | None = None
    gap: int | None = None
    recent: list[bool] = field(default_factory=list)

    def observe(self, frame, epoch):
        if self.epoch != epoch:
            self.epoch, self.latest, self.gap = epoch, None, None
            self.recent.clear()
        self.recent.append(frame is not None)
        self.recent = self.recent[-3:]
        if frame is not None:
            stamp = frame["sampled_motion_ms"]
            if self.latest is None or stamp > self.latest:
                self.gap = stamp-self.latest if self.latest is not None else None
                self.latest = stamp

    def vector(self, frame, ready, deadline):
        at, sample, receipt, epoch = (frame[k] for k in ("at_ms", "sampled_motion_ms", "received_motion_ms",
                                                        "radio_epoch_ms"))
        if not epoch <= sample <= receipt <= at < deadline or self.latest != sample or ready > deadline:
            raise ValueError("Availability needs a current checkpoint and a causal report history")
        return (1., (deadline-ready)/2000, (at-sample)/1500, (receipt-sample)/1500,
                min(1., (at-epoch)/5000), min(2., self.gap/1500) if self.gap is not None else 0.,
                float(self.gap is not None), sum(self.recent)/len(self.recent))


def train(features, labels, weights):
    x, y, w = map(np.asarray, (features, labels, weights))
    if not len(y) or len(np.unique(y)) < 2:
        raise ValueError("Confirmation training requires both outcomes")
    w = w/w.sum()

    def objective(beta):
        z = x@beta
        reg = beta.copy()
        reg[0] = 0.
        return w@(np.logaddexp(0., z)-y*z)+.015*(reg@reg), x.T@(w*(expit(z)-y))+.03*reg

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return tuple(float(v) for v in result.x)


def predict(features, weights):
    return float(expit(np.dot(features, weights)))
