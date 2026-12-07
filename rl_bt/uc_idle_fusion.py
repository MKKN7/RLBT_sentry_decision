"""BT liveness complement for no-active/no-pending task states, not a policy.

Never overrides a nonzero network choice or an accepted/pending task. Its
contribution must be reported separately from neural decision improvement.
"""
import numpy as np


def arbitrate_idle(observation, proposed, bt):
    state, _, mask = observation
    proposed, bt = np.asarray(proposed, int), np.asarray(bt, int)
    n = len(state); row = np.arange(n)
    if proposed.shape != (n,) or bt.shape != (n,):
        raise ValueError('Invalid decision batch')
    if ((proposed < 0) | (proposed >= 9) | (bt < 0) | (bt >= 9)).any():
        raise ValueError('Unregistered task')
    if not mask[row, proposed].all() or not mask[row, bt].all():
        raise ValueError('Decision violates BT mask')
    no_active = state[:, 16] > .5
    no_pending = state[:, 28] == 0
    fresh = state[:, 2] > .5
    intervene = (proposed == 0) & no_active & no_pending & fresh & (bt > 0)
    return np.where(intervene, bt, proposed), intervene
