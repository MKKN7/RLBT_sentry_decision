"""Three-start lookahead for the neutral batched inspector."""
from __future__ import annotations

import numpy as np


def choose_three_step(now, position, sites, _release_ms, deadline, reward, legal,
                      travel_ms, service_ms, decision_period_ms, *, return_ties=False):
    """Rank the same currently legal tasks as the learner, using all legal roots.

    During lookahead assume no new task arrivals or phase changes. Travel
    may be directed or unavailable. Credits use actual finish times; imagined
    starts must fall on decision ticks, as they do in the batch simulator.
    With ``return_ties``, also return the best projected-reward mask over the
    original slots, before the usual deadline and arrival tie breakers.
    """
    period = decision_period_ms

    def next_tick(at):
        return ((at + period - 1) // period) * period

    # The public slots are sparse, especially in long courses. Compact
    # once before forming the node-to-node legs and search branches.
    original_shape = legal.shape
    width = int(legal.sum(1).max())
    slots = np.argsort(~legal, axis=1, kind="stable")[:, :width]
    sites, deadline, reward, legal = (
        np.take_along_axis(array, slots, axis=1) for array in (sites, deadline, reward, legal)
    )
    arrival = now + travel_ms[position[:, None], sites] + service_ms
    legs = travel_ms[sites[:, :, None], sites[:, None, :]]
    duration = legs + service_ms
    nodes = np.arange(width)
    distinct = nodes[:, None] != nodes
    link = (legs >= 0) & distinct
    scores = np.full(reward.shape, -1, dtype=np.int64)
    for first in nodes:
        rest = legal & (nodes != first) & legal[:, first, None]
        finish2 = next_tick(arrival[:, first, None]) + duration[:, first, :]
        second = rest & link[:, first, :] & (finish2 <= deadline)
        finish3 = next_tick(finish2)[:, :, None] + duration
        third = second[:, :, None] & rest[:, None, :] & link & (finish3 <= deadline[:, None, :])
        follow = np.where(third, reward[:, None, :], 0).max(2)
        scores[:, first] = np.where(legal[:, first], reward[:, first] +
                                    np.where(second, reward + follow, 0).max(1), -1)
    best = np.lexsort((slots, arrival, deadline, -scores), axis=1)[:, :1]
    choice = np.take_along_axis(slots, best, axis=1)[:, 0]
    if not return_ties:
        return choice
    top = np.zeros(original_shape, dtype=bool)
    np.put_along_axis(top, slots, legal & (scores == scores.max(1, keepdims=True)), axis=1)
    return choice, top
