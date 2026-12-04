import pytest
import torch
from torch import nn

from rl_bt.uc_checkpoint_ppo import Episode, interact


class Example(nn.Module):
    def forward(self, obs):
        # The first feature stands in for the policy's causal readout.
        return torch.stack((-obs[:, 0], obs[:, 0]), dim=1), torch.zeros(len(obs))


def test_wait_reaches_later_evidence_but_return_stops_before_it():
    model = Example()
    waits = Episode(((-4.,), (4.,), (4.,)), (-1, 1, -1), (1000, 3000, 4000))
    returns = Episode(((4.,), (4.,)), (-1, 1), (1000, 3000))
    absent = Episode((), (), ())
    frames, reward, chosen = interact(model, [waits, returns, absent])
    assert reward.tolist() == [1, -1, 0]
    assert chosen == {0: 3000, 1: 1000}
    assert [r[-1].tolist() for r in frames] == [[0, 1], [0]]


def test_build_episode_rejects_future_receipt_and_bad_label():
    row = dict(at_ms=1000, motion=[.5], sampled_motion_ms=750, received_motion_ms=1001, win_delta=1)
    course = dict(labels=[row], exact={1000: dict(win_delta=1)})
    with pytest.raises(ValueError):
        Episode.from_course(course)
    row["received_motion_ms"] = 1000
    assert Episode.from_course(course).at_ms == (1000,)
    row["win_delta"] = -1
    with pytest.raises(ValueError):
        Episode.from_course(course)
