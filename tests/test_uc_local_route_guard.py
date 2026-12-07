import numpy as np
import pytest

from rl_bt.uc_local_route_guard import cancel_unavailable


def apply(**kwargs):
    blocked=np.zeros((2,9),bool);blocked[:,1]=True;blocked[:,3]=True
    args=dict(now_s=18,sampled_at_s=18,source_valid=True,expected_map_sha256='map',
        report_map_sha256='map',report_sequence=2,last_sequence=1)
    args.update(kwargs)
    return cancel_unavailable([1,2],[3,0],[5.,4.],blocked,**args)


def test_local_block_cancels_active_and_pending_without_referee_input():
    patch=apply()
    assert patch['active'].tolist()==[0,2] and patch['pending'].tolist()==[0,0]
    assert patch['remaining'].tolist()==[0.,4.]
    assert patch['clear_active'].tolist()==[True,False]
    assert patch['cancellation_needs_executor_ack'] and not patch['actuation']


@pytest.mark.parametrize('changes',[dict(sampled_at_s=16),dict(source_valid=False),
    dict(report_map_sha256='other'),dict(report_sequence=1),dict(report_sequence=0)])
def test_unverified_or_replayed_local_receipt_cannot_change_state(changes):
    patch=apply(**changes)
    assert patch['active'].tolist()==[1,2] and patch['pending'].tolist()==[3,0]
    assert not patch['accepted'].any()


def test_local_future_clock_is_rejected():
    with pytest.raises(ValueError):apply(sampled_at_s=20)
