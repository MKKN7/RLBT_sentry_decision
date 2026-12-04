from rl_bt.uc_confirmation_budget import BudgetShadow, window


def cue(at=6000, sample=5650, receipt=5950, epoch=5500):
    return dict(at_ms=at, sampled_motion_ms=sample, received_motion_ms=receipt, radio_epoch_ms=epoch,
                corroborating_count=1, blocked_margin_milli=-5000, clear_margin_milli=2500,
                immediate_margin_milli=3500, next_margin_milli=2000, remaining_ms=16_000-(at-6000))


def decide(policy, obs):
    return policy.step(obs, None, ttl_ms=1500)


def test_geometry_only_would_wait_at_a_checkpoint_before_expected_report():
    schedule = ((6000, 8500), (7000, 15_000), (9000, 19_000))
    # The next geometric opportunity only narrowly clears the required margin.
    frame = dict(cue(), blocked_margin_milli=-950)
    assert window(frame, schedule, 0, 0, link_aware=False) == (6500, 7000)
    assert window(frame, schedule, 0, 0, link_aware=True) == (7300, 7000)
    assert not decide(BudgetShadow(schedule, 0, 0, link_aware=False), frame)["take"]
    assert decide(BudgetShadow(schedule, 0, 0), frame)["reason"] == "budget_insufficient"


def test_new_packet_confirms_but_duplicate_cannot_extend_the_deadline():
    schedule = ((6000, 8500), (7000, 9500), (8000, 11_000), (9000, 16_500))
    frame = cue()
    waiting = BudgetShadow(schedule, 0, 0)
    assert decide(waiting, frame)["deadline_ms"] == 8000
    repeat = dict(frame, at_ms=7000, remaining_ms=15_000)
    assert decide(waiting, repeat)["deadline_ms"] == 8000
    fresh = cue(8000, 7500, 7850)
    assert decide(waiting, fresh)["reason"] == "budget_confirmed"

    # A legal checkpoint at the deadline without a new sample cannot confirm.
    expiry_schedule = ((6000, 8500), (7000, 9500))
    waiting = BudgetShadow(expiry_schedule, 0, 0, link_aware=False, timeout_return=False)
    assert decide(waiting, frame)["deadline_ms"] == 7000
    veto = decide(waiting, repeat)
    assert not veto["take"] and veto["reason"] == "budget_unconfirmed"
    fallback = BudgetShadow(expiry_schedule, 0, 0, link_aware=False)
    decide(fallback, frame)
    recovered = decide(fallback, repeat)
    assert recovered["take"] and recovered["reason"] == "budget_expired"


def test_incomplete_frame_cancels_pending_confirmation_and_never_dispatches():
    schedule = ((6000, 8500), (7000, 9200), (8000, 9700), (9000, 10_200), (10_000, 10_800))
    policy = BudgetShadow(schedule, 0, 0)
    assert not decide(policy, cue())["take"]
    assert not decide(policy, None)["take"]
    assert not decide(policy, cue(8000, 7700, 7800, 7500))["take"]
