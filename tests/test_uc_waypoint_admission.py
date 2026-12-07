from scripts.evaluate_uc_waypoint_admission import accepted


def values(score_lower=.001,terminal=-.015,time=9.6):
    return dict(balanced_objective=dict(ci95=[score_lower,.04]),
                enemy_base_zero=dict(mean=terminal),restricted_end_s=dict(mean=time))


def test_user_tolerated_slowdown_and_terminal_cost_do_not_override_equal_score_gain():
    assert accepted(values(),0,max_terminal_drop=.02,max_extra_seconds=10)
    assert not accepted(values(),0,max_terminal_drop=.01,max_extra_seconds=10)


def test_cost_limits_do_not_promote_uncertain_gain_or_illegal_dispatch():
    assert not accepted(values(score_lower=-.001),0,max_terminal_drop=.02,max_extra_seconds=10)
    assert not accepted(values(time=10.1),0,max_terminal_drop=.02,max_extra_seconds=10)
    assert not accepted(values(terminal=-.021),0,max_terminal_drop=.02,max_extra_seconds=10)
    assert not accepted(values(),1,max_terminal_drop=.02,max_extra_seconds=10)
