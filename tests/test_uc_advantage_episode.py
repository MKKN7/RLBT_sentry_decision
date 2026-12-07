from dataclasses import replace

import numpy as np

from rl_bt.inspection_planner_bridge import (InspectionSnapshot, InspectionTarget, MapIdentity, OrdinaryRoute,
                                             PlannedInspection, SnapshotKey)
from rl_bt.match_settlement import UCPosition, settle_round
from rl_bt.uc_advantage_episode import HORIZON, HP, START_MS, World, draw_world, opening, rollout, sample_groups
from rl_bt.uc_advantage_tasks import PRESSURE, PUSH, BaseStatus, FortressArmor
from scripts.train_uc_advantage_episode import task_reward


def test_fortress_activation_and_pause_then_restore_base_protection():
    armor = FortressArmor()
    def step(t, active=True, owned=True):
        return armor.step(t, confirmed_activation=active, opponent_outpost_ours=owned)
    assert not step(179_000) and not step(180_000, owned=False)
    assert not step(181_000) and armor.fortress_vulnerability_pct == 100
    assert not step(187_000, active=False) and armor.fortress_vulnerability_pct == 0
    assert not step(189_000)
    assert not step(192_999)
    assert step(193_000) and armor.fortress_vulnerability_pct == 0
    assert armor.status(has_full_base_defense=False) == BaseStatus.ARMOR_OPEN
    assert armor.status(has_full_base_defense=True) == BaseStatus.PROTECTED


def test_fortress_expired_pause_cannot_use_saved_progress():
    armor = FortressArmor()
    for t, active in ((180_000, True), (189_000, False), (192_000, True)):
        assert not armor.step(t, opponent_outpost_ours=True, confirmed_activation=active)
    assert not armor.step(193_000, opponent_outpost_ours=True, confirmed_activation=True)
    assert armor.step(202_000, opponent_outpost_ours=True, confirmed_activation=True)


def test_delayed_open_status_does_not_award_base_loss_after_reprotection():
    identity = MapIdentity("uc", "test", "digest", "map")
    key = SnapshotKey(identity, "test", 0)
    routes = tuple(PlannedInspection(InspectionTarget(name, (i, 1.), 420.),
                                    OrdinaryRoute(1., 1., ((0., 1.), (i, 1.))))
                   for i, name in enumerate((PRESSURE, PUSH), 1))
    snapshot = InspectionSnapshot(key, 0., 1., routes)
    status = (BaseStatus.ARMOR_OPEN,) + (BaseStatus.PROTECTED,)*(HORIZON-1)
    packets = ((0, 0, 0, 0), (0, 1, 0, 0)) + ((0, 0, 0, 0),)*(HORIZON-2)
    world = World(0, 410, 45, START_MS-45_000, 1, ("outpost_hold",)*4, (("outpost",)*4,)*HORIZON,
                  status, ((0, 0, 0, 0, 100),)*HORIZON, packets, (0,)*HORIZON)
    assert opening(snapshot, world)[1] == (True, True, True)
    _, trace = rollout(snapshot, world, PUSH)
    assert trace[1].selected == PUSH and trace[1].status == BaseStatus.PROTECTED
    assert trace[1].base_loss == 0 and trace[2].cancelled
    assert sum(s.base_loss for s in trace) == 0
    open_world = replace(world, retake_tick=HORIZON+1, armor=(BaseStatus.ARMOR_OPEN,)*HORIZON)
    _, unblocked, terminal = rollout(snapshot, open_world, PUSH, with_terminal=True)
    assert unblocked[-1].enemy_base_hp == 0 and unblocked[-1].base_loss == 45
    assert terminal.at_ms == START_MS + 2000 and terminal.outcome.reason == "base_destroyed"
    _, _, delayed = rollout(snapshot,open_world,PUSH,with_terminal=True,start_delay_ticks=3)
    assert delayed.outcome==terminal.outcome and delayed.at_ms==terminal.at_ms+3000


def test_task_reward_never_values_timeout_control_margin_above_a_base_finish():
    data = dict(outcome=np.array([[[1, 220], [0, 0], [1, 60], [1,-5], [-1,10], [-1,10]]]),
                trace=np.array([[[0, 0, 500, 410], [0, 0, 500, 410], [0, 500, 0, 95],
                                 [0,500,0,95], [0,0,500,0], [0,0,500,0]]]),
                terminal_ms=np.array([[420_000,420_000,241_000,228_000,241_000,420_000]]))
    value = task_reward(data)[0]
    assert value[3] > value[2] > value[0] > value[1] > value[4] == value[5]


def test_delivered_score_tracks_both_control_intervals_through_counterpressure():
    world = draw_world(np.random.default_rng(5), "shift", 1)
    world = replace(world, flipped_time=START_MS-30_000, retake_tick=9, ally_outpost_lost_tick=6,
                    prior_other_control=45)
    at = START_MS
    events = (UCPosition(55_000,"outpost",1,0,False), UCPosition(100_000,"outpost",1,1,True),
              UCPosition(at-30_000, "outpost", 0, 1, False), UCPosition(at+6000, "outpost", 1, 0, False),
              UCPosition(at+9000, "outpost", 0, 0, True))
    frames = settle_round("uc", HP, events, snapshot_times_ms=tuple(at+j*1000 for j in range(HORIZON)))
    for j, frame in enumerate(frames[:-1]):
        status = sample_groups(world, j, 410, 1000)[0]
        assert (status["other_control"],status["ally_control"]) == tuple(x//1000 for x in frame.control_milli)
