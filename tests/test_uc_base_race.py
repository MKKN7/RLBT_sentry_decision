from dataclasses import replace

import numpy as np

from rl_bt.match_settlement import settle_round
from rl_bt.uc_advantage_episode import HP
from scripts.train_uc_base_race import AT, END, HORIZON, branch, draw, prior_events, rule


def fixture(**changes):
    w=draw(np.random.default_rng(3),0,0)
    return replace(w,**(dict(own_robot=410,own_base=420,enemy_base=90,shield=1,own_protected=False,
                       home_contact_start=0,home_contact_end=7,home_damage=140,attack_rate=45,
                       lanes=((0,)*HORIZON,(0,)*HORIZON),allies_lead=60,enemy_lead=0)|changes))


def test_protection_rejects_late_front_effect_and_own_base_stops_round():
    w=fixture()
    assert branch(w,2,1)["enemy_base"]==90  # protection returns on arrival
    ended=branch(w,1,0)
    assert ended["own_base"]==0 and ended["enemy_base"]==45
    assert ended["reason"]=="base_destroyed" and ended["at_ms"]==AT+3000


def test_guard_changes_base_loss_only_after_arrival():
    w=fixture()
    first=branch(w,3,2)
    after=branch(w,3,3)
    hold=branch(w,0,0)
    assert first["own_base"]==60 and first["win"]==1 and first["at_ms"]==END
    assert not after["own_base"] and after==hold


def test_faster_leg_wins_same_race_with_enemy_base_finish():
    w=fixture(shield=20,own_base=450)
    fast=branch(w,1,1)
    slow=branch(w,2,2)
    assert fast["finish"] and fast["at_ms"]==AT+3000
    assert slow["reason"]=="simultaneous_base_zero_requires_referee_reconciliation"
    assert slow["win"]==0 and not slow["finish"]


def test_opening_features_match_ledger_and_rule_uses_guard_arrival():
    w=fixture(own_base=700,home_damage=100,allies_lead=30,enemy_lead=36,own_protected=True)
    state=settle_round("uc",HP,prior_events(w),snapshot_times_ms=(AT,))[0]
    assert state.control_milli==(30000,36000)
    legal=(True,True,True,True)
    public=((1.,2.,19.),(2,2),100)
    assert rule(w,legal,public,check_guard_eta=False)==3
    assert rule(w,legal,public)==1
    assert rule(replace(w,own_base=2600,enemy_base=990),legal,public)==3
