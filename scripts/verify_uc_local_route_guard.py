"""Reproduce the registered 18s block prefix with a local BT cancel patch.

No retraining/reselection and no new reward result; these are the same inspected
fault identities, used only to verify the diagnosed cancellation correction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rl_bt.uc_local_route_guard import cancel_unavailable
from rl_bt.uc_pressure_learning import PressureEnv
from scripts.prepare_uc_mission_course import write_json
from scripts.train_uc_pressure_styles import load,make_agent
from scripts.uc_selector_experiment import digest


def verify(root):
    settings,course,travel,ids=load(root);report={}
    for seed in settings['model_seeds']:
        e=PressureEnv(ids['test'][:128],travel,course,settings,condition='stress');agent=make_agent(root,'new',seed)
        exposed=np.zeros(e.n,bool);before_stale=np.zeros(e.n,bool);cleared=np.zeros(e.n,bool)
        for frame in range(10):
            if e.t==18:
                exposed=np.isin(e.target,[1,2,3])&~e.done;before_stale=e.age>e.config['sample_ttl_s']
                unavailable=np.zeros((e.n,9),bool)
                for lane in np.flatnonzero(exposed):
                    unavailable[lane,e.target[lane]]=True
                    e.blocked[frame:frame+8,lane,e.target[lane]]=True
                    e.cached_block[lane,e.target[lane]]=True
                patch=cancel_unavailable(e.target,e.pending,e.remaining,unavailable,
                    now_s=e.t,sampled_at_s=e.t,source_valid=True,
                    expected_map_sha256=e.geometry['mesh_sha256'],report_map_sha256=e.geometry['mesh_sha256'],
                    report_sequence=1,last_sequence=0)
                e.target=patch['active'];e.pending=patch['pending'];e.remaining=patch['remaining']
                e.pending_due[patch['clear_pending']]=-1;e.pending_issued[patch['clear_pending']]=-1
                cleared=patch['clear_active']
            obs=e.observe();bt,spin=e.teacher();a,_,_=agent.choose(obs,bt)
            e.step(a,spin)
        report[str(seed)]=dict(exposed=int(exposed.sum()),cancelled=int((exposed&cleared).sum()),
            stale_critical_exposed=int((exposed&before_stale).sum()),
            cancelled_despite_stale_critical=int((exposed&before_stale&cleared).sum()),
            new_goals_while_stale=int((e.last_changed&~obs[0][:,2].astype(bool)).sum()))
    passed=all(v['exposed']==v['cancelled'] and v['new_goals_while_stale']==0 for v in report.values())
    write_json(root/'local_route_guard_verification.json',dict(passed=passed,models=report,
        source_sha256={p:digest(p) for p in ['rl_bt/uc_local_route_guard.py','scripts/verify_uc_local_route_guard.py']},
        frozen_networks_changed=False,used_for_selection=False,independent_new_validation_set=False,
        physical_nav2_cancellation_acknowledged=False,
        evidence='same registered fault prefixes; only abstract BT state cancellation is repaired'))
    print(json.dumps(dict(passed=passed,models=report)),flush=True)
    if not passed:raise ValueError('Local route cancellation verification failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trained',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);verify(a.trained)
