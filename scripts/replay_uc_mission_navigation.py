"""Replay frozen mission proposals through the offline NavigationExecutor.

This is a separate interface replay, not navigation-coupled policy evaluation:
fixed 500ms cancel feedback does not alter the training route-time proxy.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from rl_bt.contracts import TaskIntent
from rl_bt.navigation_contract import CandidateSnapshot, NavigationCandidate, NavigationExecutor
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_mission_learning import NAMES, DT
from scripts.prepare_uc_mission_course import write_json


def replay(trace_path,prepared,out):
    out.mkdir(parents=True,exist_ok=False)
    route=json.loads((prepared/'routes.json').read_text());identity=route['map_identity']
    with np.load(trace_path,allow_pickle=False) as raw:data={k:raw[k] for k in raw}
    totals=dict(goals=0,cancels=0,arrivals=0,closed_gate_sends=0,illegal_sends=0,
                terminal_sends=0,post_terminal_rejections=0,changed_frames=int(data['changed'].sum()))
    outcomes=[]
    with (out/'navigation.jsonl').open('x') as log:
        for lane,seed in enumerate(data['seeds']):
            session=f'uc-mission-{int(seed)}'
            exe=NavigationExecutor(session_id=session,profile_id='uc',map_id=identity['map_id'],
                map_hash=identity['map_hash'],frame_id='map',acceptance_timeout_s=1,
                feedback_timeout_s=4,cancel_timeout_s=1,execution_timeout_s=120)
            sequence=0;finished=False;active_start=None
            for tick in range(len(data['task'])):
                if finished:continue
                t=tick*DT;fresh=bool(data['state'][tick,lane,2]);mask=data['mask'][tick,lane]
                candidates=tuple(NavigationCandidate(i,'continue' if i==0 else 'navigate',NAMES[i],
                    None if i==0 else (*route['points'][NAMES[i]],0.,0.),
                    None if i==0 else 'decision-grid',None if i==0 else 'static-time-proxy',
                    legal=bool(mask[i]),reachable=bool(mask[i])) for i in range(9))
                snapshot=CandidateSnapshot('uc',identity['map_id'],identity['map_hash'],'map',tick,t,1.,candidates)

                def record(decision,now):
                    nonlocal active_start
                    for command in decision.commands:
                        event=dict(lane=lane,t_s=now,kind=command.kind,task_id=command.task_id,reason=command.reason,
                            goal=None if command.candidate is None else command.candidate.candidate_id,
                            fresh=fresh,session_finished=finished)
                        log.write(json.dumps(event)+'\n')
                        if command.kind=='send_goal':
                            totals['goals']+=1;totals['closed_gate_sends']+=not fresh
                            totals['illegal_sends']+=not mask[command.candidate.candidate_id]
                            totals['terminal_sends']+=finished
                            active_start=event
                            exe.feedback(task_id=command.task_id,status='accepted',sampled_at_s=now,now_s=now)
                        if command.kind=='cancel_goal':totals['cancels']+=1

                if data['invalidated'][tick,lane] and exe.active is not None:
                    record(exe.stop(now_s=t,reason='BT_invalidated_or_recovery_override'),t)
                if data['changed'][tick,lane]:
                    task=int(data['task'][tick,lane]);sequence+=1
                    intent=TaskIntent(task,sequence,tick,t,2.)
                    record(exe.propose(intent,snapshot,now_s=t,alive=True,pose_valid=fresh,frame_ready=True),t)
                if exe.active is not None and exe.state=='canceling':
                    task_id=exe.active.task_id
                    exe.feedback(task_id=task_id,status='cancel_accepted',sampled_at_s=t+.2,now_s=t+.2)
                    assert exe.active is not None
                    exe.feedback(task_id=task_id,status='canceled',sampled_at_s=t+.5,now_s=t+.5)
                    if active_start is not None:outcomes.append(dict(**active_start,outcome='canceled',end_s=t+.5))
                    active_start=None
                    record(exe.dispatch_pending(snapshot,now_s=t+.5,alive=True,pose_valid=fresh,frame_ready=True),t+.5)
                if exe.active is not None and data['remaining_after'][tick,lane]<=0:
                    task_id=exe.active.task_id
                    exe.feedback(task_id=task_id,status='succeeded',sampled_at_s=t+DT,now_s=t+DT)
                    totals['arrivals']+=1
                    if active_start is not None:outcomes.append(dict(**active_start,outcome='arrived',end_s=t+DT))
                    active_start=None
                elif exe.active is not None:
                    exe.feedback(task_id=exe.active.task_id,status='progress',sampled_at_s=t+DT,now_s=t+DT)
                if data['done'][tick,lane]:
                    record(exe.finish_session(session_id=session,now_s=t+DT),t+DT);finished=True
                    probe=exe.propose(TaskIntent(1,sequence+1,tick,t+DT,2.),snapshot,now_s=t+DT,
                                      alive=True,pose_valid=True,frame_ready=True)
                    assert probe.reason=='session_finished' and not probe.commands
                    totals['post_terminal_rejections']+=1
                    if active_start is not None:outcomes.append(dict(**active_start,outcome='session_ended',end_s=t+DT))
    write_json(out/'outcomes.json',outcomes)
    write_json(out/'summary.json',dict(**totals,trace_sha256=sha256(trace_path),
        evidence='offline interface replay only; 500ms synthetic cancel terminal, not coupled to course motion or Nav2',
        navigation_log_sha256=sha256(out/'navigation.jsonl')))
    assert totals['closed_gate_sends']==totals['illegal_sends']==totals['terminal_sends']==0


def replay_run(run,prepared,out):
    out.mkdir(parents=True,exist_ok=False);entries={};totals={}
    for trace in sorted(run.glob('*_dev_selected_trace.npz')):
        folder=out/trace.stem;replay(trace,prepared,folder)
        item=json.loads((folder/'summary.json').read_text());entries[trace.stem]=item
        for key,value in item.items():
            if type(value) is int:totals[key]=totals.get(key,0)+value
    if not entries:raise ValueError('No dev-selected frozen traces')
    write_json(out/'summary.json',dict(**totals,by_trace=entries,
        evidence='independent offline interface replay on 32 scenarios per condition/model, not navigation-coupled evaluation'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--trace',type=Path);group.add_argument('--run',type=Path)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.trace is not None:replay(a.trace,a.prepared,a.out)
    else:replay_run(a.run,a.prepared,a.out)
