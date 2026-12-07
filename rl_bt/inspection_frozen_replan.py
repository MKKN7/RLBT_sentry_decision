"""Frozen neural tie selection with causal, non-contact task interruptions.

Movement is a static CAD route-time proxy, not Nav2 or a physical stop model.
An interrupted leg keeps a conservative return-prefix cost to every station;
it never teleports to a station. BT owns admission, cancellation and recovery.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from rl_bt.contracts import TaskIntent
from rl_bt.inspection_round_batch import SERVICE_MS
from rl_bt.navigation_contract import CandidateSnapshot, NavigationCandidate, NavigationExecutor


@dataclass(frozen=True)
class Perturbations:
    gate: np.ndarray  # decision ticks plus terminal, layout
    withdraw_ms: np.ndarray  # layout, task; -1 means never
    blocked_site: np.ndarray  # layout
    block_start_ms: np.ndarray
    block_end_ms: np.ndarray


def rank_from_costs(now, first_leg, sites, deadline, reward, legal, travel, period):
    """The existing three-step rule, extended only to an interrupted-leg pose."""
    shape = legal.shape
    width = int(legal.sum(1).max())
    slots = np.argsort(~legal, axis=1, kind="stable")[:, :width]
    sites, deadline, reward, legal, cost = (
        np.take_along_axis(a, slots, axis=1) for a in (sites, deadline, reward, legal, first_leg))
    arrival = now + cost + SERVICE_MS
    legs = travel[sites[:, :, None], sites[:, None, :]]
    nodes = np.arange(width)
    link = (legs >= 0) & (nodes[:, None] != nodes)
    scores = np.full(reward.shape, -1, np.int64)
    tick = lambda t: (t + period - 1) // period * period
    for first in nodes:
        rest = legal & (nodes != first) & legal[:, first, None]
        finish2 = tick(arrival[:, first, None]) + legs[:, first, :] + SERVICE_MS
        second = rest & link[:, first, :] & (finish2 <= deadline)
        finish3 = tick(finish2)[:, :, None] + legs + SERVICE_MS
        third = second[:, :, None] & rest[:, None, :] & link & (finish3 <= deadline[:, None, :])
        follow = np.where(third, reward[:, None, :], 0).max(2)
        scores[:, first] = np.where(legal[:, first], reward[:, first] +
            np.where(second, reward + follow, 0).max(1), -1)
    best = np.lexsort((slots, arrival, deadline, -scores), axis=1)[:, :1]
    choice = np.take_along_axis(slots, best, axis=1)[:, 0]
    top = np.zeros(shape, bool)
    np.put_along_axis(top, slots, legal & (scores == scores.max(1, keepdims=True)), axis=1)
    return choice, top


def public_features(profile, travel, now, first_leg, sites, release, deadline, reward, legal):
    """Identical eight trained features; no future event or outcome is exposed."""
    transit = first_leg + SERVICE_MS
    finish = now + transit
    following = travel[sites[:, :, None], sites[:, None, :]]
    next_tick = (finish + profile.decision_period_ms - 1) // profile.decision_period_ms * profile.decision_period_ms
    possible = next_tick[:, :, None] + following + SERVICE_MS <= deadline[:, None, :]
    possible &= (following >= 0) & legal[:, None, :] & ~np.eye(sites.shape[1], dtype=bool)
    next_reward = np.where(possible, reward[:, None, :], 0).max(2)
    return np.where(legal[..., None], np.stack((transit / 10000., (deadline - finish) / 10000.,
        reward / 10., (now - release) / 10000., (deadline - now) / 10000., next_reward / 10.,
        np.full(legal.shape, 1. - now / profile.duration_ms),
        np.broadcast_to(legal.sum(1)[:, None] / legal.shape[1], legal.shape)), axis=-1), 0.).astype(np.float32)


class OfflineAdmission:
    """Exercise the existing BT→navigation API; all feedback is synthetic."""
    def __init__(self, scene, map_record, stations, lanes):
        self.scene, self.map, self.stations = scene, map_record, stations
        self.executors = [NavigationExecutor(session_id=f"frozen-{scene}-{i}", profile_id=scene,
            map_id=scene+'-anonymous-stations', map_hash=map_record['map_hash'], frame_id='map',
            acceptance_timeout_s=1., feedback_timeout_s=2., cancel_timeout_s=1.,
            execution_timeout_s=1000.) for i in range(lanes)]
        self.sequence = np.zeros(lanes, np.int64)
        self.commands = []
        self.health = dict(alive=True, pose_valid=True, frame_ready=True)

    def submit(self, lane, job, site, now, version, gate):
        if not gate:
            raise AssertionError('Attempted send while BT admission closed')
        executor = self.executors[lane]
        self.sequence[lane] += 1
        xy = self.stations[site]
        candidate = NavigationCandidate(job+1, 'navigate', 'anonymous_inspection',
            (float(xy[0]), float(xy[1]), 0., 0.), 'ordinary-static', 'ordinary')
        snapshot = CandidateSnapshot(self.scene, self.scene+'-anonymous-stations', self.map['map_hash'],
            'map', version, now/1000., .5, (candidate,))
        intent = TaskIntent(job+1, int(self.sequence[lane]), version, now/1000., .5)
        result = executor.propose(intent, snapshot, now_s=now/1000., **self.health)
        if result.status != 'submitted' or [c.kind for c in result.commands] != ['send_goal']:
            raise AssertionError('Navigation interface did not admit the selected task')
        task = executor.active.task_id
        self.commands.append(dict(lane=int(lane), at_ms=int(now), kind='send_goal', task_id=task,
                                  job=int(job), site=int(site), candidate_version=int(version)))
        executor.feedback(task_id=task, status='accepted', sampled_at_s=now/1000., now_s=now/1000.)

    def complete(self, lane, now):
        executor = self.executors[lane]
        task = executor.active.task_id
        executor.feedback(task_id=task, status='succeeded', sampled_at_s=now/1000., now_s=now/1000.)
        self.commands.append(dict(lane=int(lane), at_ms=int(now), kind='synthetic_succeeded', task_id=task))

    def cancel(self, lane, now, reason):
        executor = self.executors[lane]
        task = executor.active.task_id
        result = executor.stop(now_s=now/1000., reason=reason)
        assert [c.kind for c in result.commands] == ['cancel_goal']
        executor.feedback(task_id=task, status='cancel_accepted', sampled_at_s=now/1000., now_s=now/1000.)
        assert executor.active is not None  # cancel ACK is not a terminal result
        self.commands.append(dict(lane=int(lane), at_ms=int(now), kind='cancel_goal', task_id=task, reason=reason))

    def canceled(self, lane, now):
        executor = self.executors[lane]
        task = executor.active.task_id
        executor.feedback(task_id=task, status='canceled', sampled_at_s=now/1000., now_s=now/1000.)
        stale = executor.feedback(task_id=task, status='succeeded', sampled_at_s=now/1000., now_s=now/1000.)
        assert stale.reason == 'stale_or_unknown_task'
        self.commands.append(dict(lane=int(lane), at_ms=int(now), kind='synthetic_cancel_terminal', task_id=task))

    def finish(self, now):
        for lane, executor in enumerate(self.executors):
            result = executor.finish_session(session_id=executor.session_id, now_s=now/1000.)
            self.commands.extend(dict(lane=lane, at_ms=now, kind=c.kind, task_id=c.task_id,
                                      reason=c.reason) for c in result.commands)
            assert executor.pending is None


def simulate(profile, course, perturbations, *, scene, map_record, stations, model=None):
    """No learning: BT opens a tie set, a frozen network ranks within that set.

    Ordinary completed tasks and forced cancellation are distinct. New task
    dispatch is prohibited until a synthetic cancellation terminal receipt one
    decision tick later. Closed observation/clock gates do not cancel an already
    committed job. A newly reported blocked destination cancels its inbound leg.
    """
    p, travel = perturbations, course.travel_ms
    n, k = course.tasks.shape
    ticks = np.arange(0, profile.duration_ms+1, profile.decision_period_ms)
    if (p.gate.shape != (len(ticks), n) or p.gate.dtype != bool or p.withdraw_ms.shape != (n,k)
            or any(np.asarray(a).shape != (n,) for a in (p.blocked_site,p.block_start_ms,p.block_end_ms))
            or p.gate[-1].any()):
        raise ValueError('Invalid public perturbation schedule')
    ids = np.arange(n)
    inf = 2**50
    metric = np.where(travel >= 0, travel, inf)
    root = metric[course.origin].copy()
    origin_metric = root.copy()
    active = np.full(n, -1, np.int64)
    begin = np.full(n, -1, np.int64)
    until = np.full(n, -1, np.int64)
    motion_ms = np.zeros(n, np.int64)
    cancel_until = np.full(n, -1, np.int64)
    finished = np.full((n,k), -1, np.int64)
    attempts = np.zeros((n,k), np.int32)
    points, switched, forced_switches = np.zeros((3,n), np.int64)
    last_job = np.full(n,-1,np.int64)
    needs_replan = np.full(n,'opening',dtype='U32')
    records, inferences = [], []
    record_index = np.full(n,-1,np.int64)
    blocked_frames = np.zeros(n,np.int64)
    interrupted_transit = np.zeros(n,np.int64)
    adapter = OfflineAdmission(scene,map_record,stations,n)
    previous_gate = np.ones(n,bool)
    for tick,now in enumerate(ticks):
        # Actual proxy completion precedes a report at the same decision tick.
        done = ids[(active>=0) & (until<=now)]
        for lane in done:
            job=active[lane]
            adapter.complete(lane,int(now))
            finished[lane,job]=until[lane]
            points[lane]+=course.reward[lane,job]
            records[record_index[lane]]['outcome']='completed'
            records[record_index[lane]]['finished_at_ms']=int(until[lane])
            root[lane]=metric[course.tasks[lane,job]]
            active[lane]=-1
            needs_replan[lane]='completed'
        for lane in ids[(cancel_until>=0)&(cancel_until<=now)]:
            adapter.canceled(lane,int(now))
            cancel_until[lane]=-1
        if now == profile.duration_ms:
            adapter.finish(int(now))
            break
        withdrawn = (p.withdraw_ms>=0)&(p.withdraw_ms<=now)
        blocked = (p.block_start_ms<=now)&(now<p.block_end_ms)
        canceled=[]
        for lane in ids[active>=0]:
            job=active[lane]
            reason=('task_withdrawn' if withdrawn[lane,job] else
                    'route_unreachable' if blocked[lane] and course.tasks[lane,job]==p.blocked_site[lane] else None)
            if reason is None:
                continue
            adapter.cancel(lane,int(now),reason)
            elapsed=min(int(now-begin[lane]),int(motion_ms[lane]))
            remaining=max(0,int(motion_ms[lane])-elapsed)
            # Prefix backtracking always retained. A blocked forward route is not.
            costs=origin_metric[lane]+elapsed
            if reason!='route_unreachable':
                costs=np.minimum(costs,remaining+metric[course.tasks[lane,job]])
            root[lane]=np.minimum(costs,inf)
            interrupted_transit[lane]+=elapsed
            records[record_index[lane]].update(outcome=reason,interrupted_at_ms=int(now),
                                               residual_min_station_eta_ms=int(root[lane].min()))
            active[lane]=-1
            cancel_until[lane]=now+profile.decision_period_ms
            needs_replan[lane]=reason
            canceled.append(lane)
        opened=p.gate[tick]
        recovered=opened&~previous_gate&(active<0)&(cancel_until<0)
        needs_replan[recovered]='observation_or_link_recovery'
        previous_gate=opened
        blocked_frames+=(~opened)
        free=ids[(active<0)&(cancel_until<0)&opened]
        if not len(free):
            continue
        sites=course.tasks[free]
        first=np.take_along_axis(root[free],sites,axis=1)
        deadline=np.minimum(course.deadline_ms[free],profile.duration_ms)
        legal=(finished[free]<0)&~withdrawn[free]&(course.release_ms[free]<=now)&(first<inf)
        legal&=(now+first+SERVICE_MS<=deadline)
        legal&=~(blocked[free,None]&(sites==p.blocked_site[free,None]))
        valid=legal.any(1)
        free,first,legal,sites,deadline=(a[valid] for a in (free,first,legal,sites,deadline))
        if not len(free):
            continue
        reward=np.where(legal,course.reward[free],0)
        release=np.where(legal,course.release_ms[free],0)
        public_sites=np.where(legal,sites,0)
        public_deadline=np.where(legal,deadline,0)
        rule,top=rank_from_costs(int(now),first,public_sites,public_deadline,reward,legal,travel,profile.decision_period_ms)
        picked=rule.copy()
        neural=(top.sum(1)>1) if model is not None else np.zeros(len(free),bool)
        if neural.any():
            x=public_features(profile,travel,int(now),first[neural],public_sites[neural],release[neural],
                public_deadline[neural],reward[neural],legal[neural])
            inputs=np.concatenate((x,legal[neural,...,None].astype(np.float32)),axis=-1)
            with torch.inference_mode():
                logits,_=model(torch.from_numpy(inputs),torch.from_numpy(top[neural]))
                scores=logits.cpu().numpy()
            actions=scores.argmax(1)
            if not np.isfinite(scores[top[neural]]).all():
                raise FloatingPointError('Nonfinite legal neural scores')
            picked[neural]=actions
            for index,local in enumerate(np.flatnonzero(neural)):
                inferences.append(dict(lane=int(free[local]),at_ms=int(now),action=int(actions[index]),
                    bt_action=int(rule[local]),changed_from_bt=bool(actions[index]!=rule[local]),
                    reason=str(needs_replan[free[local]]),inputs=inputs[index],mask=top[local],
                    logits=scores[index],dispatch_index=len(records)+int(local)))
        if not legal[np.arange(len(free)),picked].all():
            raise AssertionError('Illegal policy output')
        for local,lane in enumerate(free):
            job=int(picked[local]);old=int(last_job[lane]);cause=str(needs_replan[lane])
            adapter.submit(lane,job,int(course.tasks[lane,job]),int(now),tick,bool(opened[lane]))
            changed=old>=0 and old!=job
            switched[lane]+=changed
            forced_switches[lane]+=changed and cause in ('task_withdrawn','route_unreachable','observation_or_link_recovery')
            active[lane]=job
            begin[lane]=now
            motion_ms[lane]=first[local,job]
            until[lane]=now+motion_ms[lane]+SERVICE_MS
            origin_metric[lane]=root[lane]
            attempts[lane,job]+=1
            last_job[lane]=job
            record_index[lane]=len(records)
            records.append(dict(lane=int(lane),at_ms=int(now),job=job,site=int(course.tasks[lane,job]),
                previous_job=old,changed=bool(changed),cause=cause,neural=bool(neural[local]),
                bt_action=int(rule[local]),changed_from_bt=bool(neural[local] and job!=rule[local]),
                eta_ms=int(motion_ms[lane]),deadline_ms=int(deadline[local,job]),
                planned_finish_ms=int(until[lane]),outcome='in_flight',finished_at_ms=None))
            needs_replan[lane]='committed'
    # Every admitted job must either finish or be explicitly canceled, never credited on send.
    assert all(row['outcome']!='in_flight' for row in records)
    assert all(not e.pending and e.active is None and e.state=='finished' for e in adapter.executors)
    final_withdrawn=(p.withdraw_ms>=0)&(p.withdraw_ms<=profile.duration_ms)
    lost=(finished<0)&~final_withdrawn
    return dict(points=points,completed=(finished>=0).sum(1),finished_at=finished,attempts=attempts,
        switches=switched,disruption_switches=forced_switches,deadline_loss=np.where(lost,course.reward,0).sum(1),
        withdrawn_value=np.where(final_withdrawn,course.reward,0).sum(1),blocked_frames=blocked_frames,
        interrupted_transit_ms=interrupted_transit,dispatches=records,inferences=inferences,
        navigation_commands=adapter.commands)
