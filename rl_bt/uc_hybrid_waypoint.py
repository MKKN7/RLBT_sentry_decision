"""BT lifecycle plus frozen RL waypoint ranking, without a learned-BT contest.

The selector does not generate masks, compare incomparable head probabilities,
or publish navigation commands. Event triggers reconsider the same legal set.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WaypointDecision:
    candidate_id: int
    owner: str
    reason: str
    reconsidered: bool
    network_candidate: int | None


class HybridWaypointSelector:
    def __init__(self,config):
        self.config=config;self.last_now=None;self.last_decision=None;self.last_task=None
        self.last_outpost=None;self.last_request=None;self.last_latch=False
        self.last_risk=None;self.last_mask=None;self.last_arrived=False;self.last_pending=0
        if not 0<config['minimum_commitment_s']<=config['periodic_reconsider_s']:
            raise ValueError('Commitment must be positive and no longer than reconsideration period')

    def select(self,state,candidates,mask,*,bt_candidate,network_logits=None):
        s=np.asarray(state,float);c=np.asarray(candidates,float);m=np.asarray(mask,bool)
        if s.shape!=(32,) or c.shape!=(9,19) or m.shape!=(9,) or not m.any():
            raise ValueError('Expected the UC tempo observation schema')
        if not np.isfinite(s).all() or not np.isfinite(c).all():raise ValueError('Nonfinite observation')
        if not 0<=bt_candidate<9 or not m[bt_candidate]:raise ValueError('BT fallback must be legal')
        now=float(s[0]*420);task=int(np.argmax(s[16:25]));pending=int(round(s[28]*8))
        if self.last_now is not None and now<self.last_now-1e-4:raise ValueError('Decision time went backwards')
        arrived=s[12]<=1e-6 and task>0;fresh=s[2]>.5;latch=s[13]>.5
        reasons=[]
        if self.last_now is None:reasons.append('startup')
        else:
            if arrived and (not self.last_arrived or task!=self.last_task):reasons.append('arrival')
            if self.last_task not in (None,0) and not m[self.last_task]:reasons.append('goal_invalidated')
            if (s[4]<=0)!=(self.last_outpost<=0):reasons.append('outpost_changed')
            if bool(s[8]>.5)!=self.last_request:reasons.append('request_changed')
            if self.last_latch and not latch:reasons.append('recovery_released')
            valid=c[:,17]>.5
            if valid.any() and np.max(np.abs(c[valid,10]-self.last_risk[valid]))>=self.config['risk_change_trigger']:
                reasons.append('risk_changed')
        elapsed=np.inf if self.last_decision is None else now-self.last_decision
        if elapsed>=self.config['periodic_reconsider_s']-1e-4:reasons.append('periodic')
        network=None
        if network_logits is not None:
            logits=np.asarray(network_logits,float)
            if logits.shape==(9,) and np.isfinite(logits).all():network=int(np.where(m,logits,-np.inf).argmax())
        if not fresh:
            decision=WaypointDecision(bt_candidate,'BT','observation_gate',False,network)
        elif latch or m.sum()==1:
            decision=WaypointDecision(bt_candidate,'BT','recovery_or_single_legal_action',False,network)
        elif network is None:
            decision=WaypointDecision(bt_candidate,'BT','network_unavailable',False,None)
            self.last_decision=now
        else:
            urgent=any(x in reasons for x in ['startup','goal_invalidated','outpost_changed','request_changed','recovery_released'])
            due=bool(reasons) and (urgent or elapsed>=self.config['minimum_commitment_s']-1e-4)
            if due:
                decision=WaypointDecision(network,'RL','+'.join(reasons),True,network);self.last_decision=now
            else:
                # Reissue pending intent so a temporary reconsideration pause does
                # not reset its admission deadline; the executor de-duplicates it.
                keep=pending if pending>0 and m[pending] else (task if task>0 and m[task] else 0)
                if not m[keep]:keep=bt_candidate
                decision=WaypointDecision(keep,'BT_execution','task_commitment',False,network)
        self.last_now=now;self.last_task=task;self.last_outpost=s[4];self.last_request=bool(s[8]>.5)
        self.last_latch=latch;self.last_risk=c[:,10].copy();self.last_mask=m.copy()
        self.last_arrived=arrived;self.last_pending=pending
        return decision


class HybridTempoShadow:
    """Compose with existing validated runtime; inherit its admission decision."""
    def __init__(self,runtime,selector):self.runtime=runtime;self.selector=selector

    def infer(self,raw,*,bt_candidate=None,**identity):
        from dataclasses import replace
        from rl_bt.uc_tempo_observation import encode_tempo
        result=self.runtime.infer(raw,**identity)
        obs=encode_tempo(raw)
        if bt_candidate is None:bt_candidate=raw.get('bt_fallback_candidate_id')
        if type(bt_candidate) is not int:raise ValueError('BT must supply an explicit fallback candidate ID')
        decision=self.selector.select(obs.state[0],obs.candidates[0],obs.mask[0],
            bt_candidate=bt_candidate,network_logits=result['logits'])
        if result['intent'] is not None:result['intent']=replace(result['intent'],candidate_id=decision.candidate_id)
        result.update(task_id=decision.candidate_id,decision_owner=decision.owner,decision_reason=decision.reason,
                      network_candidate=decision.network_candidate,posture_owner='external BT; network posture is diagnostic')
        return result
