"""NumPy task recommendation adapter. No navigation or actuation publisher.

The BT supplies the current candidate mask/version on every tick. ROS sources,
map registration, semantic correspondence and physical feasibility must be
validated upstream; exporting weights does not validate any of those bindings.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_bt.uc_selector_geometry import geometry_features
from rl_bt.uc_selector_numpy import NumpySelector,NumpyReturnTransformer
from rl_bt.uc_tempo_observation import encode_tempo


EXTRA_BINDINGS=('uc_static_map_registration','candidate_semantics_and_version')


def encode_shadow(raw,geometry,*,bindings=None,ttl_s=2):
    features,allowed=geometry_features(geometry)
    raw=dict(raw);raw['mask']=np.asarray(raw['mask'],bool)&allowed
    raw['mask'][~raw['mask'].any(1),0]=True
    encoded=encode_tempo(raw,bindings=bindings,ttl_s=ttl_s)
    candidates=np.concatenate((encoded.candidates,np.broadcast_to(features,(len(encoded.state),9,4))),-1)
    missing=encoded.missing_bindings+tuple(k for k in EXTRA_BINDINGS if (bindings or {}).get(k)!='verified')
    return replace(encoded,candidates=candidates,missing_bindings=missing,
                   dispatch_allowed=encoded.critical_fresh & (not bool(missing)))


class SelectorShadow:
    """One complete, fixed-rate session per adapter. Recommendations only."""
    def __init__(self,weights,geometry,*,kind='ppo',initial_rtg=0,context=16,gamma=.997,ttl_s=2):
        self.model=NumpyReturnTransformer(weights) if kind=='dt' else NumpySelector(weights,recurrent=kind=='ppo_gru')
        self.kind=kind;self.geometry=geometry;self.initial_rtg=float(initial_rtg)
        self.context=context;self.gamma=gamma;self.ttl_s=ttl_s;self.reset()

    def reset(self):
        self.hidden=None;self.history=[];self.budget=np.array([self.initial_rtg],np.float32)
        self.last_stamp=None;self.seq=0

    @classmethod
    def from_export(cls,root,kind,seed):
        root=Path(root);verification=json.loads((root/'numpy_export/verification.json').read_text())
        key=f'{kind}_{seed}';path=root/'numpy_export'/f'{key}.npz'
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if not verification['passed'] or actual!=verification['models'][key]['export_sha256']:
            raise ValueError('Unverified NumPy weight artifact')
        settings=json.loads((root/'registration.json').read_text())['settings']
        meta=json.loads((root/'models'/f'{key}.json').read_text())
        with np.load(path) as f:weights={k:f[k] for k in f.files}
        return cls(weights,settings['geometry'],kind=kind,initial_rtg=meta['rtg'] or 0,
                   context=settings['context'],gamma=settings['gamma'])

    def recommend(self,raw,*,bindings=None,candidate_version='',previous_received_reward=None,
                  previous_submitted_action=None):
        encoded=encode_shadow(raw,self.geometry,bindings=bindings,ttl_s=self.ttl_s)
        if len(encoded.state)!=1:raise ValueError('One robot/session per shadow adapter')
        stamp=float(np.asarray(raw['now_s']).reshape(-1)[0])
        reasons=list(encoded.missing_bindings)
        if not candidate_version:reasons.append('missing_candidate_version')
        if self.last_stamp is not None and stamp<=self.last_stamp:
            return dict(candidate_id=None,dispatch_allowed=False,reasons=['duplicate_or_reverse_clock'],seq=self.seq)
        if self.kind in ['dt','ppo_gru'] and self.last_stamp is not None and abs(stamp-self.last_stamp-2)>1e-6:
            return dict(candidate_id=None,dispatch_allowed=False,reasons=['stateful_policy_requires_2s_ticks'],seq=self.seq)
        if not encoded.critical_fresh[0]:reasons.append('stale_or_terminal_observation')
        s,c,m=encoded.tensors()
        if self.kind=='dt':
            if self.last_stamp is not None:
                if previous_received_reward is None:
                    return dict(candidate_id=None,dispatch_allowed=False,reasons=['missing_causal_received_reward'],seq=self.seq)
                if previous_submitted_action is None:
                    return dict(candidate_id=None,dispatch_allowed=False,reasons=['missing_bt_accepted_task'],seq=self.seq)
                accepted=int(previous_submitted_action)
                if accepted!=previous_submitted_action or not 0<=accepted<9:
                    raise ValueError('BT-accepted task must be a discrete ID')
                value=float(previous_received_reward)
                if not np.isfinite(value):raise ValueError('Finite causal reward required')
                self.history[-1][3][0]=accepted
                self.budget=((self.budget-value)/self.gamma).astype(np.float32)
            self.history.append([s.copy(),c.copy(),m.copy(),np.zeros(1,np.int64),self.budget.copy()])
            self.history=self.history[-self.context:]
            hs,hc,hm,ha,hr=[np.stack(v,1) for v in zip(*self.history)]
            # Deployment ticks must preserve the trained 2-second temporal scale.
            tick=int(round(stamp/2))
            if not 0<=tick<=210:raise ValueError('Clock outside UC session')
            times=np.arange(tick-len(self.history)+1,tick+1)[None]
            if (times<0).any():raise ValueError('Invalid DT tick history')
            logits=self.model.forward(hs,hc,hm,ha,hr,times)[:,-1]
        else:logits,_,self.hidden=self.model.forward(s,c,m,self.hidden)
        action=int(logits.argmax(1)[0]);self.seq+=1;self.last_stamp=stamp
        return dict(candidate_id=action if not reasons else None,shadow_choice=action,
            candidate_version=candidate_version,seq=self.seq,issued_s=stamp,ttl_s=self.ttl_s,
            bt_forced=bool(m.sum()==1),dispatch_allowed=False,reasons=reasons,
            mode='shadow_only',not_actuation=True)
