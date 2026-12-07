"""NumPy-only, read-only pressure selector with explicit style and source checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from rl_bt.uc_pressure_observation import encode_pressure
from rl_bt.uc_selector_numpy import NumpySelector


class PressureShadow:
    def __init__(self,weights,geometry,*,ttl_s=2):
        self.model=NumpySelector(weights);self.geometry=geometry;self.ttl_s=ttl_s
        self.last_stamp=None;self.seq=0

    @classmethod
    def from_export(cls,root,seed):
        root=Path(root);p=root/'numpy_export'/f'{seed}.npz'
        verification=json.loads((root/'numpy_export/verification.json').read_text())
        if not verification['passed'] or hashlib.sha256(p.read_bytes()).hexdigest()!=verification['models'][str(seed)]['export_sha256']:
            raise ValueError('Unverified pressure artifact')
        registration=json.loads((root/'registration.json').read_text())
        with np.load(p) as f:weights={k:f[k] for k in f.files}
        return cls(weights,registration['settings']['geometry'])

    def recommend(self,raw,*,bindings=None,candidate_version=''):
        encoded=encode_pressure(raw,self.geometry,bindings=bindings,ttl_s=self.ttl_s)
        if len(encoded.state)!=1:raise ValueError('One robot per adapter')
        now=float(np.asarray(raw['now_s']).reshape(-1)[0]);reasons=list(encoded.missing_bindings)
        if self.last_stamp is not None and now<=self.last_stamp:
            return dict(candidate_id=None,dispatch_allowed=False,reasons=['duplicate_or_reverse_clock'],seq=self.seq)
        if not candidate_version:reasons.append('missing_candidate_version')
        if not encoded.critical_fresh[0]:reasons.append('stale_or_terminal_observation')
        s,c,m=encoded.tensors();logits,_,_=self.model.forward(s,c,m)
        action=int(logits.argmax(1)[0]);self.seq+=1;self.last_stamp=now
        return dict(candidate_id=action if not reasons else None,shadow_choice=action,
            attack_preference=float(s[0,32]),candidate_version=candidate_version,seq=self.seq,
            issued_s=now,ttl_s=self.ttl_s,bt_forced=bool(m.sum()==1),dispatch_allowed=False,
            mode='shadow_only',reasons=reasons,not_actuation=True)
