"""Causal pressure-selector additions shared by simulation and shadow adapters."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from rl_bt.uc_selector_shadow import encode_shadow

STATE_DIM=34
CAND_DIM=27
EXTRA_BINDINGS=('teammate_coverage_with_age','own_outpost_received_hp','explicit_attack_preference')


def encode_pressure(raw,geometry,*,bindings=None,ttl_s=2):
    encoded=encode_shadow(raw,geometry,bindings=bindings,ttl_s=ttl_s)
    n=len(encoded.state)
    def vector(key):
        v=np.asarray(raw[key],float)
        if v.ndim==0:v=np.full(n,v)
        if v.shape!=(n,) or not np.isfinite(v).all():raise ValueError('Invalid '+key)
        return v
    def matrix(key):
        v=np.asarray(raw[key],float)
        if v.shape!=(n,9) or not np.isfinite(v).all():raise ValueError('Invalid '+key)
        return v
    preference=vector('attack_preference');ownout=vector('own_outpost_hp')
    cover=matrix('ally_coverage');valid=matrix('ally_valid');age=matrix('ally_age_s');trend=matrix('risk_trend')
    if ((preference<0)|(preference>1)).any() or ((ownout<0)|(ownout>1000)).any():
        raise ValueError('Style/structure outside schema')
    if ((cover<0)|(cover>1)).any() or ((valid!=0)&(valid!=1)).any() or (age<0).any() or (np.abs(trend)>1).any():
        raise ValueError('Invalid received coverage/trend')
    state=np.c_[encoded.state,preference,np.where(encoded.critical_fresh,ownout/1000,0)].astype(np.float32)
    extras=np.stack((cover,valid,np.minimum(age,10)/10,trend),-1).astype(np.float32)
    extras[~encoded.critical_fresh,:,0]=0;extras[~encoded.critical_fresh,:,3]=0
    candidates=np.concatenate((encoded.candidates,extras),-1)
    missing=encoded.missing_bindings+tuple(k for k in EXTRA_BINDINGS if (bindings or {}).get(k)!='verified')
    return replace(encoded,state=state,candidates=candidates,missing_bindings=missing,
                   dispatch_allowed=encoded.critical_fresh&(not bool(missing)))
