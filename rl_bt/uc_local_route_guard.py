"""BT cancellation from a fresh local route receipt, independent of referee age.

Produces a cancellation state patch only. A real navigation action cancellation
requires an upstream executor acknowledgement; this module has no publishers.
"""
from __future__ import annotations

import numpy as np


def cancel_unavailable(active,pending,remaining,unavailable,*,now_s,sampled_at_s,
                       source_valid,expected_map_sha256,report_map_sha256,
                       report_sequence,last_sequence,ttl_s=.5):
    active=np.asarray(active,int);pending=np.asarray(pending,int);remaining=np.asarray(remaining,float)
    unavailable=np.asarray(unavailable,bool);n=len(active)
    if (active.shape!=(n,) or pending.shape!=(n,) or remaining.shape!=(n,) or unavailable.shape!=(n,9)
            or ((active<0)|(active>8)|(pending<0)|(pending>8)).any()
            or not np.isfinite(remaining).all() or (remaining<0).any()):
        raise ValueError('Invalid BT task state')
    def vector(value,dtype):
        result=np.broadcast_to(np.asarray(value,dtype),(n,)).copy()
        if not np.isfinite(result).all():raise ValueError('Invalid receipt metadata')
        return result
    now=vector(now_s,float);sample=vector(sampled_at_s,float)
    seq=vector(report_sequence,np.int64);previous=vector(last_sequence,np.int64)
    if (sample>now).any() or ttl_s<=0:raise ValueError('Invalid local clock/TTL')
    map_ok=bool(expected_map_sha256) and expected_map_sha256==report_map_sha256
    accepted=vector(source_valid,bool)&(now-sample<=ttl_s)&(seq>previous)&map_ok
    row=np.arange(n)
    clear_active=accepted&(active>0)&unavailable[row,active]
    clear_pending=accepted&(pending>0)&unavailable[row,pending]
    return dict(active=np.where(clear_active,0,active),pending=np.where(clear_pending,0,pending),
        remaining=np.where(clear_active,0,remaining),clear_active=clear_active,clear_pending=clear_pending,
        last_sequence=np.where(accepted,seq,previous),accepted=accepted,
        cancellation_needs_executor_ack=True,actuation=False)
