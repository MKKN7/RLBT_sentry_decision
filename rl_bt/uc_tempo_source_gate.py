"""Identity and per-source freshness gate ahead of the shared shadow encoder."""
from __future__ import annotations
import math
import numpy as np
from rl_bt.uc_tempo_observation import SCHEMA

TIMED_SOURCES=('referee_self','referee_structures','referee_control','navigation','bt_candidates')


class ValidatedTempoShadow:
    """Consume a reconciled snapshot; never subscribe, invent data, or publish."""
    def __init__(self,runtime,*,robot_id,map_hash,frame_id='map',ttl_s=2.):
        if not robot_id or not map_hash:raise ValueError('Expected robot and map identity required')
        self.runtime=runtime;self.robot_id=robot_id;self.map_hash=map_hash;self.frame_id=frame_id
        self.ttl_s=ttl_s;self.last_sources={};self.last_now=-1.;self.finished=False

    def infer(self,envelope):
        identity=(envelope.get('profile'),envelope.get('robot_id'),envelope.get('map_hash'),envelope.get('frame_id'))
        if identity!=('uc',self.robot_id,self.map_hash,self.frame_id):
            raise ValueError('Wrong UC robot/map/frame identity')
        if envelope.get('candidate_ids')!=list(range(9)):raise ValueError('Candidate slot identity mismatch')
        raw=envelope['raw'];now=float(raw['now_s']);times=envelope.get('source_times',{})
        if not math.isfinite(now) or now<0:raise ValueError('Invalid decision time')
        if now<self.last_now:raise ValueError('Decision clock moved backwards')
        self.last_now=now
        self.finished|=now>=420 or bool(np.asarray(raw['finished']).any())
        if self.finished:return dict(intent=None,reason='session_finished')
        for source in TIMED_SOURCES:
            item=times.get(source)
            if item is None:return dict(intent=None,reason=f'missing_source_timestamp:{source}')
            sample=item['sample_s'];received=item['received_s'];sequence=item['sequence']
            if not all(type(v) in (int,float) and math.isfinite(v) for v in [sample,received]):
                raise ValueError('Source timestamps must be finite')
            if type(sequence) is not int or sequence<0:raise ValueError('Source sequence required')
            if not 0<=sample<=received<=now:raise ValueError('Source clocks not reconciled')
            if now-sample>self.ttl_s:return dict(intent=None,reason=f'stale_source:{source}')
            prior=self.last_sources.get(source)
            if prior is not None and (sequence<prior[0] or sample<prior[1]):
                return dict(intent=None,reason=f'out_of_order_source:{source}')
            if prior is not None and sequence==prior[0] and sample!=prior[1]:
                raise ValueError('Retransmission changed acquisition timestamp')
        self.last_sources={k:(v['sequence'],v['sample_s']) for k,v in times.items() if k in TIMED_SOURCES}
        # Real planners commonly report infinite ETA for an unreachable point.
        # Only BT-blocked candidates may receive the finite encoding sentinel.
        normalized=dict(raw);eta=np.asarray(raw['eta_s'],float);mask=np.asarray(raw['mask'],bool)
        if eta.shape!=mask.shape:raise ValueError('Candidate ETA/mask shape mismatch')
        if ((~np.isfinite(eta))&mask).any():raise ValueError('Legal candidate has no finite route ETA')
        normalized['eta_s']=np.where(np.isfinite(eta),eta,100.)
        return self.runtime.infer(normalized,schema=envelope['schema'],session_id=envelope['session_id'],
            observation_version=envelope['observation_version'],candidate_version=envelope['candidate_version'])
