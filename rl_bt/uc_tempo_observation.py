"""One raw-feature encoder shared by tempo simulation and deployment shadow.

This does not parse referee frames or claim that ROS topics are connected.
Bindings must be independently verified before dispatch can be admitted.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

SCHEMA='uc_tempo_observation_v1'
STATE_FIELDS=('elapsed_fraction','self_hp_fraction','fresh','observed_hp_drop_fraction',
    'enemy_outpost_fraction','enemy_base_fraction','own_base_fraction','enemy_base_exposed',
    'teammate_request','report_age_scaled','quiet_scaled','simulated_spin','remaining_scaled',
    'recovery_latch','dock_scaled','current_risk',*[f'current_task_{i}' for i in range(9)],
    'control_difference_scaled','own_control_scaled','enemy_control_scaled','pending_task_scaled',
    'pending_wait_scaled','observed_own_base_loss_scaled','observed_enemy_base_loss_scaled')
REQUIRED_BINDINGS=('referee_hp_and_structures','referee_control','bt_candidate_version_and_mask',
                   'navigation_pose_eta_and_arrival','received_risk_cue_with_age','task_and_pending_intent_state',
                   'equipment_capability_calibration')


@dataclass(frozen=True)
class EncodedTempoObservation:
    state: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray
    critical_fresh: np.ndarray
    dispatch_allowed: np.ndarray
    missing_bindings: tuple[str,...]

    def tensors(self):return self.state,self.candidates,self.mask


def encode_tempo(raw,*,bindings=None,ttl_s=2.):
    """Encode a batch in seconds, HP, control points and stable candidate IDs.

    ``sample_at_s`` is acquisition time, not arrival time. An adapter upstream
    must reconcile clock domains and compute history from received packets.
    ``mask`` comes from BT; it is never inferred from neural logits.
    """
    ids=np.asarray(raw['target'],int);n=len(ids);row=np.arange(n)
    def vec(key,dtype=float):
        value=np.asarray(raw[key],dtype=dtype)
        if value.ndim==0:value=np.full(n,value,dtype=dtype)
        if value.shape!=(n,) or not np.isfinite(value).all():raise ValueError(f'Invalid {key}')
        return value
    def matrix(key,dtype=float):
        value=np.asarray(raw[key],dtype=dtype)
        if value.shape!=(n,9) or not np.isfinite(value).all():raise ValueError(f'Invalid {key}')
        return value
    if np.any((ids<0)|(ids>8)):raise ValueError('Unknown task ID')
    now=vec('now_s');sample=vec('sample_at_s');received=vec('received_at_s')
    if np.any(sample>received) or np.any(received>now):raise ValueError('Future or mismatched clock')
    age=now-sample;fresh=(age<=ttl_s)&vec('alive',bool)&~vec('finished',bool)
    hp=vec('hp');outpost=vec('outpost_hp');enemy=vec('enemy_base_hp');own=vec('own_base_hp')
    if (np.any((hp<0)|(hp>400)) or np.any((outpost<0)|(outpost>1000))
            or np.any((enemy<0)|(enemy>10000)) or np.any((own<0)|(own>10000))):
        raise ValueError('HP outside the declared automatic UC schema')
    mask=matrix('mask',bool).copy();mask[~fresh]=False;mask[~fresh,0]=True
    if not mask.any(1).all():raise ValueError('BT must supply a fallback')
    eta=matrix('eta_s');risk=matrix('risk');cue_age=matrix('cue_age_s');valid=matrix('cue_valid',bool)
    if (eta<0).any() or (risk<0).any() or (risk>1).any() or (cue_age<0).any():raise ValueError('Invalid candidate features')
    request=vec('request',bool);quiet=np.maximum(0,now-vec('public_last_hit_s'))
    owncontrol=vec('own_control');enemycontrol=vec('enemy_control');pending=vec('pending',int)
    if np.any((pending<0)|(pending>8)):raise ValueError('Unknown pending task ID')
    state=np.column_stack((now/420,hp/400,fresh,vec('hp_drop')/400,outpost/1000,enemy/10000,own/10000,
        vec('base_exposed',bool),request,np.minimum(age,10)/10,np.minimum(quiet,10)/10,vec('spin',bool),
        vec('remaining_s')/40,vec('latch',bool),vec('dock_s')/10,risk[row,ids],
        *[ids==i for i in range(9)],(owncontrol-enemycontrol)/420,owncontrol/420,enemycontrol/420,
        pending/8,np.maximum(0,vec('pending_due_s')-now)/4,
        vec('observed_own_base_loss')/1000,vec('observed_enemy_base_loss')/1000)).astype(np.float32)
    state[~fresh,1:9]=0;state[~fresh,15]=0
    c=np.zeros((n,9,19),np.float32);c[:,:,:9]=np.eye(9)[None]
    c[:,:,9]=np.minimum(eta,100)/40;c[:,:,10]=risk
    c[:,:,11]=ids[:,None]==np.arange(9);c[:,:,12]=mask
    c[:,:,13]=vec('capability')[:,None]
    c[:,:,14]=np.maximum(0,1-eta/35)*request[:,None];c[:,:,15]=np.maximum(0,1-eta/60)
    c[:,:,16]=np.minimum(np.maximum(0,now-vec('last_switch_s')),10)[:,None]/10
    c[:,:,17]=valid;c[:,:,18]=np.minimum(cue_age,10)/10
    c[~fresh,:,10]=0
    missing=tuple(k for k in REQUIRED_BINDINGS if (bindings or {}).get(k)!='verified')
    return EncodedTempoObservation(state,c,mask,fresh,fresh&not_missing(missing),missing)


def not_missing(values):return not values
