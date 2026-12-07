"""Causal buff/radar features shared by training and NumPy deployment.

The old pressure columns are retained in order. Missing data is represented by
zero feature values together with false validity and its actual sample age.
"""
from dataclasses import replace

import numpy as np

from rl_bt.uc_pressure_observation import encode_pressure

STATE_DIM = 55
CAND_DIM = 33
SIGNAL_BINDINGS = ('own_buff_source_and_clock', 'radar_forwarding_and_clock',
                   'referee_field_to_map_transform', 'independent_main_source_times')
BUFF_KEYS = ('recovery_pct_per_s', 'cooling_per_s', 'defense_pct', 'vulnerability_pct', 'attack_pct')


def radar_features(signal, candidate_xy):
    xy = np.asarray(signal['enemy_xy'], float)
    points = np.asarray(candidate_xy, float)
    if xy.ndim != 3 or xy.shape[1:] != (4, 2) or points.shape != (9, 2):
        raise ValueError('Expected four registered enemy XY and nine candidate XY')
    buffs = np.asarray(signal['enemy_buffs'], float)
    if buffs.shape != (*xy.shape[:2], 5) or not np.isfinite(xy).all() or not np.isfinite(buffs).all():
        raise ValueError('Invalid received radar arrays')
    distance = np.linalg.norm(points[None, :, None, :] - xy[:, None, :, :], axis=-1)
    weight = np.maximum(0, 1-distance/4.2)
    exposure = np.minimum(1, weight.sum(-1)/2.1)
    attack = np.where(weight.sum(-1) > 0, (weight*buffs[:, None, :, 4]/100).sum(-1)
                      / np.maximum(weight.sum(-1), 1e-6), 1.)
    return exposure, attack


def encode_signals(raw, geometry, candidate_xy, *, bindings=None, ttl_s=2,
                   max_incoming_multiplier=1.5, buff_unknown_blocks_pressure=True):
    base = encode_pressure(raw, geometry, bindings=bindings, ttl_s=ttl_s)
    signal = raw['signals']
    n = len(base.state)

    def array(key, shape, *, boolean=False):
        value = np.asarray(signal[key], float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('Invalid signal field '+key)
        if boolean and ((value != 0) & (value != 1)).any():
            raise ValueError('Validity must be boolean')
        return value.astype(bool) if boolean else value

    own = array('own_buff', (n, 5))
    status = array('radar_status', (n, 3))
    required_age = array('required_age_s', (n, 4))
    required_valid = array('required_valid', (n, 4), boolean=True)
    vectors = {key: array(key, (n,), boolean=key.endswith('_valid') or key == 'radio_locked') for key in
               ('own_buff_valid', 'own_buff_age_s', 'status_valid', 'status_age_s', 'radio_locked',
                'position_valid', 'position_age_s', 'enemy_buff_valid', 'enemy_buff_age_s')}
    if (own < 0).any() or (own[:, 2] > 100).any() or (own[:, 3] > 255).any():
        raise ValueError('Invalid own buff percentage')
    if (required_age < 0).any() or any((value < 0).any() for key, value in vectors.items() if key.endswith('_s')):
        raise ValueError('Negative signal age')
    # TTLs are independently checked; a valid flag cannot revive an expired packet.
    own_ok = vectors['own_buff_valid'] & (vectors['own_buff_age_s'] <= ttl_s)
    status_ok = vectors['status_valid'] & (vectors['status_age_s'] <= ttl_s)
    pos_ok = vectors['position_valid'] & vectors['radio_locked'] & (vectors['position_age_s'] <= 1.5)
    buff_ok = vectors['enemy_buff_valid'] & vectors['radio_locked'] & (vectors['enemy_buff_age_s'] <= 1.5)
    fresh = base.critical_fresh & required_valid.all(1) & (required_age <= ttl_s).all(1)
    own_features = np.where(own_ok[:, None], own/np.array([20, 200, 100, 100, 200]), 0)
    status_features = np.where(status_ok[:, None], status/np.array([2, 1, 3]), 0)
    age = lambda x: np.minimum(x, 10)/10
    extras = np.c_[own_features, own_ok, age(vectors['own_buff_age_s']),
                   status_features, status_ok, age(vectors['status_age_s']),
                   vectors['radio_locked'], pos_ok, age(vectors['position_age_s']),
                   buff_ok, age(vectors['enemy_buff_age_s']), age(required_age)]
    state = np.c_[base.state, extras].astype(np.float32)
    exposure, attack = radar_features(signal, candidate_xy)
    candidate_extras = np.stack((np.where(pos_ok[:, None], exposure, 0),
                                 np.where((pos_ok & buff_ok)[:, None], attack/2, 0),
                                 np.broadcast_to(pos_ok[:, None], (n, 9)),
                                 np.broadcast_to(age(vectors['position_age_s'])[:, None], (n, 9)),
                                 np.broadcast_to(buff_ok[:, None], (n, 9)),
                                 np.broadcast_to(age(vectors['enemy_buff_age_s'])[:, None], (n, 9))), -1)
    candidates = np.concatenate((base.candidates, candidate_extras), -1).astype(np.float32)
    mask = base.mask.copy()
    incoming = (100-own[:, 2]+own[:, 3])/100
    pressure_ok = (own_ok & (incoming <= max_incoming_multiplier)) | (~own_ok & (not buff_unknown_blocks_pressure))
    mask[:, [1, 2, 3, 8]] &= pressure_ok[:, None]
    mask[~mask.any(1), 0] = True
    mask[~fresh] = False
    mask[~fresh, 0] = True
    state[:, 2] = fresh
    state[~fresh, 1:9] = 0
    state[~fresh, 15] = 0
    state[~fresh, 33] = 0
    candidates[~fresh, :, 10] = 0
    missing = base.missing_bindings + tuple(k for k in SIGNAL_BINDINGS if (bindings or {}).get(k) != 'verified')
    return replace(base, state=state, candidates=candidates, mask=mask, critical_fresh=fresh,
                   missing_bindings=missing, dispatch_allowed=fresh & (not bool(missing)))


def signals_from_ledger(snapshot, *, required_age_s, required_valid, field_to_map=None):
    """One robot. A supplied transform must already be independently registered."""
    fields = snapshot['fields']
    def read(name):
        item = fields[name]
        return item['value'], bool(item['valid']), 10. if item['age_ms'] is None else item['age_ms']/1000
    own, own_ok, own_age = read('own_buff')
    status_rows = [read(k) for k in ('double_vulnerability_chances', 'enemy_double_vulnerability_active', 'own_encryption_level')]
    xy_rows = [read(f'other_{role}_xy_m') for role in (1, 3, 4, 7)]
    buff_rows = [read(f'other_{role}_buff') for role in (1, 3, 4, 7)]
    xy = np.array([v if ok else (0, 0) for v, ok, _ in xy_rows], float)
    registered = field_to_map is not None
    if registered:
        transform = np.asarray(field_to_map, float)
        if (transform.shape != (3, 3) or not np.isfinite(transform).all()
                or not np.allclose(transform[2], [0, 0, 1])
                or not np.allclose(transform[:2, :2].T@transform[:2, :2], np.eye(2), atol=1e-5)):
            raise ValueError('Expected a registered rigid planar transform')
        xy = (np.c_[xy, np.ones(4)]@transform.T)[:, :2]
    pack = lambda value: [value[k] for k in BUFF_KEYS]
    return dict(own_buff=np.array([pack(own) if own_ok else [0]*5]), own_buff_valid=np.array([own_ok]),
                own_buff_age_s=np.array([own_age]), radar_status=np.array([[v if ok else 0 for v, ok, _ in status_rows]]),
                status_valid=np.array([all(ok for _, ok, _ in status_rows)]),
                status_age_s=np.array([max(a for _, _, a in status_rows)]), radio_locked=np.array([snapshot['radio_locked']]),
                enemy_xy=xy[None], position_valid=np.array([registered and all(ok for _, ok, _ in xy_rows)]),
                position_age_s=np.array([max(a for _, _, a in xy_rows)]),
                enemy_buffs=np.array([[pack(v) if ok else [0]*5 for v, ok, _ in buff_rows]]),
                enemy_buff_valid=np.array([all(ok for _, ok, _ in buff_rows)]),
                enemy_buff_age_s=np.array([max(a for _, _, a in buff_rows)]),
                required_age_s=np.asarray(required_age_s).reshape(1, 4),
                required_valid=np.asarray(required_valid).reshape(1, 4))
