"""Official bonus percentages and causal risk history for the existing MLP.

The tensor layout remains 55/33. Raw attack_pct is a bonus (0 is nominal),
whereas the frozen MLP's attack columns encode effective percentage (100).
"""
import numpy as np

from rl_bt.uc_signal_observation import encode_signals

SCHEMA = 'uc_adaptive_observation_v1'


def effective_signals(signals):
    result = dict(signals)
    for key in ('own_buff', 'enemy_buffs'):
        value = np.asarray(signals[key], float).copy()
        if value.shape[-1] != 5 or not np.isfinite(value).all() or (value < 0).any():
            raise ValueError('Invalid raw protocol buff')
        # Cooling remains an additive direct value. No extra multiplication of
        # vulnerability by the radar status flag is performed here.
        value[..., 4] += 100
        result[key] = value
    return result


def encode_adaptive(raw, geometry, candidate_xy, **kwargs):
    return encode_signals(dict(raw, signals=effective_signals(raw['signals'])),
                          geometry, candidate_xy, **kwargs)


def model_inputs(observation, mode='full'):
    if mode == 'full':
        return observation
    if mode != 'core':
        raise ValueError('Unknown input mode')
    state, candidates, mask = observation
    state, candidates = state.copy(), candidates.copy()
    state[..., 34:] = 0
    candidates[..., 27:] = 0
    return state, candidates, mask


class ReceivedRiskHistory:
    """Difference of adjacent fresh received samples, never a future plan.

    Duplicates do not change history; a gap establishes a new baseline. The
    same helper is used by the simulator and the NumPy shadow adapter.
    """
    def __init__(self, lanes, ttl_s=2.):
        self.value = np.zeros((lanes, 9))
        self.sample = np.full((lanes, 9), -np.inf)
        self.valid = np.zeros((lanes, 9), bool)
        self.trend = np.zeros((lanes, 9))
        self.ttl = ttl_s

    def update(self, value, valid, sample_s, now_s):
        value, valid, sample = np.broadcast_arrays(np.asarray(value, float), np.asarray(valid, bool),
                                                  np.asarray(sample_s, float))
        if value.shape != self.value.shape or not np.isfinite(value).all():
            raise ValueError('Invalid received risk history shape')
        if not np.isfinite(sample).all() or (sample > now_s).any():
            raise ValueError('Future or nonfinite risk sample')
        fresh = valid & (now_s-sample <= self.ttl) & (sample >= 0)
        if (fresh & (sample < self.sample)).any():
            raise ValueError('Risk sample went backwards')
        changed = fresh & (sample > self.sample)
        adjacent = changed & self.valid & (sample-self.sample <= self.ttl)
        self.trend[changed] = np.where(adjacent, np.clip(value-self.value, -1, 1), 0)[changed]
        self.value[changed] = value[changed]
        self.sample[changed] = sample[changed]
        self.valid = fresh
        self.trend[~fresh] = 0
        return self.trend.copy()
