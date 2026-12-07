"""NumPy signal-policy inference with existing main gates and received ledger.

This adapter cannot publish, execute a BT cancellation, or trigger radar buffs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_bt.uc_selector_numpy import NumpySelector
from rl_bt.uc_signal_observation import encode_signals, signals_from_ledger
from rl_bt.uc_tempo_source_gate import ValidatedTempoShadow

SCHEMA = 'uc_signal_observation_v1'


class SignalShadow:
    def __init__(self, weights, settings, ledger, *, map_hash, bindings=None, field_to_map=None):
        self.model = NumpySelector(weights)
        self.settings, self.ledger = settings, ledger
        self.bindings, self.transform = bindings, field_to_map
        self.gate = ValidatedTempoShadow(self, robot_id=ledger.sentry_id, map_hash=map_hash)
        self.last_stamp = None
        self.sequence = 0

    @classmethod
    def from_export(cls, root, seed, ledger, **kwargs):
        root = Path(root); path = root/'numpy_export'/f'{seed}.npz'
        check = json.loads((root/'numpy_export/verification.json').read_text())
        if (not check['passed'] or hashlib.sha256(path.read_bytes()).hexdigest()
                != check['models'][str(seed)]['export_sha256']):
            raise ValueError('Unverified signal model export')
        settings = json.loads((root/'registration.json').read_text())['settings']
        with np.load(path) as f:
            weights = {k: f[k] for k in f.files}
        return cls(weights, settings, ledger, **kwargs)

    def recommend(self, envelope):
        if envelope.get('session_id') != self.ledger.session_id:
            raise ValueError('Mismatched source session')
        if envelope.get('schema') != SCHEMA:
            raise ValueError('Wrong signal observation schema')
        now = float(np.asarray(envelope['raw']['now_s']).reshape(-1)[0])
        ms = round(now*1000)
        if abs(ms-now*1000) > 1e-5:
            raise ValueError('Millisecond reconciliation required')
        self.snapshot = self.ledger.snapshot(at_ms=ms)
        self.source_times = envelope['source_times']
        return self.gate.infer(envelope)

    def infer(self, raw, *, schema, session_id, observation_version, candidate_version):
        now = float(np.asarray(raw['now_s']).reshape(-1)[0])
        if self.last_stamp is not None and now <= self.last_stamp:
            return dict(candidate_id=None, dispatch_allowed=False, reason='duplicate_or_reverse_clock')
        if not observation_version or not candidate_version:
            return dict(candidate_id=None, dispatch_allowed=False, reason='missing_observation_or_candidate_version')
        names = ('referee_self', 'referee_structures', 'referee_control', 'navigation')
        age = [now-self.source_times[k]['sample_s'] for k in names]
        signals = signals_from_ledger(self.snapshot, required_age_s=age, required_valid=[True]*4,
                                      field_to_map=self.transform)
        normalized = dict(raw, signals=signals)
        encoded = encode_signals(normalized, self.settings['geometry'], np.asarray(self.settings['stations']['xy'])[:9],
            bindings=self.bindings, max_incoming_multiplier=self.settings['max_incoming_multiplier'],
            buff_unknown_blocks_pressure=self.settings['buff_unknown_blocks_pressure'])
        s, c, mask = encoded.tensors()
        logits, _, _ = self.model.forward(s, c, mask)
        choice = int(logits.argmax(1)[0]); self.sequence += 1; self.last_stamp = now
        allowed = encoded.critical_fresh[0] and not encoded.missing_bindings
        active = int(np.asarray(raw['target']).reshape(-1)[0])
        own = signals['own_buff'][0]
        buff_ok = signals['own_buff_valid'][0] and signals['own_buff_age_s'][0] <= 2
        pressure_ok = buff_ok and (100-own[2]+own[3])/100 <= self.settings['max_incoming_multiplier']
        if not self.settings['buff_unknown_blocks_pressure']:
            pressure_ok |= not buff_ok
        return dict(candidate_id=choice if allowed else None, shadow_choice=choice,
                    dispatch_allowed=False, mode='shadow_only', schema=SCHEMA, sequence=self.sequence,
                    reasons=list(encoded.missing_bindings), candidate_version=candidate_version,
                    issued_s=now, ttl_s=2, bt_should_review_active=active in (1, 2, 3, 8) and not pressure_ok,
                    cancellation_acknowledged=False, signal_features_consumed=True)
