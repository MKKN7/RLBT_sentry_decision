"""NumPy-only shadow adapter with explicit raw-bonus semantics and history."""
import numpy as np

from rl_bt.uc_adaptive_observation import SCHEMA, ReceivedRiskHistory, encode_adaptive
from rl_bt.uc_signal_observation import signals_from_ledger
from rl_bt.uc_signal_shadow import SignalShadow


class AdaptiveShadow(SignalShadow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.risk_history = ReceivedRiskHistory(1)

    def recommend(self, envelope):
        if envelope.get('schema') != SCHEMA:
            raise ValueError('Wrong adaptive input schema; raw attack bonus required')
        if envelope.get('session_id') != self.ledger.session_id:
            raise ValueError('Mismatched source session')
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
        risk_age = np.asarray(raw['cue_age_s'], float)
        trend = self.risk_history.update(raw['risk'], raw['cue_valid'], now-risk_age, now)
        normalized = dict(raw, signals=signals, risk_trend=trend)
        encoded = encode_adaptive(normalized, self.settings['geometry'], np.asarray(self.settings['stations']['xy'])[:9],
            bindings=self.bindings, max_incoming_multiplier=self.settings['max_incoming_multiplier'],
            buff_unknown_blocks_pressure=self.settings['buff_unknown_blocks_pressure'])
        logits, _, _ = self.model.forward(*encoded.tensors())
        choice = int(logits.argmax(1)[0]); self.sequence += 1; self.last_stamp = now
        accepted = encoded.critical_fresh[0] and not encoded.missing_bindings
        return dict(candidate_id=choice if accepted else None, shadow_choice=choice, dispatch_allowed=False,
            mode='shadow_only', schema=SCHEMA, sequence=self.sequence, candidate_version=candidate_version,
            reasons=list(encoded.missing_bindings), issued_s=now, ttl_s=2,
            raw_attack_semantics='bonus_percentage', network_attack_semantics='effective_percentage',
            risk_history='adjacent fresh received samples; gap resets baseline',
            cancellation_acknowledged=False)
