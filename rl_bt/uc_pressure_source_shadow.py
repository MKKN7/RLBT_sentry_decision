"""Join existing per-source main gates and a radar/buff sidecar for shadow use.

The frozen 34/27 MLP does not consume the new sidecar. Logits are not utilities
and are never mixed with the older continue/return utility model.
"""
import numpy as np

from rl_bt.uc_tempo_observation import SCHEMA
from rl_bt.uc_tempo_source_gate import ValidatedTempoShadow


class _RecommendRuntime:
    def __init__(self, shadow, bindings):
        self.shadow, self.bindings = shadow, bindings

    def infer(self, raw, *, schema, session_id, observation_version, candidate_version):
        if schema != SCHEMA or not observation_version:
            raise ValueError('Wrong raw-observation schema or missing version')
        return self.shadow.recommend(raw, bindings=self.bindings, candidate_version=candidate_version)


class SourceAwarePressureShadow:
    def __init__(self, shadow, ledger, *, map_hash, frame_id='map', bindings=None):
        self.ledger = ledger
        self.gate = ValidatedTempoShadow(_RecommendRuntime(shadow, bindings),
                                         robot_id=ledger.sentry_id, map_hash=map_hash, frame_id=frame_id)

    def recommend(self, envelope):
        if envelope.get('session_id') != self.ledger.session_id:
            raise ValueError('Main observation and sidecar belong to different sessions')
        now = float(np.asarray(envelope['raw']['now_s']).reshape(-1)[0])
        ms = round(now*1000)
        if abs(now*1000-ms) > 1e-5:
            raise ValueError('Reconciled millisecond decision clock required')
        sidecar = self.ledger.snapshot(at_ms=ms)
        main = self.gate.infer(envelope)
        return dict(recommendation=main, telemetry=sidecar, dispatch_allowed=False,
                    sidecar_consumed_by_frozen_actor=False, rule_utility_combined=False)
