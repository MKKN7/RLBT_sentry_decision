"""Versioned, read-only MLP advice plus pure BT intent receipt validation."""
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_bt.uc_adaptive_shadow import AdaptiveShadow


def validate_intent(intent, *, now_s, last_sequence, candidate_version, legal_mask, source_fresh):
    """Validate a proposed task at simulated adoption; never execute it."""
    mask = np.asarray(legal_mask, bool)
    if mask.shape != (9,):
        raise ValueError('Expected nine registered candidates')
    if not source_fresh:
        return dict(accepted=False, reason='source_not_fresh', actuation=False)
    if intent.get('candidate_version') != candidate_version:
        return dict(accepted=False, reason='candidate_version_changed', actuation=False)
    if type(intent.get('sequence')) is not int or intent['sequence'] <= last_sequence:
        return dict(accepted=False, reason='duplicate_or_old_sequence', actuation=False)
    issued, ttl = intent.get('issued_s'), intent.get('ttl_s')
    if not all(type(v) in (int, float) and np.isfinite(v) for v in (now_s, issued, ttl)):
        return dict(accepted=False, reason='invalid_intent_clock', actuation=False)
    if ttl <= 0 or not 0 <= now_s-issued <= ttl:
        return dict(accepted=False, reason='expired_or_future_intent', actuation=False)
    choice = intent.get('candidate_id')
    if type(choice) is not int or not 0 <= choice < 9 or not mask[choice]:
        return dict(accepted=False, reason='candidate_not_legal', actuation=False)
    return dict(accepted=True, candidate_id=choice, sequence=intent['sequence'], actuation=False)


class RobustShadow(AdaptiveShadow):
    def __init__(self, *args, candidate_version, **kwargs):
        if not isinstance(candidate_version, str) or not candidate_version:
            raise ValueError('Registered BT candidate version required')
        self.candidate_version = candidate_version
        super().__init__(*args, **kwargs)

    def recommend(self, envelope):
        if envelope.get('candidate_version') != self.candidate_version:
            return dict(candidate_id=None, dispatch_allowed=False, reason='candidate_version_changed')
        return super().recommend(envelope)


def load_robust_shadow(root, seed, ledger, **kwargs):
    root = Path(root); name = f'aligned_{seed}'
    verification = json.loads((root/'numpy_export/verification.json').read_text())
    item = verification['models'].get(name)
    if not verification['passed'] or item is None:
        raise ValueError('Verified aligned-return model required')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    path = root/'numpy_export'/f'{name}.npz'
    if sha(path) != item['export_sha256'] or sha(root/'models'/f'{name}.pt') != item['weight_sha256']:
        raise ValueError('Robust export or weight changed')
    registration = json.loads((root/'registration.json').read_text())
    for name in ('rl_bt/uc_robust_shadow.py', 'rl_bt/uc_adaptive_observation.py',
                 'rl_bt/uc_adaptive_shadow.py', 'rl_bt/uc_signal_observation.py',
                 'rl_bt/uc_source_ledger.py', 'rl_bt/uc_selector_numpy.py'):
        if sha(name) != registration['sources'][name]:
            raise ValueError('Frozen inference source changed: '+name)
    with np.load(path) as f:
        weights = {k: f[k].copy() for k in f.files}
    return RobustShadow(weights, registration['settings'], ledger, **kwargs)
