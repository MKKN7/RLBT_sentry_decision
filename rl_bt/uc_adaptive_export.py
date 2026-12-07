"""Verified full-input export loader; core is an experiment control only."""
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_bt.uc_adaptive_shadow import AdaptiveShadow


def load_adaptive_shadow(root, seed, ledger, **kwargs):
    root = Path(root); name = f'full_{seed}'
    verification = json.loads((root/'numpy_export/verification.json').read_text())
    item = verification['models'].get(name)
    if not verification['passed'] or item is None or item['input_mode'] != 'full':
        raise ValueError('Verified full-input adaptive model required')
    path = root/'numpy_export'/f'{name}.npz'
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if sha(path) != item['export_sha256'] or sha(root/'models'/f'{name}.pt') != item['weight_sha256']:
        raise ValueError('Adaptive export or original weight changed')
    registration = json.loads((root/'registration.json').read_text())
    for name in ('rl_bt/uc_adaptive_observation.py', 'rl_bt/uc_adaptive_shadow.py',
                 'rl_bt/uc_signal_observation.py', 'rl_bt/uc_source_ledger.py',
                 'rl_bt/uc_selector_numpy.py'):
        if sha(name) != registration['sources'][name]:
            raise ValueError('Adaptive input/inference source changed: '+name)
    with np.load(path) as f:
        weights = {k: f[k].copy() for k in f.files}
    return AdaptiveShadow(weights, registration['settings'], ledger, **kwargs)
