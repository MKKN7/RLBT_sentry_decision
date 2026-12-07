"""Freeze all evaluation metadata, then run the predeclared final stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import digest,source_files


def run(root):
    freeze=root/'evaluation_envelope.json'
    if not freeze.exists():
        if (root/'final').exists():raise ValueError('Cannot register an evaluation envelope after final access')
        if not (root/'frozen_selection.json').exists():raise ValueError('Training/selection not finished')
        files=[root/name for name in ['registration.json','identities.npz','travel.npy','offline.npz',
            'dataset_manifest.json','training_return_budgets.json','frozen_selection.json','history_ablation_registration.json',
            'fault_registration.json']]
        files+=list((root/'models').glob('*.pt'))+list((root/'models').glob('*.json'))
        sources=source_files()+['rl_bt/uc_selector_numpy.py','rl_bt/uc_selector_shadow.py',
            'scripts/export_uc_selector_numpy.py','scripts/report_uc_selector_comparison.py',
            'scripts/evaluate_uc_selector_memory_ablation.py','scripts/evaluate_uc_selector_faults.py','scripts/run_uc_selector_final.py']
        write_json(freeze,dict(time=time.time(),files={str(p.relative_to(root)):digest(p) for p in files},
            sources={p:digest(p) for p in sources},selection_changes_allowed=False))
    envelope=json.loads(freeze.read_text())
    def validate():
        for path,value in envelope['files'].items():
            if digest(root/path)!=value:raise ValueError('Frozen evaluation input changed: '+path)
        for path,value in envelope['sources'].items():
            if digest(path)!=value:raise ValueError('Frozen evaluation source changed: '+path)
    stages=[('final/summary.json','scripts.uc_selector_experiment',['evaluate','--out',str(root)]),
            ('history_ablation/summary.json','scripts.evaluate_uc_selector_memory_ablation',['evaluate','--trained',str(root)]),
            ('faults/summary.json','scripts.evaluate_uc_selector_faults',['evaluate','--trained',str(root)]),
            ('numpy_export/verification.json','scripts.export_uc_selector_numpy',['--trained',str(root)]),
            ('delivery_audit.json','scripts.report_uc_selector_comparison',['--trained',str(root)])]
    for marker,module,args in stages:
        validate()
        if (root/marker).exists():continue
        subprocess.run([sys.executable,'-m',module,*args],check=True)
    validate();print(json.dumps(dict(stage='delivery_complete',out=str(root))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trained',type=Path,required=True)
    run(p.parse_args().trained)
