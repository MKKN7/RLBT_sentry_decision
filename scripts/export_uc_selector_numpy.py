"""Export selected comparison weights with Torch/NumPy parity and CPU timings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_bt.uc_selector_numpy import NumpySelector,NumpyReturnTransformer
from scripts.uc_selector_experiment import build_agent,digest,load
from scripts.prepare_uc_mission_course import write_json


def export(root):
    out=root/'numpy_export';out.mkdir(exist_ok=False)
    settings,_,_,_=load(root);rng=np.random.default_rng(95423);report={}
    for kind in settings['algorithms']:
        for seed in settings['model_seeds']:
            agent=build_agent(root,kind,seed);weights={k:v.numpy() for k,v in agent.model.state_dict().items()}
            path=out/f'{kind}_{seed}.npz';np.savez_compressed(path,**weights)
            numpy=NumpyReturnTransformer(weights) if kind=='dt' else NumpySelector(weights,recurrent=kind=='ppo_gru')
            errors=[];timings=[];disagreements=0;hidden_t=hidden_n=None
            if kind=='dt':
                length=settings['context'];s=rng.normal(0,.5,(1,length,32)).astype(np.float32)
                c=rng.normal(0,.5,(1,length,9,23)).astype(np.float32);m=rng.random((1,length,9))>.3;m[:,:,0]=True
                a=rng.integers(0,9,(1,length));rtg=np.full((1,length),.3,np.float32);t=np.arange(length)[None]
                inputs=(s,c,m,a,rtg,t)
                with torch.no_grad():reference=agent.model(*[torch.as_tensor(x) for x in inputs]).numpy()
                for i in range(120):
                    start=time.perf_counter();value=numpy.forward(*inputs);elapsed=(time.perf_counter()-start)*1000
                    if i>=20:timings.append(elapsed)
                errors.append(float(np.abs(reference[m]-value[m]).max()))
                disagreements+=int((reference.argmax(-1)!=value.argmax(-1)).sum())
            else:
                for i in range(120):
                    s=rng.normal(0,.5,(1,32)).astype(np.float32);c=rng.normal(0,.5,(1,9,23)).astype(np.float32)
                    m=rng.random((1,9))>.3;m[:,0]=True
                    with torch.no_grad():reference,rv,hidden_t=agent.model(*[torch.as_tensor(x) for x in [s,c,m]],hidden_t)
                    start=time.perf_counter();value,nv,hidden_n=numpy.forward(s,c,m,hidden_n);elapsed=(time.perf_counter()-start)*1000
                    if i>=20:timings.append(elapsed)
                    errors.append(float(np.abs(reference.numpy()[m]-value[m]).max()))
                    errors.append(float(np.abs(rv.numpy()-nv).max()))
                    disagreements+=int((reference.argmax(-1).numpy()!=value.argmax(-1)).sum())
            report[f'{kind}_{seed}']=dict(max_abs_error=max(errors),argmax_disagreements=disagreements,
                p50_ms=float(np.quantile(timings,.5)),p95_ms=float(np.quantile(timings,.95)),
                weight_sha256=digest(root/'models'/f'{kind}_{seed}.pt'),export_sha256=digest(path),
                recurrent=kind=='ppo_gru',context=settings['context'] if kind=='dt' else None)
    passed=all(x['max_abs_error']<1e-4 and x['argmax_disagreements']==0 for x in report.values())
    write_json(out/'verification.json',dict(passed=passed,models=report,
        inference_source_sha256=digest('rl_bt/uc_selector_numpy.py'),batch=1,
        measurement='workstation CPU NumPy forward only; not NUC/ROS/Nav2 end-to-end',
        deployment='shadow only; source bindings, timestamp/mask checks and shared encoder are upstream'))
    if not passed:raise ValueError('NumPy export parity failed')
    print(json.dumps(dict(passed=passed,models=len(report))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trained',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);export(a.trained)
