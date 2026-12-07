"""Export selected actor and audit ONNX parity using development observations."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from rl_bt.uc_tempo_learning import TempoPolicy,TempoEnv
from rl_bt.uc_tempo_observation import STATE_FIELDS,SCHEMA,REQUIRED_BINDINGS
from rl_bt.inspection_grouped_dataset import sha256
from scripts.prepare_uc_mission_course import write_json


class Actor(nn.Module):
    def __init__(self,policy):super().__init__();self.policy=policy
    def forward(self,state,candidates,mask):
        logits,posture,_=self.policy(state,candidates,mask)
        return logits,posture


def export(prepared,trained,out):
    import onnxruntime as ort
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((prepared/'config.json').read_text());travel=np.load(prepared/'travel.npy')
    with np.load(prepared/'seeds.npz') as raw:seeds=raw['dev'][:32]
    registration=json.loads((trained/'registration.json').read_text());results={}
    for seed in registration['seeds']:
        model=TempoPolicy();model.load_state_dict(torch.load(trained/f'{seed}_selected.pt',weights_only=True,map_location='cpu'));model.eval()
        actor=Actor(model);path=out/f'{seed}_actor.onnx'
        env=TempoEnv(seeds,travel,cfg);first=env.observe()
        torch.onnx.export(actor,tuple(torch.as_tensor(x[:1]) for x in first),str(path),
            input_names=['state','candidates','mask'],output_names=['task_logits','posture_logits'],
            dynamic_axes={k:{0:'batch'} for k in ['state','candidates','mask','task_logits','posture_logits']},
            opset_version=17,dynamo=False)
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        maximum=0.;mismatch=0;rows=0;times=[]
        for _ in range(210):
            obs=env.observe();inputs=dict(zip(['state','candidates','mask'],obs))
            start=time.perf_counter();actual=session.run(None,inputs);times.append((time.perf_counter()-start)*1000)
            with torch.inference_mode():expected=actor(*(torch.as_tensor(x) for x in obs))
            for a,b in zip(actual,expected):maximum=max(maximum,float(np.max(np.abs(a-b.numpy()))))
            mismatch+=int((actual[0].argmax(-1)!=expected[0].argmax(-1).numpy()).sum())
            mismatch+=int((actual[1].argmax(-1)!=expected[1].argmax(-1).numpy()).sum())
            rows+=len(seeds);env.step(actual[0].argmax(-1),actual[1].argmax(-1))
        assert mismatch==0 and maximum<1e-4
        results[str(seed)]=dict(source_weight_sha256=sha256(trained/f'{seed}_selected.pt'),
            onnx_sha256=sha256(path),parity_rows=rows,max_logit_error=maximum,argmax_mismatches=mismatch,
            workstation_batch32_ms_p50=float(np.median(times)),workstation_batch32_ms_p95=float(np.quantile(times,.95)))
    write_json(out/'contract.json',dict(schema=SCHEMA,state_fields=STATE_FIELDS,
        state_shape=[None,32],candidate_shape=[None,9,19],mask_shape=[None,9],
        units='seconds, HP, control points before shared encoder; float32 encoded state/candidates, bool mask',
        required_source_bindings={k:'unverified' for k in REQUIRED_BINDINGS},
        output='task logits and simulated posture logits only, no navigation or velocity publication',
        verified_scope='development synthetic encoder and ONNX parity on workstation CPU; not NUC timing or ROS integration',
        artifacts=results,physical_deployment_ready=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','trained','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();export(a.prepared,a.trained,a.out)
