"""Verified CPU ONNX actor for the same shadow-only decision interface."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_tempo_runtime import TempoShadowRuntime
from rl_bt.uc_tempo_observation import SCHEMA


class OnnxTempoActor(nn.Module):
    def __init__(self,path,contract,*,model_seed):
        import onnxruntime as ort
        super().__init__();path=Path(path)
        data=json.loads(Path(contract).read_text())
        if data['schema']!=SCHEMA:raise ValueError('ONNX observation schema mismatch')
        if data['artifacts'][str(model_seed)]['onnx_sha256']!=sha256(path):
            raise ValueError('ONNX artifact hash mismatch')
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        if [x.name for x in self.session.get_inputs()]!=['state','candidates','mask']:
            raise ValueError('Unexpected ONNX input contract')

    def forward(self,state,candidates,mask):
        values=self.session.run(None,dict(state=state.detach().cpu().numpy().astype(np.float32),
            candidates=candidates.detach().cpu().numpy().astype(np.float32),mask=mask.detach().cpu().numpy().astype(bool)))
        return torch.from_numpy(values[0]),torch.from_numpy(values[1]),torch.zeros(state.shape[0])


def load_onnx_shadow(path,contract,*,model_seed,session_id,bindings=None):
    return TempoShadowRuntime(OnnxTempoActor(path,contract,model_seed=model_seed),
                              session_id=session_id,bindings=bindings)
