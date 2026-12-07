"""Frozen task-intent inference; no ROS, navigation publication or motor I/O."""
from __future__ import annotations
import numpy as np
import torch
from rl_bt.contracts import TaskIntent
from rl_bt.uc_tempo_observation import SCHEMA,encode_tempo


class TempoShadowRuntime:
    def __init__(self,model,*,session_id,bindings=None):
        if not session_id:raise ValueError('Session ID required')
        self.model=model.eval();self.session_id=session_id;self.bindings=bindings or {}
        self.last_version=-1;self.sequence=0;self.finished=False

    def infer(self,raw,*,schema,session_id,observation_version,candidate_version):
        if schema!=SCHEMA or session_id!=self.session_id:raise ValueError('Observation identity mismatch')
        if type(observation_version) is not int or type(candidate_version) is not int or candidate_version<0:
            raise ValueError('Integer observation/candidate version required')
        if observation_version<=self.last_version:raise ValueError('Stale observation version')
        self.last_version=observation_version
        obs=encode_tempo(raw,bindings=self.bindings)
        if obs.state.shape[0]!=1:raise ValueError('Runtime accepts one robot, one snapshot')
        if bool(np.asarray(raw['finished']).any()):self.finished=True
        with torch.inference_mode():
            logits,posture,_=self.model(*(torch.as_tensor(x) for x in obs.tensors()))
        task=int(logits.argmax(-1)[0]);spin=int(posture.argmax(-1)[0])
        reason='session_finished' if self.finished else ('missing_source_bindings' if obs.missing_bindings
                else ('stale_or_dead_snapshot' if not obs.critical_fresh[0] else 'shadow_intent_ready'))
        admitted=not self.finished and bool(obs.dispatch_allowed[0])
        intent=None
        if admitted:
            self.sequence+=1
            intent=TaskIntent(task,self.sequence,candidate_version,float(np.asarray(raw['now_s']).ravel()[0]),2.)
        return dict(task_id=task,simulated_posture=spin,intent=intent,reason=reason,
                    missing_bindings=obs.missing_bindings,logits=logits.numpy()[0].tolist())
