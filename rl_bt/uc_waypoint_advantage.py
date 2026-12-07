"""Small fitted option-advantage network and conservative BT composition.

The network estimates a simulated return difference from the BT's action.
Abstention leaves BT's normal cadence intact. No module here publishes commands.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class WaypointAdvantage(nn.Module):
    def __init__(self, output_components=1):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(71, 64), nn.Tanh(),
                                   nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, output_components))

    def forward(self, state, candidates, mask, bt_candidate):
        row = torch.arange(len(state), device=state.device)
        reference = candidates[row, bt_candidate]
        baseline = torch.nn.functional.one_hot(bt_candidate, 9).to(state.dtype)
        x = torch.cat((state[:, None].expand(-1, 9, -1), candidates,
                       reference[:, None].expand(-1, 9, -1), baseline[:, :, None]), -1)
        scores = self.score(x).squeeze(-1)
        advantage = scores - scores[row, bt_candidate, None]
        return advantage.masked_fill(~mask if advantage.ndim==2 else ~mask[:,:,None], 0)


def constrained_gain(mean, std, objective_constraints=None):
    if mean.ndim==2:return mean,std
    if mean.shape[-1]!=3 or objective_constraints is None:
        raise ValueError('Three component predictions require declared constraints')
    allowed=((mean[:,:,1]>=-objective_constraints['terminal_tolerance'])
             &(mean[:,:,2]>=-objective_constraints['time_tolerance']))
    return np.where(allowed,mean[:,:,0],-1e6),std[:,:,0]


def predict_advantage(models, observation, bt_candidate, *, target_scale=10, objective_constraints=None,
                      return_components=False):
    values = tuple(torch.as_tensor(x) for x in observation)
    bt = torch.as_tensor(bt_candidate, dtype=torch.long)
    with torch.inference_mode():
        predictions = torch.stack([m(*values, bt) for m in models]) / target_scale
    mean=predictions.mean(0).numpy();std=predictions.std(0,unbiased=False).numpy()
    gain=constrained_gain(mean,std,objective_constraints)
    return (*gain,mean,std) if return_components else gain


class AdvantageController:
    """Event-triggered options; rejecting an option reproduces the original BT.

    Member disagreement is an engineering abstention score, not a calibrated
    confidence interval. Freshness, legality and recovery always take priority.
    """
    def __init__(self, lanes, config, *, margin=0., disagreement=0.):
        self.config = config
        self.margin = margin
        self.disagreement = disagreement
        self.active = np.full(lanes, -1, int)
        self.until = np.full(lanes, -1.)
        self.last_check = np.full(lanes, -1e6)
        self.previous = None

    def select(self, observation, bt_candidate, mean=None, std=None):
        s, c, mask = observation
        n = len(s)
        row = np.arange(n)
        bt = np.asarray(bt_candidate, int)
        if (s.shape != (n, 32) or c.shape != (n, 9, 19) or mask.shape != (n, 9)
                or bt.shape != (n,) or np.any((bt < 0) | (bt >= 9))
                or not mask[row, bt].all()):
            raise ValueError('Expected received UC schema and legal BT fallback')
        now = s[:, 0] * 420
        if self.previous is not None and np.any(now < self.previous[0][:, 0] * 420 - 1e-4):
            raise ValueError('Decision clock moved backwards')
        fresh = s[:, 2] > .5
        free = fresh & (s[:, 13] < .5) & (mask.sum(1) > 1)
        urgent = np.zeros(n, bool)
        if self.previous is not None:
            old, oldc = self.previous
            urgent |= (s[:, 4] <= 0) != (old[:, 4] <= 0)
            urgent |= (s[:, 8] > .5) != (old[:, 8] > .5)
            urgent |= (old[:, 13] > .5) & (s[:, 13] < .5)
            urgent |= fresh & (old[:, 2] < .5)
            urgent |= (s[:, 12] <= 1e-6) & (old[:, 12] > 1e-6)
            valid = c[:, :, 17] > .5
            urgent |= (np.where(valid, np.abs(c[:, :, 10] - oldc[:, :, 10]), 0).max(1)
                       >= self.config['risk_change_trigger'])
        valid_active = (self.active >= 0) & mask[row, np.maximum(0, self.active)]
        urgent |= (self.active >= 0) & ~valid_active
        holding = free & valid_active & (now < self.until - 1e-4) & ~urgent
        due = free & ~holding & (urgent | (now - self.last_check >=
                                          self.config['periodic_seconds'] - 1e-4))
        self.active[~holding] = -1
        action = bt.copy()
        owner = np.full(n, 'BT', dtype='<U16')
        action[holding] = self.active[holding]
        owner[holding] = 'RL_commit'
        considered = np.zeros(n, bool)
        gain = np.zeros(n)
        if mean is not None and std is not None:
            mean = np.asarray(mean, float)
            std = np.asarray(std, float)
            if mean.shape != (n, 9) or std.shape != (n, 9):
                raise ValueError('Expected per-candidate ensemble advantage')
            finite = np.isfinite(mean).all(1) & np.isfinite(std).all(1) & (std >= 0).all(1)
            score = np.where(mask, mean - self.disagreement * std, -np.inf)
            score[row, bt] = 0
            choice = score.argmax(1)
            gain = score[row, choice]
            considered = due & finite
            accepted = considered & (choice != bt) & (gain > self.margin)
            action[~finite] = bt[~finite]
            owner[~finite] = 'BT'
            self.active[~finite] = -1
            action[accepted] = choice[accepted]
            owner[accepted] = 'RL'
            self.active[accepted] = choice[accepted]
            self.until[accepted] = now[accepted] + self.config['option_seconds']
        self.last_check[due] = now[due]
        self.previous = (s.copy(), c.copy())
        return action, dict(owner=owner, considered=considered, predicted_gain=gain,
                            urgent=urgent, holding=holding)


class _EnsembleActor(nn.Module):
    def __init__(self, models, target_scale, objective_constraints=None):
        super().__init__()
        self.members = nn.ModuleList(models)
        self.target_scale = target_scale
        self.objective_constraints = objective_constraints
        self.reference = None

    def forward(self, state, candidates, mask):
        bt = torch.full((len(state),), self.reference, dtype=torch.long, device=state.device)
        values = torch.stack([model(state,candidates,mask,bt) for model in self.members]) / self.target_scale
        mean = values.mean(0)
        self.component_mean = mean.detach().cpu().numpy()
        self.component_std = values.std(0,unbiased=False).detach().cpu().numpy()
        self.last_mean,self.last_std = constrained_gain(self.component_mean,self.component_std,
                                                        self.objective_constraints)
        ranking=torch.as_tensor(self.last_mean,device=state.device,dtype=state.dtype)
        return ranking.masked_fill(~mask,-1e9), torch.zeros((len(state),2)), torch.zeros(len(state))


class AdvantageTempoShadow:
    """Use the existing identity/source gates; return intents without publishing."""
    def __init__(self, models, config, *, selection, session_id, bindings=None):
        from rl_bt.uc_tempo_runtime import TempoShadowRuntime
        self.actor = _EnsembleActor(models,config['target_scale'],config.get('objective_constraints'))
        self.runtime = TempoShadowRuntime(self.actor,session_id=session_id,bindings=bindings)
        self.controller = AdvantageController(1,config,**selection)

    def infer(self, raw, **identity):
        from dataclasses import replace
        from rl_bt.uc_tempo_observation import encode_tempo
        bt = raw.get('bt_fallback_candidate_id')
        if type(bt) is not int or not 0<=bt<9:
            raise ValueError('BT must supply an explicit fallback candidate ID')
        obs = encode_tempo(raw)
        if len(obs.state)!=1 or not obs.mask[0,bt]:
            raise ValueError('Expected one robot and a legal BT fallback')
        self.actor.reference = bt
        if obs.state[0,0]>=1:self.runtime.finished=True
        result = self.runtime.infer(raw,**identity)
        action,info = self.controller.select(obs.tensors(),np.array([bt]),
                                             self.actor.last_mean,self.actor.last_std)
        if result['intent'] is not None:
            result['intent'] = replace(result['intent'],candidate_id=int(action[0]))
        result.update(task_id=int(action[0]),decision_owner=str(info['owner'][0]),
                      predicted_gain=float(info['predicted_gain'][0]),simulated_posture=None,
                      posture_owner='BT',estimated_advantage=self.actor.last_mean[0].tolist(),
                      member_disagreement=self.actor.last_std[0].tolist(),
                      component_mean=self.actor.component_mean[0].tolist())
        return result
