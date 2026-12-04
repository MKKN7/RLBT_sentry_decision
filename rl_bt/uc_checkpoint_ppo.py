"""On-policy PPO for a finite stopping replay with a BT-filtered action set."""
from __future__ import annotations

from dataclasses import dataclass
from math import tanh

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

WAIT, RETURN = 0, 1


@dataclass(frozen=True, slots=True)
class Episode:
    """At each presented frame both actions are legal; missing frames auto-continue."""
    observations: tuple[tuple[float, ...], ...]
    return_rewards: tuple[float, ...]
    at_ms: tuple[int, ...]

    @classmethod
    def from_course(cls, course, *, margin_weight=0.):
        if not 0 <= margin_weight < .5:
            raise ValueError("Margin shaping must not override a terminal win change")
        rows = course["labels"]
        exact = course["exact"]
        times = tuple(r["at_ms"] for r in rows)
        if tuple(sorted(set(times))) != times:
            raise ValueError("Expected distinct causal checkpoint times")
        for r in rows:
            if (r["at_ms"] not in exact or r["win_delta"] != exact[r["at_ms"]]["win_delta"]
                    or not r["sampled_motion_ms"] <= r["received_motion_ms"] <= r["at_ms"]
                    or r["win_delta"] not in (-1, 0, 1)):
                raise ValueError("Checkpoint is unsupported by the ledger or observation prefix")
        rewards = tuple(r["win_delta"] for r in rows)
        if margin_weight:
            rewards = tuple(r + margin_weight*tanh(exact[at]["margin_delta_milli"]/20_000)
                            for r, at in zip(rewards, times, strict=True))
        return cls(tuple(tuple(r["motion"]) for r in rows), rewards, times)


class ActorCritic(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dims, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh())
        self.actor = nn.Linear(32, 2)
        self.critic = nn.Linear(32, 1)

    def forward(self, obs):
        z = self.encoder(obs)
        return self.actor(z), self.critic(z).flatten()


@torch.no_grad()
def interact(model, episodes, *, generator=None):
    """Current-policy interaction: WAIT advances; RETURN terminates this branch."""
    batch = len(episodes)
    final = torch.zeros(batch)
    decisions = {}
    active = list(range(batch))
    frames = []
    for t in range(max((len(e.at_ms) for e in episodes), default=0)):
        active = [i for i in active if t < len(episodes[i].at_ms)]
        if not active:
            break
        x = torch.tensor([episodes[i].observations[t] for i in active], dtype=torch.float32)
        logits, v = model(x)
        dist = Categorical(logits=logits)
        if generator is None:
            action = logits.argmax(-1)
        else:
            action = torch.multinomial(dist.probs, 1, generator=generator).flatten()
        ids = torch.tensor(active, dtype=torch.long)
        frames.append((x, action, dist.log_prob(action), v, ids))
        pending = []
        for i, a in zip(active, action.tolist(), strict=True):
            if a == WAIT:
                pending.append(i)
            else:
                final[i] = episodes[i].return_rewards[t]
                decisions[i] = episodes[i].at_ms[t]
        active = pending
    return frames, final, decisions


def train(episodes, *, seed, iterations=64, batch_size=128, wait_bias=0., log_later=False):
    dims = next(len(e.observations[0]) for e in episodes if e.at_ms)
    torch.manual_seed(seed)
    actor = ActorCritic(dims)
    if wait_bias:
        with torch.no_grad():
            actor.actor.bias[WAIT] += wait_bias
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed+1)
    optimizer = torch.optim.Adam(actor.parameters(), lr=4e-4)
    ledger = []
    for step in range(iterations):
        batch = [episodes[int(i)] for i in rng.integers(len(episodes), size=batch_size)]
        frames, terminal, stops = interact(actor, batch, generator=generator)
        advanced = len(frames[1][-1]) if len(frames) > 1 else 0
        obs, action, old_log, old_v, ids = (torch.cat(parts) for parts in zip(*frames, strict=True))
        target = terminal[ids]   # undiscounted Monte Carlo terminal reward
        advantage = target - old_v
        advantage = (advantage-advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
        updates = 0
        for _ in range(4):
            for mb in np.array_split(rng.permutation(len(action)), max(1, (len(action)+127)//128)):
                logits, value = actor(obs[mb])
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(action[mb])-old_log[mb]).exp()
                adv = advantage[mb]
                policy = -torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean()
                loss = policy+.5*(value-target[mb]).square().mean()-.015*dist.entropy().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), .5)
                optimizer.step()
                updates += 1
        ledger.append(dict(iteration=step+1, episodes=batch_size, decisions=len(action), returns=len(stops),
                           mean_terminal_gain=float(terminal.mean()), optimizer_steps=updates))
        if log_later:
            ledger[-1]["episodes_with_later_decision"] = advanced
    return actor, ledger
