Contents of https://github.com/ikostrikov/implicit_q_learning/blob/master/actor.py:
<p>implicit\_q\_learning/actor.py at master · ikostrikov/implicit\_q\_learning · GitHub</p>

Skip to content

## Navigation Menu

Sign inSign in

Sign up

Appearance settingsYou signed in with another tab or window. Reload to refresh your session. You signed out in another tab or window. Reload to refresh your session. You switched accounts on another tab or window. Reload to refresh your session. Dismiss alert
## Repository navigation

## Expand file tree

/

# actor.py

Copy path

More file actions

More file actions

## Latest commit

## History

History

History30 lines (21 loc) · 986 Bytes

/

# actor.py

Copy path

## File metadata and controls

30 lines (21 loc) · 986 BytesRawCopy raw fileDownload raw file

Open symbols panel

Edit and raw actions123456789101112131415161718192021222324252627282930from typing import Tupleimport jaximport jax.numpy as jnpfrom common import Batch, InfoDict, Model, Params, PRNGKeydef update(key: PRNGKey, actor: Model, critic: Model, value: Model,batch: Batch, temperature: float) -> Tuple[Model, InfoDict]:v = value(batch.observations)q1, q2 = critic(batch.observations, batch.actions)q = jnp.minimum(q1, q2)exp\_a = jnp.exp((q - v) \* temperature)exp\_a = jnp.minimum(exp\_a, 100.0)def actor\_loss\_fn(actor\_params: Params) -> Tuple[jnp.ndarray, InfoDict]:dist = actor.apply({'params': actor\_params},batch.observations,training=True,rngs={'dropout': key})log\_probs = dist.log\_prob(batch.actions)actor\_loss = -(exp\_a \* log\_probs).mean()return actor\_loss, {'actor\_loss': actor\_loss, 'adv': q - v}new\_actor, info = actor.apply\_gradient(actor\_loss\_fn)return new\_actor, info
## Footer

© 2026 GitHub, Inc.You can’t perform that action at this time.
