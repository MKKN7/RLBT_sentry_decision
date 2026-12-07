Contents of https://github.com/ikostrikov/implicit_q_learning/blob/master/critic.py:
<p>implicit\_q\_learning/critic.py at master · ikostrikov/implicit\_q\_learning · GitHub</p>

Skip to content

## Navigation Menu

Sign inSign in

Sign up

Appearance settingsYou signed in with another tab or window. Reload to refresh your session. You signed out in another tab or window. Reload to refresh your session. You switched accounts on another tab or window. Reload to refresh your session. Dismiss alert
## Repository navigation

## Expand file tree

/

# critic.py

Copy path

More file actions

More file actions

## Latest commit

## History

History

History50 lines (35 loc) · 1.54 KB

/

# critic.py

Copy path

## File metadata and controls

50 lines (35 loc) · 1.54 KBRawCopy raw fileDownload raw file

Open symbols panel

Edit and raw actions1234567891011121314151617181920212223242526272829303132333435363738394041424344454647484950from typing import Tupleimport jax.numpy as jnpfrom common import Batch, InfoDict, Model, Paramsdef loss(diff, expectile=0.8):weight = jnp.where(diff > 0, expectile, (1 - expectile))return weight \* (diff\*\*2)def update\_v(critic: Model, value: Model, batch: Batch,expectile: float) -> Tuple[Model, InfoDict]:actions = batch.actionsq1, q2 = critic(batch.observations, actions)q = jnp.minimum(q1, q2)def value\_loss\_fn(value\_params: Params) -> Tuple[jnp.ndarray, InfoDict]:v = value.apply({'params': value\_params}, batch.observations)value\_loss = loss(q - v, expectile).mean()return value\_loss, {'value\_loss': value\_loss,'v': v.mean(),}new\_value, info = value.apply\_gradient(value\_loss\_fn)return new\_value, infodef update\_q(critic: Model, target\_value: Model, batch: Batch,discount: float) -> Tuple[Model, InfoDict]:next\_v = target\_value(batch.next\_observations)target\_q = batch.rewards + discount \* batch.masks \* next\_vdef critic\_loss\_fn(critic\_params: Params) -> Tuple[jnp.ndarray, InfoDict]:q1, q2 = critic.apply({'params': critic\_params}, batch.observations,batch.actions)critic\_loss = ((q1 - target\_q)\*\*2 + (q2 - target\_q)\*\*2).mean()return critic\_loss, {'critic\_loss': critic\_loss,'q1': q1.mean(),'q2': q2.mean()}new\_critic, info = critic.apply\_gradient(critic\_loss\_fn)return new\_critic, info
## Footer

© 2026 GitHub, Inc.You can’t perform that action at this time.
