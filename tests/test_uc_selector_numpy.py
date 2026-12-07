import numpy as np
import pytest
import torch

from rl_bt.uc_selector_benchmark import SelectorModel,ReturnTransformer
from rl_bt.uc_selector_numpy import NumpySelector,NumpyReturnTransformer
from rl_bt.uc_selector_shadow import encode_shadow,SelectorShadow,EXTRA_BINDINGS
from rl_bt.uc_tempo_observation import REQUIRED_BINDINGS
from tests.test_uc_selector_comparison import env


@pytest.mark.parametrize('recurrent',[False,True])
def test_numpy_feedforward_and_gru(recurrent):
    torch.manual_seed(7);model=SelectorModel(recurrent).eval()
    other=NumpySelector({k:v.detach().numpy() for k,v in model.state_dict().items()},recurrent=recurrent)
    rng=np.random.default_rng(1);hidden_t=hidden_n=None
    for _ in range(7):
        s=rng.normal(size=(2,32)).astype(np.float32);c=rng.normal(size=(2,9,23)).astype(np.float32)
        mask=rng.random((2,9))>.4;mask[:,0]=True
        with torch.no_grad():a,v,hidden_t=model(torch.tensor(s),torch.tensor(c),torch.tensor(mask),hidden_t)
        b,w,hidden_n=other.forward(s,c,mask,hidden_n)
        assert np.allclose(a.numpy(),b,atol=1e-6) and np.allclose(v.numpy(),w,atol=1e-6)


def test_numpy_transformer_context_and_causal_attention():
    torch.manual_seed(11);model=ReturnTransformer().eval()
    other=NumpyReturnTransformer({k:v.detach().numpy() for k,v in model.state_dict().items()})
    rng=np.random.default_rng(2)
    for length in [1,4,16]:
        s=rng.normal(size=(2,length,32)).astype(np.float32)
        c=rng.normal(size=(2,length,9,23)).astype(np.float32);mask=rng.random((2,length,9))>.3;mask[:,:,0]=True
        a=rng.integers(0,9,(2,length));r=rng.normal(size=(2,length)).astype(np.float32)
        times=np.arange(length)[None].repeat(2,0)
        with torch.no_grad():x=model(*[torch.as_tensor(v) for v in [s,c,mask,a,r,times]]).numpy()
        y=other.forward(s,c,mask,a,r,times)
        assert np.allclose(x,y,atol=1e-5)


def test_numpy_only_adapter_shares_features_but_never_publishes():
    e=env((131,));s,c,m=e.observe();encoded=encode_shadow(e.raw_observation,e.geometry)
    assert np.array_equal(s,encoded.state) and np.array_equal(c,encoded.candidates)
    assert np.array_equal(m,encoded.mask) and not encoded.dispatch_allowed.any()
    model=SelectorModel();weights={k:v.detach().numpy() for k,v in model.state_dict().items()}
    adapter=SelectorShadow(weights,e.geometry)
    result=adapter.recommend(e.raw_observation)
    assert result['candidate_id'] is None and not result['dispatch_allowed']
    adapter.reset()
    bindings={k:'verified' for k in REQUIRED_BINDINGS+EXTRA_BINDINGS}
    result=adapter.recommend(e.raw_observation,bindings=bindings,candidate_version='test-v1')
    assert result['candidate_id'] in np.flatnonzero(m[0]) and not result['dispatch_allowed']
    duplicate=adapter.recommend(e.raw_observation,bindings=bindings,candidate_version='test-v1')
    assert duplicate['candidate_id'] is None and duplicate['seq']==result['seq']


def test_dt_adapter_refuses_unknown_reward_or_tick_gaps():
    e=env((131,));e.observe();model=ReturnTransformer()
    adapter=SelectorShadow({k:v.detach().numpy() for k,v in model.state_dict().items()},e.geometry,kind='dt')
    bindings={k:'verified' for k in REQUIRED_BINDINGS+EXTRA_BINDINGS}
    adapter.recommend(e.raw_observation,bindings=bindings,candidate_version='v1')
    raw=dict(e.raw_observation);raw['now_s']=2
    result=adapter.recommend(raw,bindings=bindings,candidate_version='v1')
    assert result['reasons']==['missing_causal_received_reward']
    result=adapter.recommend(raw,bindings=bindings,candidate_version='v1',previous_received_reward=0)
    assert result['reasons']==['missing_bt_accepted_task']
    adapter.recommend(raw,bindings=bindings,candidate_version='v1',previous_received_reward=0,previous_submitted_action=0)
    assert adapter.history[-2][3][0]==0
    raw['now_s']=4
    raw['now_s']=6
    result=adapter.recommend(raw,bindings=bindings,candidate_version='v1',previous_received_reward=0,previous_submitted_action=0)
    assert result['reasons']==['stateful_policy_requires_2s_ticks']
