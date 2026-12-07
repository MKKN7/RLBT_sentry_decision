"""NumPy-only inference for the small UC selectors and causal return model.

Consumes the shared, versioned observation tensors. It has no dispatch rights.
"""
from __future__ import annotations

import numpy as np


class NumpySelector:
    def __init__(self,weights,*,recurrent=False):
        self.w={k:np.asarray(v,np.float32) for k,v in weights.items()}
        self.recurrent=recurrent

    def linear(self,x,key):
        return x@self.w[key+'.weight'].T+self.w[key+'.bias']

    def forward(self,s,c,mask,hidden=None):
        ce=np.tanh(self.linear(c,'features.candidate.0'))
        x=np.concatenate((s,ce.mean(-2),ce.max(-2)),-1)
        z=np.tanh(self.linear(np.tanh(self.linear(x,'features.global_state.0')),'features.global_state.2'))
        if self.recurrent:
            h=np.zeros_like(z) if hidden is None else np.asarray(hidden).reshape(z.shape)
            gi=z@self.w['memory.weight_ih_l0'].T+self.w['memory.bias_ih_l0']
            gh=h@self.w['memory.weight_hh_l0'].T+self.w['memory.bias_hh_l0']
            ir,iz,inn=np.split(gi,3,-1);hr,hz,hn=np.split(gh,3,-1)
            sigmoid=lambda x:1/(1+np.exp(-np.clip(x,-60,60)))
            r=sigmoid(ir+hr);gate=sigmoid(iz+hz);candidate=np.tanh(inn+r*hn)
            z=(1-gate)*candidate+gate*h;hidden=z[None]
        joint=np.concatenate((np.broadcast_to(z[:,None,:],(*ce.shape[:-1],z.shape[-1])),ce),-1)
        logits=self.linear(np.tanh(self.linear(joint,'actor.0')),'actor.2')[...,0]
        value=self.linear(np.tanh(self.linear(z,'value.0')),'value.2')[...,0]
        return np.where(mask,logits,-1e9),value,hidden


class NumpyReturnTransformer(NumpySelector):
    def norm(self,x,key):
        return ((x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)
                *self.w[key+'.weight']+self.w[key+'.bias'])

    def forward(self,s,c,mask,actions,rtg,times):
        batch,length,_=s.shape
        flat=np.concatenate((s,c.reshape(batch,length,-1),mask.astype(np.float32)),-1)
        clock=self.w['time.weight'][times]
        tokens=np.stack((self.linear(rtg[...,None],'rtg')+clock,
                         self.linear(flat,'state')+clock,self.w['action.weight'][actions]+clock),2)
        x=self.norm(tokens.reshape(batch,length*3,48),'norm')
        causal=np.triu(np.ones((length*3,length*3),bool),1)
        for index in range(2):
            prefix=f'blocks.{index}.'
            norm=self.norm(x,prefix+'norm1')
            projected=norm@self.w[prefix+'self_attn.in_proj_weight'].T+self.w[prefix+'self_attn.in_proj_bias']
            q,k,v=[a.reshape(batch,length*3,4,12).transpose(0,2,1,3) for a in np.split(projected,3,-1)]
            score=q@k.swapaxes(-1,-2)/np.sqrt(np.float32(12))
            score=np.where(causal,-1e9,score);score-=score.max(-1,keepdims=True)
            weights=np.exp(score);weights/=weights.sum(-1,keepdims=True)
            attention=(weights@v).transpose(0,2,1,3).reshape(batch,length*3,48)
            x=x+self.linear(attention,prefix+'self_attn.out_proj')
            norm=self.norm(x,prefix+'norm2')
            x=x+self.linear(np.maximum(0,self.linear(norm,prefix+'linear1')),prefix+'linear2')
        return np.where(mask,self.linear(x[:,1::3],'head'),-1e9)
