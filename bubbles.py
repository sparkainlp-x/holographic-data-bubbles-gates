# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Holographic data bubbles with gates: classical toy, synthetic only."""
import numpy as np

def unit(v):
    v=np.asarray(v,dtype=float); n=np.linalg.norm(v)
    return v/n if n else v

def corr(a,b):
    return float(np.dot(unit(a),unit(b)))

def hologram(x,rng,n=256):
    A=rng.normal(size=(n,len(x)))/np.sqrt(n)
    return A,A@x

def fragment_recovery(x,A,h,frac,rng):
    m=max(4,int(round(frac*len(h))))
    idx=rng.choice(len(h),size=m,replace=False)
    xhat,*_=np.linalg.lstsq(A[idx],h[idx],rcond=None)
    return corr(x,xhat)

class Bubble:
    def __init__(self,name,pattern,owner,scopes=("public","family"),lease_until=100.0):
        self.name=name; self.pattern=unit(pattern); self.owner=owner
        self.scopes=set(scopes); self.lease_until=lease_until; self.revoked=set()
        self.state=0.0; self.nonces=set()
    def show(self,scope,now,online=True):
        if scope in self.revoked or scope not in self.scopes: return 0
        if now>self.lease_until: return 0  # expiry closed by default, even offline
        return 1
    def write(self,identity,consent,metric=0.0,nonce=None,revoked=False):
        before=self.state
        if identity==self.owner and consent and not revoked and nonce not in self.nonces:
            self.state+=1.0
            if nonce is not None: self.nonces.add(nonce)
        return abs(self.state-before)

def merge(a,b): return unit(unit(a)+unit(b))
def split(merged,a,b):
    # template projection recovery
    M=np.column_stack([unit(a),unit(b)])
    coef,*_=np.linalg.lstsq(M,merged,rcond=None)
    return corr(a,M[:,0]*coef[0]),corr(b,M[:,1]*coef[1])

def observer(pattern,obs,aware,strength=2.0):
    target=unit(pattern) if aware else unit(obs)
    return unit(unit(pattern)+strength*target)

def transfer(delay,jitter=0.0,predictor=False,rng=None,n=4000):
    t=np.arange(n)*0.05
    d=np.full(n,delay,dtype=float)
    if jitter and rng is not None: d=d+rng.normal(0,jitter/np.sqrt(2),n)  # phase jitter proxy
    phase=2*np.pi*(d%1.0)
    if predictor: phase=phase-2*np.pi*(delay%1.0)
    return float(np.mean(np.cos(phase)))
