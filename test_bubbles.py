# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np
from bubbles import *
def test_gate(): 
    b=Bubble('x',np.ones(8),'jean'); assert b.write('mallory',True,0.99)==0
def test_expiry():
    b=Bubble('x',np.ones(8),'jean',lease_until=1); assert b.show('public',2)==0
def test_merge():
    rng=np.random.default_rng(1); a=rng.normal(size=32); b=rng.normal(size=32)
    assert corr(a,merge(a,b))>0.5
def test_sign(): assert corr(np.ones(4),-np.ones(4))==-1
def test_fragment():
    rng=np.random.default_rng(2); x=unit(rng.normal(size=64)); A,h=hologram(x,rng)
    assert fragment_recovery(x,A,h,0.5,rng)>0.95
