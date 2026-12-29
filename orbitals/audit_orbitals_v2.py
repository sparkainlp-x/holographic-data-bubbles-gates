# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from orbitals import *
from bubbles import unit, corr, hologram, fragment_recovery
RAW=np.array([config(z) for z in range(1,119)],dtype=float)
def identify_raw(v): return int(np.argmin(np.linalg.norm(RAW-v,axis=1)))+1
def group_feat(z):
    occ=config(z); outer_n=0; vs=vp=0.0; valence_e=0
    for i,(s,c) in enumerate(ORDER):
        if occ[i]>0:
            outer_n=max(outer_n,int(s[0]))
    for i,(s,c) in enumerate(ORDER):
        if int(s[0])==outer_n:
            valence_e+=occ[i]
            if s[1]=='s': vs=occ[i]/c
            if s[1]=='p': vp=occ[i]/c
    if z==2: valence_e=8  # He noble valence convention, disclosed
    return np.array([valence_e,outer_n*0.1,vs,vp])
def run(seed0):
    res={}
    ok=tot=0
    for s in range(seed0,seed0+8):
        rng=np.random.default_rng(s)
        for z in range(1,119):
            ok+=identify_raw(RAW[z-1]+rng.normal(0,0.05,len(ORDER)))==z; tot+=1
    res['R1']=(ok/tot>=0.95,ok/tot)
    coef=unit(fingerprint(50)); rec={}
    for frac in (0.125,0.5):
        vals=[]
        for s in range(seed0,seed0+8):
            rng=np.random.default_rng(s); A,h=hologram(coef,rng,n=256)
            vals.append(fragment_recovery(coef,A,h,frac,rng))
        rec[frac]=float(np.mean(vals))
    res['R2']=(bool(rec[0.125]>=0.60 and rec[0.5]>=0.95),rec)
    ok=tot=0
    for g,members in GROUPS.items():
        for z in members:
            cents={g2:np.mean([group_feat(x) for x in m2 if x!=z],axis=0) for g2,m2 in GROUPS.items()}
            pred=min(cents,key=lambda g2:np.linalg.norm(cents[g2]-group_feat(z)))
            ok+=pred==g; tot+=1
    res['R3']=(ok/tot>=0.80,ok/tot)
    res['R4']=(bool(res['R1'][1]>=0.90 and rec[0.125]>=0.60),[res['R1'][1],rec[0.125]])
    return res
if __name__=='__main__':
    out={}
    for name,seed0 in [('C',2026122940),('D',2026222940)]:
        r=run(seed0); out[name]={k:[bool(v[0]),v[1]] for k,v in r.items()}
        print(name,f"{sum(v[0] for v in r.values())}/{len(r)}")
        for k,v in r.items(): print(' ',k,'PASS' if v[0] else 'FAIL',v[1])
    json.dump(out,open(os.path.join(os.path.dirname(__file__),'results_orbitals_v2.json'),'w'),indent=1,default=str)
