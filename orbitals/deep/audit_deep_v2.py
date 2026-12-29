# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from elemdeep import *
from bubbles import unit, corr, hologram, fragment_recovery
from orbitals import config, GROUPS, ORDER
from bubdeep import gated_fragment
def group_of(z):
    for g,mem in GROUPS.items():
        if z in mem: return g
def valence_block_child(core_z, donor_z):
    # core config, replace outermost s/p occupancy with donor valence pattern
    child=config(core_z).copy(); donor=config(donor_z)
    # find donor outermost s/p subshell indices by n
    def outer(occ):
        nmax=max(int(s[0]) for i,(s,c) in enumerate(ORDER) if occ[i]>0)
        return nmax
    dn=outer(donor); cn=outer(child)
    for i,(s,c) in enumerate(ORDER):
        if int(s[0])==cn and s[1] in 'sp': child[i]=0
    for i,(s,c) in enumerate(ORDER):
        if int(s[0])==dn and s[1] in 'sp':
            # map to child outer shell same kind
            for j,(s2,c2) in enumerate(ORDER):
                if int(s2[0])==cn and s2[1]==s[1]: child[j]=min(donor[i],c2)
    return child
def run(seeds):
    same=[]; leak=[]; nokey=[]; key=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        for g,mem in GROUPS.items():
            for a in mem:
                for b in mem:
                    if a!=b:
                        child=valence_block_child(a,b)
                        same.append(group_of(nearest_config(child))==g)
        x=unit(config(50).astype(float)); A,h=hologram(x,rng,n=256)
        leak.append(fragment_recovery(x,A,h,0.125,rng))
        k=rng.choice([-1,1],size=len(h))
        nokey.append(gated_fragment(x,A,h,0.125,rng,k,False))
        key.append(gated_fragment(x,A,h,0.125,rng,k,True))
    R={'R1_same_purity':float(np.mean(same)),'R2_leak':float(np.mean(leak)),
       'R2_nokey':float(np.mean(nokey)),'R2_key':float(np.mean(key)),
       'fragment_equations':32,'dims':19}
    R['verdicts']={'R1':R['R1_same_purity']>=0.80,
                   'R2':R['R2_leak']>=0.60 and R['R2_nokey']<=0.25 and R['R2_key']>=0.55}
    R['score']=int(sum(R['verdicts'].values())); R['total']=2
    return R
if __name__=='__main__':
    out={}
    for name,seeds in [('G',range(2026123200,2026123208)),('H',range(2026223200,2026223208))]:
        out[name]=run(list(seeds)); print(name,out[name])
    json.dump(out,open(os.path.join(os.path.dirname(__file__),'results_deep_v2.json'),'w'),indent=1)
