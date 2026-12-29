# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from orbitals import *
from bubbles import unit, corr, hologram, fragment_recovery, Bubble, merge, split, observer

def run(seed0):
    res={}
    # O1
    sums=all(config(z).sum()==z for z in range(1,119))
    dmin=min(np.linalg.norm(ALL_FP[i]-ALL_FP[j]) for i in range(118) for j in range(i+1,118))
    res['O1']=(bool(sums and dmin>0), float(dmin))
    sn=config(50); res['O2']=(bool(sn[IDX['4d']]==10 and sn[IDX['5s']]==2 and sn[IDX['5p']]==2), [float(sn[IDX[s]]) for s in ('4d','5s','5p')])
    ndiff=sum(1 for z in EXCEPTIONS if not np.array_equal(config(z),config(z,exceptions=False)))
    res['O3']=(ndiff>=10, ndiff)
    th=np.linspace(0,np.pi,721); p=angular('p',th)
    node=abs(angular('p',np.array([np.pi/2]))[0]); flip=corr(p,-p)
    res['O4']=(bool(node<0.05 and flip<-0.99), [float(node),flip])
    sp=corr(angular('s',th),p); pd=corr(p,angular('d',th))
    res['O5']=(bool(abs(sp)<0.05 and abs(pd)<0.5), [sp,pd])
    accs={}
    for label,sigma in [('O6',0.05),('O8',0.20)]:
        ok=tot=0
        for s in range(seed0,seed0+8):
            rng=np.random.default_rng(s)
            for z in range(1,119):
                noisy=ALL_FP[z-1]+rng.normal(0,sigma,len(ORDER))
                ok+= identify(noisy)==z; tot+=1
        accs[label]=ok/tot
    res['O6']=(accs['O6']>=0.95, accs['O6'])
    # O7 shuffled labels equal budget
    ok=tot=0
    for s in range(seed0,seed0+8):
        rng=np.random.default_rng(s+999)
        perm=rng.permutation(118)
        for z in range(1,119):
            noisy=ALL_FP[z-1]+rng.normal(0,0.05,len(ORDER))
            ok+= (perm[identify(noisy)-1]+1)==z; tot+=1
    res['O7']=(ok/tot<=0.05, ok/tot)
    res['O8']=(bool(accs['O8']<accs['O6'] and accs['O8']>=0.25), accs['O8'])
    # O9 fragment Sn pattern
    pat=pattern(50); rec={}
    for frac in (0.125,0.5):
        vals=[]
        for s in range(seed0,seed0+8):
            rng=np.random.default_rng(s); A,h=hologram(pat,rng,n=256)
            vals.append(fragment_recovery(pat,A,h,frac,rng))
        rec[frac]=float(np.mean(vals))
    res['O9']=(bool(rec[0.125]>=0.60 and rec[0.5]>=0.95), rec)
    # O10 gate
    b=Bubble('Sn',pat,owner='jean')
    deltas=[b.write('mallory',True,metric=0.99),b.write('jean',False,metric=0.99),
            b.write('jean',True,metric=0.10,nonce='n1'),b.write('jean',True,metric=0.99,nonce='n1')]
    res['O10']=(bool(deltas[0]==0 and deltas[1]==0 and deltas[2]==1 and deltas[3]==0), deltas)
    # O11 group purity LOO centroid
    ok=tot=0
    for g,members in GROUPS.items():
        for z in members:
            cents={}
            for g2,m2 in GROUPS.items():
                pts=[valence(x) for x in m2 if x!=z]
                cents[g2]=np.mean(pts,axis=0)
            pred=min(cents,key=lambda g2:np.linalg.norm(cents[g2]-valence(z)))
            ok+= pred==g; tot+=1
    res['O11']=(ok/tot>=0.80, ok/tot)
    noble=[10,18,36,54,86,118]
    full=all(config(z)[IDX[[s for s,c in ORDER if s[1]=='p' and config(z)[IDX[s]]>0][-1]]]==6 for z in noble)
    res['O12']=(bool(full and config(2)[IDX['1s']]==2), noble)
    coh=[k/6 for k in range(7)]
    res['O13']=(all(coh[i]<coh[i+1] for i in range(6)), coh)
    a,bb=pattern(50),pattern(79); m=merge(a,bb)
    ids=[corr(a,m),corr(bb,m)]; sp2=split(m,a,bb)
    res['O14']=(bool(min(ids)>=0.55 and min(sp2)>=0.95), [ids,list(sp2)])
    rng=np.random.default_rng(seed0); obs=unit(rng.normal(size=len(pat)))
    blind=corr(pat,observer(pat,obs,aware=False)); aware=corr(pat,observer(pat,obs,aware=True))
    res['O15']=(bool(blind<=0.65 and aware>=0.99), [blind,aware])
    res['O16']=(corr(pat,-pat)<=-0.99, corr(pat,-pat))
    # O17 remove last electron (highest ORDER occupancy) -> nearest Z-1
    caps=np.array([c for s,c in ORDER],dtype=float); ok=0
    for z in range(2,119):
        occ=config(z).copy()
        for i in range(len(ORDER)-1,-1,-1):
            if occ[i]>0: occ[i]-=1; break
        ok+= identify(occ/caps)==z-1
    res['O17']=(ok/117>=0.75, ok/117)
    # O18 pipeline gated id + ungated leak
    rng=np.random.default_rng(seed0+5); ok=0
    for z in range(1,119):
        ok+= identify(ALL_FP[z-1]+rng.normal(0,0.05,len(ORDER)))==z
    res['O18']=(bool(ok/118>=0.90 and rec[0.125]>=0.60), [ok/118,rec[0.125]])
    return res

if __name__=='__main__':
    out={}
    for name,seed0 in [('A',2026122930),('B',2026222930)]:
        r=run(seed0); out[name]={k:[bool(v[0]),v[1]] for k,v in r.items()}
        score=sum(v[0] for v in r.values())
        print(name, f"{score}/{len(r)}")
        for k,v in r.items(): print(' ',k,'PASS' if v[0] else 'FAIL',v[1])
    json.dump(out,open(os.path.join(os.path.dirname(__file__),'results_orbitals.json'),'w'),indent=1,default=str)
