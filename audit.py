# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from bubbles import *

def run(seed):
    rng=np.random.default_rng(seed); m={}
    x=unit(rng.normal(size=64)); A,h=hologram(x,rng)
    m['frag125']=fragment_recovery(x,A,h,0.125,rng)
    m['frag50']=fragment_recovery(x,A,h,0.50,rng)
    m['wrong']=abs(corr(x,rng.normal(size=64)))
    b=Bubble('dossier',x,'jean')
    deltas=[b.write('mallory',True,0.99),b.write('jean',False,0.99),
            b.write('jean',True,0.99,nonce='n1',revoked=True),b.write('mallory',False,1.0)]
    # replay: legit once, replay same nonce delta 0
    b.write('jean',True,0.10,nonce='ok'); deltas.append(b.write('jean',True,0.99,nonce='ok'))
    m['gate_delta']=max(deltas)
    b2=Bubble('d2',x,'jean'); m['metric_reject']=b2.write('jean',False,0.99)
    m['metric_accept']=b2.write('jean',True,0.10)
    y=unit(rng.normal(size=64)); mg=merge(x,y)
    m['merge_id']=min(corr(x,mg),corr(y,mg))
    s=split(mg,x,y); m['split_id']=min(s)
    forced=unit(np.ones(64)); m['forced_id']=abs(corr(x,forced))
    b3=Bubble('d3',x,'jean',lease_until=10)
    m['expiry_before']=b3.show('public',5,online=False); m['expiry_after']=b3.show('public',11,online=False)
    b3.revoked.add('public'); m['family']=b3.show('family',5); m['public_revoked']=b3.show('public',5)
    obs=rng.normal(size=64)
    m['blind']=corr(x,observer(x,obs,False)); m['aware']=corr(x,observer(x,obs,True))
    m['sign_flip']=corr(x,-x); m['sign_ok']=corr(x,x)
    m['delay_pred']=transfer(0.5,predictor=True); m['delay_half']=transfer(0.5)
    m['jitter']=transfer(0.0,jitter=2.0,predictor=True,rng=rng)
    # Euclid nearest bubble
    lib=[unit(rng.normal(size=32)) for _ in range(8)]; correct=0; shuffled=0; trials=200
    for i in range(trials):
        k=i%8; q=lib[k]+rng.normal(0,0.08,32)
        pred=int(np.argmin([np.linalg.norm(q-v) for v in lib]))
        correct+=pred==k; shuffled+=pred==(k+1)%8
    m['euclid_acc']=correct/trials; m['euclid_shuffled']=shuffled/trials
    same=unit(x+rng.normal(0,0.15,64)); diff=unit(rng.normal(size=64))
    m['res_same']=corr(x,same); m['res_diff']=abs(corr(x,diff))
    pair=[abs(corr(lib[i],lib[j])) for i in range(8) for j in range(i+1,8)]
    m['diversity']=1-float(np.mean(pair))
    return m

def claims(m):
    return {
 'C1':m['frag125']>=0.35,'C2':m['frag50']>=0.95 and m['frag50']>m['frag125']+0.30,
 'C3':m['wrong']<=0.30,'C4':m['gate_delta']==0.0,
 'C5':m['metric_reject']==0.0 and m['metric_accept']==1.0,
 'C6':m['merge_id']>=0.55,'C7':m['split_id']>=0.90,
 'C8':m['forced_id']<=0.20 and m['merge_id']>=0.55,
 'C9':m['expiry_before']==1 and m['expiry_after']==0,
 'C10':m['family']==1 and m['public_revoked']==0,
 'C11':m['blind']<=0.60 and m['aware']>=0.95,
 'C12':m['sign_flip']<=-0.95 and m['sign_ok']>=0.95,
 'C13':m['delay_pred']>=0.95 and m['delay_half']<=0.20,
 'C14':m['jitter']<=0.85,'C15':m['euclid_acc']>=0.95 and m['euclid_shuffled']<=0.30,
 'C16':m['res_same']>=0.80 and m['res_diff']<=0.30 and m['diversity']>=0.70}

def main():
    out={}
    for name,seeds in [('A',range(2026122810,2026122818)),('B',range(2026222810,2026222818))]:
        ms=[run(s) for s in seeds]
        mean={k:float(np.mean([x[k] for x in ms])) for k in ms[0]}
        # exact-zero / discrete claims judged on ensemble mean as preregistered
        c=claims(mean); out[name]={'metrics':mean,'claims':c,'score':f"{sum(c.values())}/16"}
        print(name,out[name]['score'],json.dumps(mean,indent=1))
    json.dump(out,open('results.json','w'),indent=1)
if __name__=='__main__': main()
