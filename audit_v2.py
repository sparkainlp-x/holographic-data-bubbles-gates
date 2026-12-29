# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from bubbles import *
def run(seed):
    rng=np.random.default_rng(seed); x=unit(rng.normal(size=64)); A,h=hologram(x,rng)
    f3=fragment_recovery(x,A,h,0.03125,rng); f12=fragment_recovery(x,A,h,0.125,rng); f50=fragment_recovery(x,A,h,0.50,rng)
    own=unit(rng.normal(size=64)); same=unit(0.8*x+0.2*own); diff=unit(rng.normal(size=64))
    return {'f3':f3,'f12':f12,'f50':f50,'res_same':corr(x,same),'res_diff':abs(corr(x,diff))}
out={}
for name,seeds in [('C',range(2026122910,2026122918)),('D',range(2026222910,2026222918))]:
    ms=[run(s) for s in seeds]; mean={k:float(np.mean([x[k] for x in ms])) for k in ms[0]}
    c={'R1':mean['f3']<=0.65 and mean['f50']>=0.95 and mean['f50']-mean['f3']>=0.30,
       'R2':mean['res_same']>=0.80 and mean['res_diff']<=0.30,
       'R3':mean['f3']<mean['f12']<mean['f50']}
    out[name]={'metrics':mean,'claims':c,'score':f"{sum(c.values())}/3"}; print(name,out[name])
json.dump(out,open('results_v2.json','w'),indent=1)
