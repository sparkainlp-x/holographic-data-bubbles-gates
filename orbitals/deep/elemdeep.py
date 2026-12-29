# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Element-bubble deep round: classical toy proxies only.
Real chemistry/orbitals are quantum; bonds, trends, mass, senses colours,
crystal order are abstract proxies on textbook electron configurations."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'make100'))
from bubbles import unit, corr, hologram, fragment_recovery, Bubble, merge, split, observer, transfer
from orbitals import config, fingerprint, pattern, ORDER, GROUPS, SYMBOLS
from bubdeep import gated_fragment, calibration_rmse, ring_nuclei

NOBLE=[2,10,18,36,54,86,118]; HALOGEN=[9,17,35,53,85,117]
def valence_e(z):
    if z==2: return 2
    occ=config(z); nmax=max(int(s[0]) for i,(s,c) in enumerate(ORDER) if occ[i]>0)
    return int(sum(occ[i] for i,(s,c) in enumerate(ORDER)
                   if occ[i]>0 and int(s[0])==nmax and s[1] in 'sp'))
def period(z):
    occ=config(z); return max(int(s[0]) for i,(s,c) in enumerate(ORDER) if occ[i]>0)
def bond_score(a,b):
    if a in NOBLE or b in NOBLE: return 0.0
    va,vb=valence_e(a),valence_e(b)
    # octet complementarity proxy: donor gives va, acceptor needs 8-vb
    return float(np.exp(-abs(va+vb-8)/1.5)) if (va<=3 and vb>=5) or (vb<=3 and va>=5) else float(np.exp(-abs(va+vb-8)/3.0))*0.5
def charge(z):  # proxy ionic charge to reach octet/noble
    if z in NOBLE: return 0
    v=valence_e(z); return v if v<=3 else v-8
def spearman(x,y):
    rx=np.argsort(np.argsort(x)); ry=np.argsort(np.argsort(y))
    return float(np.corrcoef(rx,ry)[0,1])
# known period-3 reference (textbook): covalent radius pm, first IE kJ/mol
P3=list(range(11,19)); P3_R=[166,141,121,111,107,105,102,106]; P3_IE=[496,738,578,787,1012,1000,1251,1521]
def zeff(z): return max(1.0, z- (10 if z>10 else 2))  # crude shielding proxy period3
def shell_colour(z):
    # six senses channels x shell colours: 6 channels, shells n=1..7 as colour bands
    occ=config(z); out=np.zeros(6*7)
    for i,(s,c) in enumerate(ORDER):
        n=int(s[0]); ch={'s':0,'p':1,'d':2,'f':3}[s[1]]
        out[ch*7+(n-1)]+=occ[i]/c
        out[4*7+(n-1)]+=occ[i]/c*0.5   # connection channel
        out[5*7+(n-1)]+= (occ[i]/c)**2 # meaning channel
    return out
def lattice_order(n=6, defect=False, sigma=0.0, rng=None, anneal=False):
    # alternating + - bubble phases on 3D-ish checkerboard (2D slice proxy)
    ph=np.zeros((n,n))
    for i in range(n):
        for j in range(n): ph[i,j]=0.0 if (i+j)%2==0 else np.pi
    if defect: ph[n//2,n//2]+=np.pi
    if sigma>0 and rng is not None: ph=ph+rng.normal(0,sigma,ph.shape)
    if anneal:  # relax toward checkerboard template (paid repair proxy)
        templ=np.array([[0.0 if (i+j)%2==0 else np.pi for j in range(n)] for i in range(n)])
        for _ in range(200): ph=ph+0.05*np.sin(templ-ph)
    # order: alignment with checkerboard sign
    sign=np.array([[1.0 if (i+j)%2==0 else -1.0 for j in range(n)] for i in range(n)])
    return float(np.mean(sign*np.cos(ph)))
def crossover(a,b,rng):
    ca,cb=config(a),config(b); mask=rng.random(len(ca))<0.5
    child=np.where(mask,ca,cb); caps=np.array([c for s,c in ORDER],float)
    child=np.clip(np.round(child),0,caps)
    return child
def nearest_config(vec):
    allc=np.array([config(z) for z in range(1,119)])
    return int(np.argmin(np.linalg.norm(allc-vec,axis=1)))+1
