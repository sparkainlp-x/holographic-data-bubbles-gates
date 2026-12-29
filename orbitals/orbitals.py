# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Orbital bubbles: classical toy proxies. Real orbitals are quantum
probability amplitudes, not classical phase patterns. Sign/node shapes only."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from bubbles import unit, corr, hologram, fragment_recovery, Bubble, merge, split, observer

SYMBOLS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
ORDER = [('1s',2),('2s',2),('2p',6),('3s',2),('3p',6),('4s',2),('3d',10),('4p',6),
         ('5s',2),('4d',10),('5p',6),('6s',2),('4f',14),('5d',10),('6p',6),
         ('7s',2),('5f',14),('6d',10),('7p',6)]
IDX = {s:i for i,(s,c) in enumerate(ORDER)}
# Known Aufbau exceptions: subshell occupancy overrides (totals still sum to Z)
EXCEPTIONS = {
 24:{'4s':1,'3d':5}, 29:{'4s':1,'3d':10}, 41:{'5s':1,'4d':4}, 42:{'5s':1,'4d':5},
 44:{'5s':1,'4d':7}, 45:{'5s':1,'4d':8}, 46:{'5s':0,'4d':10}, 47:{'5s':1,'4d':10},
 57:{'6s':2,'5d':1,'4f':0}, 58:{'6s':2,'5d':1,'4f':1}, 64:{'6s':2,'5d':1,'4f':7},
 78:{'6s':1,'5d':9}, 79:{'6s':1,'5d':10}, 89:{'7s':2,'6d':1,'5f':0},
 90:{'7s':2,'6d':2,'5f':0}, 91:{'7s':2,'6d':1,'5f':2}, 92:{'7s':2,'6d':1,'5f':3},
 93:{'7s':2,'6d':1,'5f':4}, 96:{'7s':2,'6d':1,'5f':7}, 103:{'7s':2,'7p':1,'6d':0},
}
def config(z, exceptions=True):
    occ = np.zeros(len(ORDER)); left = z
    for i,(s,c) in enumerate(ORDER):
        take = min(c,left); occ[i]=take; left-=take
        if left==0: break
    if exceptions and z in EXCEPTIONS:
        # rebuild: core = Aufbau up to before overridden shells is complex;
        # apply delta by setting overrides and fixing total on last filled shell
        base = occ.copy()
        for s,v in EXCEPTIONS[z].items(): occ[IDX[s]] = v
        diff = int(z - occ.sum())
        # adjust the highest-order non-overridden filled subshell
        for i in range(len(ORDER)-1,-1,-1):
            if ORDER[i][0] in EXCEPTIONS[z]: continue
            if diff>0 and occ[i]<ORDER[i][1]:
                add=min(diff,ORDER[i][1]-occ[i]); occ[i]+=add; diff-=add
            elif diff<0 and occ[i]>0:
                sub=min(-diff,occ[i]); occ[i]-=sub; diff+=sub
            if diff==0: break
        assert occ.sum()==z, (z,occ.sum())
    return occ
def fingerprint(z):
    caps = np.array([c for s,c in ORDER],dtype=float)
    return config(z)/caps
ALL_FP = np.array([fingerprint(z) for z in range(1,119)])
def identify(vec):
    d = np.linalg.norm(ALL_FP - vec, axis=1)
    return int(np.argmin(d))+1
def angular(kind, theta):
    if kind=='s': return np.ones_like(theta)
    if kind=='p': return np.cos(theta)                      # dumbbell, node at pi/2
    if kind=='d': return 0.5*(3*np.cos(theta)**2-1)
    if kind=='f': return 0.5*(5*np.cos(theta)**3-3*np.cos(theta))
    raise ValueError(kind)
def pattern(z, n=256):
    theta = np.linspace(0, np.pi, n)
    occ = config(z); out = np.zeros(n)
    for i,(s,c) in enumerate(ORDER):
        if occ[i]==0: continue
        shell_n = int(s[0]); kind = s[1]
        out += (occ[i]/c) * angular(kind, theta) * np.cos(shell_n*theta)
    return unit(out)
GROUPS = {1:[1,3,11,19,37,55,87], 2:[4,12,20,38,56,88],
          17:[9,17,35,53,85,117], 18:[2,10,18,36,54,86,118]}
def valence(z):
    occ = config(z)
    # outermost s and p occupancy (largest n with occupancy)
    vs=vp=0.0
    for i,(s,c) in enumerate(ORDER):
        if occ[i]>0 and s[1]=='s': vs=occ[i]/c
        if occ[i]>0 and s[1]=='p': vp=occ[i]/c
    return np.array([vs,vp])
