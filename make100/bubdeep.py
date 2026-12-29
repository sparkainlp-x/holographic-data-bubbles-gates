# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Deep holographic bubbles: classical toy, synthetic only."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from bubbles import unit, corr, hologram, fragment_recovery, Bubble, merge, observer, transfer

def gated_fragment(x, A, h, frac, rng, key, use_key):
    m = max(4, int(round(frac * len(h))))
    idx = rng.choice(len(h), size=m, replace=False)
    signs = key[idx]
    stored = h[idx] * signs  # sign-key gated fragment
    read = stored * signs if use_key else stored
    xhat, *_ = np.linalg.lstsq(A[idx], read, rcond=None)
    return corr(x, xhat)

def calibration_rmse(rng, n_axes, trials=400, noise=0.15):
    errs = []
    axes = np.array([0, np.pi/3, 2*np.pi/3])[:n_axes]
    for _ in range(trials):
        theta = rng.uniform(-np.pi, np.pi)
        ests = []
        for a in axes:
            # mirror quadrature pair per axis
            c = np.cos(theta - a) + rng.normal(0, noise)
            s = np.sin(theta - a) + rng.normal(0, noise)
            ests.append(a + np.arctan2(s, c))
        mean_ang = np.arctan2(np.mean(np.sin(ests)), np.mean(np.cos(ests)))
        errs.append(np.angle(np.exp(1j * (mean_ang - theta))))
    return float(np.sqrt(np.mean(np.square(errs))))

def ring_nuclei(phi_list, Kn=1.5, steps=3000, dt=0.02):
    n = 8
    th = 2 * np.pi * np.arange(n) / n
    for _ in range(steps):
        d = np.sin(np.roll(th, -1) - th) + np.sin(np.roll(th, 1) - th)
        for phi in phi_list:
            d = d + Kn * np.sin(phi - th)
        th = th + dt * d
    return float(abs(np.mean(np.exp(1j * th))))

def jitter_transfer(rng, correlated, n=4000):
    if correlated:
        e = np.zeros(n); a = 0.98
        innov = rng.normal(0, 0.35 * np.sqrt(1 - a*a), n)
        for i in range(1, n):
            e[i] = a * e[i-1] + innov[i]
        # tracker predicts with previous value
        err = e[1:] - e[:-1]
    else:
        err = rng.normal(0, 0.35, n)
    return float(np.mean(np.cos(2 * np.pi * err)))
