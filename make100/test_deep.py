# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np
from bubdeep import gated_fragment, ring_nuclei
from bubbles import unit, hologram

def test_gated_fragment():
    rng = np.random.default_rng(3); x = unit(rng.normal(size=64)); A, h = hologram(x, rng)
    key = rng.choice([-1.0, 1.0], size=len(h))
    assert gated_fragment(x, A, h, 0.125, rng, key, True) > 0.5
    assert abs(gated_fragment(x, A, h, 0.125, rng, key, False)) < 0.4

def test_pi_trap():
    assert ring_nuclei([0.0, 0.0]) < 0.85
    assert ring_nuclei([0.10, 0.10]) > 0.9

def test_conflict():
    assert ring_nuclei([0.0, np.pi]) < 0.35
