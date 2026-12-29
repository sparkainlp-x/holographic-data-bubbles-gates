# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from elemdeep import bond_score, charge, valence_e, lattice_order, NOBLE
def test_noble_inert():
    assert all(bond_score(n,17)==0 for n in NOBLE)
def test_stoich_charges():
    assert charge(11)==1 and charge(17)==-1 and charge(12)==2 and charge(8)==-2
def test_valence():
    assert valence_e(17)==7 and valence_e(11)==1
def test_lattice():
    assert lattice_order()>0.95 and lattice_order(defect=True)<lattice_order()
