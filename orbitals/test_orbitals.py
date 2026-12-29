# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from orbitals import *
def test_sn(): assert config(50)[IDX['5p']]==2 and SYMBOLS[49]=='Sn'
def test_all_sum(): assert all(config(z).sum()==z for z in range(1,119))
def test_p_node(): assert abs(angular('p',[3.141592653589793/2])[0])<1e-12
def test_identify_clean(): assert identify(fingerprint(50))==50
if __name__=='__main__':
    for n in dir():
        if n.startswith('test_'): globals()[n](); print(n,'ok')
