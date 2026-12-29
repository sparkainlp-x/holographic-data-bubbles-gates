# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import subprocess,sys
for f in ['audit.py','audit_v2.py','make100/audit_deep.py','make100/audit_v4.py']:
    subprocess.run([sys.executable,f],check=True)
import test_bubbles as t
for n in dir(t):
    if n.startswith('test_'): getattr(t,n)(); print(n,'ok')
import sys; sys.path.insert(0,'make100')
import test_deep as td
for n in dir(td):
    if n.startswith('test_'): getattr(td,n)(); print(n,'ok')
print('ALL DONE')
