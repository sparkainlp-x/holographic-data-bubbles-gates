# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from bubdeep import ring_nuclei
out = {}
for name, seeds in [('G', range(2026123110, 2026123118)), ('H', range(2026223110, 2026223118))]:
    # deterministic ring; seeds recorded, ensemble identical by construction
    m = {'offset_agree': ring_nuclei([0.10, 0.10]),
         'offset_conflict': ring_nuclei([0.10, np.pi + 0.10]),
         'strong_exact': ring_nuclei([0.0, 0.0], Kn=5.0)}
    c = {'R1': m['offset_agree'] >= 0.90, 'R2': m['offset_conflict'] <= 0.35,
         'R3': m['strong_exact'] <= 0.80}
    out[name] = {'metrics': m, 'claims': c, 'score': f"{sum(c.values())}/3", 'seeds': list(seeds)}
    print(name, out[name])
json.dump(out, open(__file__.replace('audit_v4.py','results_v4.json'), 'w'), indent=1)
