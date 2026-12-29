# PREREG — orbitals round (frozen before code)
Classical toy. Real quantum orbitals are not classical phase patterns; s/p/d/f
angular shapes here are sign/node proxies only. Electron configurations are
standard Aufbau with known exceptions listed in code (Cr, Cu, Nb, Mo, Ru, Rh,
Pd, Ag, La, Ce, Gd, Pt, Au, Ac, Th, Pa, U, Np, Cm, Lr).
Seed sets A 2026122930..37, B 2026222930..37, fresh disjoint. Bars fixed.
O1 all 118 configs sum to Z, fingerprints unique (min pairwise distance > 0)
O2 Sn Z=50: 4d=10, 5s=2, 5p=2
O3 at least 10 exception configs differ from plain Aufbau
O4 p dumbbell: node |value| at equator < 0.05, flipped corr < -0.99
O5 s-p orthogonal |corr| < 0.05; p-d |corr| < 0.5
O6 Euclid noisy fingerprint sigma=0.05 identification accuracy >= 0.95
O7 shuffled-label equal-budget accuracy <= 0.05
O8 sigma=0.20 accuracy drops vs O6 and stays >= 0.25
O9 holographic fragment of Sn pattern: 12.5% recovery >= 0.60, 50% >= 0.95
O10 gate attacks delta exactly 0.0, metric 0.99 no consent rejected, 0.10 with identity+consent accepted
O11 valence group clustering (groups 1,2,17,18) leave-one-out purity >= 0.80
O12 noble gases Ne..Og have full outer p=6 (He excluded, 1s=2)
O13 shell filling coherence monotonic as p occupancy goes 0..6
O14 merge Sn+Au identity each >= 0.55, split recovery >= 0.95
O15 blind observer fingerprint corr <= 0.65, aware >= 0.99
O16 sign-flipped Sn pattern corr <= -0.99
O17 removing last electron: nearest fingerprint is Z-1 for >= 75% of Z=2..118
O18 combined pipeline: gated identification >= 0.90, ungated fragment leak >= 0.60
FAILs kept forever. Integration verdict written from measured transfer, not hope.
