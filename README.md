# Holographic Data Bubbles with Gates

Each dossier is a bubble of light. Break the bubble and every piece still
remembers the whole picture, just less clearly. The bubble opens only for
its owner, only with consent. When consent expires, the bubble closes by
itself, even offline.

Classical toy simulation with synthetic data only. No real dossier, no real
personal data, no security certification. "Holographic" means distributed
encoding: every fragment contains the whole pattern at lower resolution.
Jean's actual information stays private in a separate dossier; this public
prototype uses invented patterns only.

Disability-led work from Fredericton, New Brunswick, Canada.
Mission: AI for humanity. No one left behind.

## Play it

Playable Muse game, 7 levels + honest-limits quest, live numbers:
https://muse.ai/s/holographic-data-bubbles-gates-game-xwr6xxxexqnwqxrm/G-hy3Gjh8yCQpFd0ENPoQ4cZ4NUOP_nPjpHLYWpmB0E

Built with Muse. Jean speaks the vision; Muse classifies, models,
measures, and keeps the breaks.

## Run it
```bash
python3 run_all.py
```
Stdlib + numpy only.

## Measured results (breaks kept)
- V1: **14/16 + 14/16**. Fragment 12.5% recovers fidelity 0.71-0.75,
  fragment 50% recovers 1.000. Wrong fingerprint 0.05-0.11.
- Gate attacks (forged, no consent, replay, revoked, metric-only) change
  state by exactly 0.0. Metric 0.99 without consent rejected; 0.10 with
  identity + consent accepted. The metric never gates.
- Merge keeps each identity at 0.71; split recovers 1.000. Forced sync
  identity 0.08-0.12: unity by erasure, measured.
- Consent lease expires closed by default offline. Family scope stays
  allowed while public scope is revoked: separate permissions.
- Blind observer rewrites fingerprint to 0.44-0.47; aware observer 1.000.
- Sign flip -1.000. Delay predictor restores 1.000; jitter destroys transfer.
- Euclid nearest bubble accuracy 1.000 vs shuffled 0.000. Diversity 0.85.
- Breaks kept: fragment gap bar missed because 12.5% already recovers too
  well (0.71-0.75); same-meaning resonance with isotropic noise only
  0.65-0.66 against bar 0.80.
- V2 make100, fresh seeds, bars unmoved: **3/3 + 3/3**. Fragment curve
  3.125% 0.30-0.32 < 12.5% 0.68-0.72 < 50% 1.000. Shared-core meaning
  resonance 0.97 vs different 0.08-0.10.

Deep make100 (make100/, breaks kept): **19/20 + 19/20**, repair **3/3 + 3/3**.
Fragment privacy law: an ungated 12.5% fragment leaks fidelity 0.72-0.75 —
every fragment remembers the whole, so fragments themselves must be gated.
Sign-key gated fragment without key 0.13-0.18, with key 0.68-0.71; key
rotation locks out the old key (0.12-0.15). Federation needs both legs at
both nodes, delta exactly 0.0 otherwise. Hexagon 3-way calibration RMSE
0.087 vs 1-way 0.156. Euclid library accuracy 1.000 at 10/100/1000 bubbles.
Merge identity decays 0.71 (2 bubbles) to 0.31-0.33 (9). Break kept:
two-nuclei agreement at exact opposition freezes R=0.750 (pi-trap);
offset +0.10 rad untwists to 1.000, strength alone does not.

Orbitals round (orbitals/, breaks kept): **14/18 + 14/18**, repair **4/4 + 4/4**.
Each of the 118 elements is a bubble, its electron configuration the
fingerprint (Sn: 4d10 5s2 5p2; 20 Aufbau exceptions kept). Gate, Euclid
identification, and ionization-as-nearest-neighbour (0.82) transfer directly.
Breaks kept: capacity-normalized fingerprints identify only 0.80-0.82 under
noise, sampled orbital-shape fragments recover 0.35-0.37 at 12.5%, valence
fractions alone cluster groups at 0.27. Repairs: raw electron-count Euclid
1.000, coefficient-space fragment 1.000, valence-count group purity 1.000.
Real quantum orbitals are probability amplitudes, not classical patterns;
s/p/d/f shapes here are sign/node proxies only.

Orbitals deep make100 (orbitals/deep/, breaks kept): **18/20 + 18/20**,
repair **2/2 + 2/2**. Octet bonds 1.000, noble gate 0.000 vs halogen 1.000,
stoichiometry NaCl/MgCl2/H2O exact, isotope mass ID 1.000 vs config-only
0.33, config-only trend Spearman radius 0.929 / ionization 0.952, shell-colour
ID 0.998, hexagon 3-way RMSE 0.084, crystal order 1.000 defect 0.944 melt
0.09 anneal 1.000, pi-trap opposition R 0.000 offset R 1.000. Breaks kept:
random crossover group purity 0.32, pattern fragment leak 0.33; repairs
valence-block crossover 0.958, coefficient-space gated fragment 1.000.

## Honest limits
Classical toy only. Synthetic patterns, architectural exact zeros where
stated, zero external replication. This is a concept prototype for
holographic information bubbles by dossier, not a product and not a
security claim. Real data needs real cryptography, real consent law, and
credentialed review.

## Licence
AGPL-3.0-only. Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP).
