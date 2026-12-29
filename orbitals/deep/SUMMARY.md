# SUMMARY — orbitals deep make100 (28 Dec 2026)
Classical toy proxies only. Real chemistry/orbitals are quantum; bonds,
trends, mass, shell colours, crystal order are abstract proxies on textbook
configurations. Zero external replication.
PREREG_DEEP sha256 c1ebfbaa... E/F **18/20 + 18/20**.
PREREG_DEEP_V2 sha256 dad6a9bc... G/H repair **2/2 + 2/2**. Tests 4/4.

Laws: octet bond score 1.000, noble-noble 0.000; stoichiometry NaCl 1:1,
MgCl2 1:2, H2O 2:1 exact from charge proxy; noble gate acceptance 0.000,
halogen 1.000; ionization cascade distance 1.00<1.89<2.74<3.55, Z-1 ID 0.786;
isotope config identical, mass-augmented ID 1.000, config-only 0.33;
config-only trends period-3 Spearman radius 0.929, IE 0.952 (anomalies
Mg/Al, P/S limit it, not hidden); six-senses shell-colour ID 0.998-0.999 vs
shuffled 0.012; hexagon 3-way RMSE 0.084-0.089 < 2-way 0.105 < 1-way
0.150-0.152, ID 0.987; blind observer 0.44, aware 1.000; delay predictor
1.000, half-period -1.000, jitter ~0; crystal lattice order 1.000, defect
0.944, melt 0.09-0.12, anneal ~1.000; noble degree 0 vs halogen 79;
merge identity 0.992 split 1.000 forced 0.004; gate delta exactly 0,
legit low-metric accepted; sign -1.000; Euclid raw ID 1.000; interior
coupling argmax k=1.0; pi-trap opposition R=0.000, offset +0.10 R=1.000.

Breaks kept forever: D9 random config crossover same-group purity only
0.32-0.33 vs bar 0.80 (child config nearest rarely same group — crossover
destroys valence identity); D10 256-sample pattern fragment leak only
0.33-0.35 vs bar 0.60 (pattern dims >> fragment equations, same dimension
lesson as O9). V2 repairs, bars unmoved: valence-block crossover purity
0.958; coefficient-space (19-dim) fragment leak 1.000, gated no-key
-0.10..0.13, with key 1.000 — disclosed 32 equations > 19 dims, exact
linear algebra not magic.
