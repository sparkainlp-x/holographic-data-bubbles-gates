# PREREG — orbitals deep make100 (frozen before code)
Classical toy proxies only. Real orbitals/chemistry are quantum; configs are
textbook data, bonds/trends/mass are abstract proxies. Zero external replication.
Seed sets E 2026123100..107, F 2026223100..107, 8 seeds each, ensemble means.
Bars fixed; breaks kept; repair only new prereg fresh seeds.
D1 octet bond: valence-complement pairs (donor v<=3, acceptor v>=5, v sum 8)
   bond score >=0.90 mean; noble-noble <=0.10.
D2 stoichiometry search finds NaCl 1:1, MgCl2 1:2, H2O 2:1 charge-neutral exact.
D3 noble closed-shell gate: noble bond acceptance <=0.05, halogen >=0.80.
D4 ionization cascade: removing k=1..4 electrons, nearest config distance
   strictly increasing in k (mean), and Z-k identification >=0.75 at k=1.
D5 isotope: same Z diff neutron proxy: config fingerprint identical (dist 0),
   mass-augmented fingerprint separates isotopes ID >=0.95 under noise 0.01,
   config-only ID of isotope <=0.60 (cannot tell).
D6 periodic trend config-only: radius proxy period/Zeff Spearman vs known
   period-3 covalent radii >=0.90; IE proxy Zeff^2/n^2 Spearman vs known
   period-3 first IE >=0.90.
D7 six-senses colour per shell: shell-colour encoding ID of 118 >=0.95 noise 0.02,
   shuffled colour control <=0.20.
D8 hexagon 3-way calibration element ID: 3-frame RMSE < 2-frame < 1-frame,
   3-frame ID >=0.95.
D9 fertility recombination: same-group parent crossover child group purity
   >=0.80; different-group <=0.40.
D10 fragment privacy element: ungated 12.5% fragment leak corr >=0.60;
    sign-key gated no-key <=0.25; with key >=0.55.
D11 observer: blind observer element fingerprint corr <=0.60; aware >=0.95;
    gated blind delta exactly 0.
D12 delay slide: predictor identity corr >=0.95; half-period delay no predictor
    <=0.20; jitter 2.0 with predictor <=0.85.
D13 crystal lattice bubbles: alternating NaCl-proxy lattice order >=0.95;
    one defect drops order >=0.05; melt noise sigma2 order <=0.50;
    anneal recovers >=0.90.
D14 bond network: element bubble graph edges valence-complement, noble degree
    <= halogen degree (mean), graph clustering > shuffled-label control.
D15 merge valence: bonded merge identity each >=0.60, split recovery >=0.95,
    forced sync identity <=0.20.
D16 gate attacks on element bubble delta exactly 0, metric never gates.
D17 sign flip element readout corr <=-0.95.
D18 Euclid library 118 noisy ID raw-count >=0.95 at sigma 0.05 electrons.
D19 interior optimum: bond utility vs coupling argmax interior (not min/max grid).
D20 pi-trap element: two nuclei exact opposition R <=0.85 any strength;
    offset +0.10 R >=0.95.
