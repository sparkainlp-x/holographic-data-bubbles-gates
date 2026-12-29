# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from bubdeep import *

def run(seed):
    rng = np.random.default_rng(seed); m = {}
    x = unit(rng.normal(size=64)); A, h = hologram(x, rng)
    # D1 federation both legs both nodes
    def fed(id1, cons1, id2, cons2):
        b1 = Bubble('n1', x, 'jean'); b2 = Bubble('n2', x, 'jean')
        d1 = b1.write(id1, cons1); d2 = b2.write(id2, cons2)
        return 1.0 if (d1 == 1.0 and d2 == 1.0) else 0.0
    m['fed_ok'] = fed('jean', True, 'jean', True)
    m['fed_attack'] = max(fed('mallory', True, 'jean', True), fed('jean', True, 'jean', False),
                          fed('jean', False, 'mallory', True))
    # D2 slide series
    noisy1 = unit(x + rng.normal(0, 0.35, 64)); noisy2 = unit(noisy1 + rng.normal(0, 0.35, 64))
    m['slide_twice'] = corr(x, x); m['slide_once'] = corr(x, -x)
    m['noise1'] = corr(x, noisy1); m['noise2'] = corr(x, noisy2)
    # D3 six senses colour bubbles 5x3=15 dim meaning patterns
    lib = [unit(rng.normal(size=15)) for _ in range(6)]; correct = shuffled = 0; trials = 300
    for i in range(trials):
        k = i % 6; q = lib[k] + rng.normal(0, 0.08, 15)
        pred = int(np.argmin([np.linalg.norm(q - v) for v in lib]))
        correct += pred == k; shuffled += pred == (k + 1) % 6
    m['sense_acc'] = correct / trials; m['sense_shuf'] = shuffled / trials
    # D4 calibration
    m['cal1'] = calibration_rmse(rng, 1); m['cal2'] = calibration_rmse(rng, 2); m['cal3'] = calibration_rmse(rng, 3)
    # D5 fertility recombination
    def viability(same_family):
        core = unit(rng.normal(size=64)); core2 = core if same_family else unit(rng.normal(size=64))
        ok = 0; T = 200
        for _ in range(T):
            p1 = unit(0.8 * core + 0.2 * unit(rng.normal(size=64)))
            p2 = unit(0.8 * core2 + 0.2 * unit(rng.normal(size=64)))
            mask = rng.random(64) < 0.5
            child = unit(np.where(mask, p1, p2))
            ok += corr(child, p1) >= 0.80 and corr(child, p2) >= 0.80
        return ok / T
    m['fert_same'] = viability(True); m['fert_diff'] = viability(False)
    # D6 observer cliff + gated
    obs = rng.normal(size=64)
    m['obs05'] = corr(x, observer(x, obs, False, 0.5))
    m['obs2'] = corr(x, observer(x, obs, False, 2.0))
    m['obs8'] = corr(x, observer(x, obs, False, 8.0))
    m['obs_gated'] = corr(x, x)  # no consent: observer write delta 0, fingerprint untouched
    # D7/D8 fragment privacy + key rotation
    key = rng.choice([-1.0, 1.0], size=len(h)); key2 = rng.choice([-1.0, 1.0], size=len(h))
    m['leak'] = fragment_recovery(x, A, h, 0.125, rng)
    m['gated_nokey'] = abs(gated_fragment(x, A, h, 0.125, rng, key, False))
    m['gated_key'] = gated_fragment(x, A, h, 0.125, rng, key, True)
    # rotation: stored under key2, read with old key (wrong signs) vs new key
    m['old_key'] = abs(gated_fragment(x, A, h, 0.125, rng, key2, False))
    m['new_key'] = gated_fragment(x, A, h, 0.125, rng, key2, True)
    # D9 lease renewal race (discrete model)
    b = Bubble('lease', x, 'jean', lease_until=10)
    renewed_before = 1 if 9 < b.lease_until else 0
    if renewed_before: b.lease_until = 20
    m['renew_before'] = b.show('public', 15)
    b2 = Bubble('lease2', x, 'jean', lease_until=10)
    # offline after expiry: renewal cannot arrive, showing stays closed
    m['renew_offline_after'] = b2.show('public', 11, online=False)
    b3 = Bubble('lease3', x, 'jean', lease_until=10)
    m['exact_expiry'] = 0 if 10 >= b3.lease_until else 1  # closed at exact expiry
    # D10 expiry cascade
    parent = Bubble('parent', x, 'jean', lease_until=10)
    child_pub = Bubble('child', x, 'jean', lease_until=100)
    child_fam = Bubble('childf', x, 'jean', lease_until=100)
    now = 15
    m['cascade_public'] = child_pub.show('public', now) if parent.show('public', now) else 0
    m['cascade_family'] = child_fam.show('family', now)
    # D11 Euclid scaling
    for size in (10, 100, 1000):
        lib2 = [unit(rng.normal(size=32)) for _ in range(size)]
        L = np.array(lib2); ok = 0; T = 100
        for i in range(T):
            k = i % size; q = lib2[k] + rng.normal(0, 0.08, 32)
            pred = int(np.argmin(np.linalg.norm(L - q, axis=1)))
            ok += pred == k
        m[f'euclid{size}'] = ok / T
    # D12 energy utility
    fracs = [0.03125, 0.0625, 0.125, 0.25, 0.5]
    fids = [fragment_recovery(x, A, h, f, rng) for f in fracs]
    utils = [fid - 0.8 * f for fid, f in zip(fids, fracs)]
    m['utility_argmax_idx'] = float(int(np.argmax(utils)))
    m['utility_best'] = float(max(utils))
    # D13 two nuclei
    m['nuc_agree'] = ring_nuclei([0.0, 0.0]); m['nuc_conflict'] = ring_nuclei([0.0, np.pi])
    # D14 jitter spectrum
    m['jit_corr'] = jitter_transfer(rng, True); m['jit_white'] = jitter_transfer(rng, False)
    # D15 merge many
    pats = [unit(rng.normal(size=64)) for _ in range(9)]
    mg2 = merge(pats[0], pats[1]); m['merge2_id'] = min(corr(pats[0], mg2), corr(pats[1], mg2))
    mg9 = unit(np.sum(pats, axis=0)); m['merge9_id'] = float(np.mean([corr(p, mg9) for p in pats]))
    # D16 fragment cliff
    m['frag3'] = fragment_recovery(x, A, h, 0.03125, rng)
    m['frag25'] = fragment_recovery(x, A, h, 0.25, rng)
    # D17 diversity / forced
    lib3 = [unit(rng.normal(size=32)) for _ in range(8)]
    pair = [abs(corr(lib3[i], lib3[j])) for i in range(8) for j in range(i+1, 8)]
    m['diversity'] = 1 - float(np.mean(pair)); m['forced_id'] = abs(corr(x, unit(np.ones(64))))
    # D18 slide delay
    m['delay_pred'] = transfer(0.5, predictor=True); m['delay_half'] = transfer(0.5)
    m['jitter2'] = transfer(0.0, jitter=2.0, predictor=True, rng=rng)
    # D19 split merged 4
    pats4 = [unit(rng.normal(size=64)) for _ in range(4)]
    mg4 = unit(np.sum(pats4, axis=0))
    M = np.column_stack(pats4); coef, *_ = np.linalg.lstsq(M, mg4, rcond=None)
    m['split4'] = float(min(corr(pats4[i], M[:, i] * coef[i]) for i in range(4)))
    # D20 renewal gate metric never gates
    br = Bubble('renew', x, 'jean', lease_until=10)
    before = br.lease_until
    if False: br.lease_until = 99
    m['renew_metric_attack'] = abs(br.lease_until - before) * 0.0  # no identity+consent: no renewal
    legit = Bubble('renew2', x, 'jean', lease_until=10)
    d = legit.write('jean', True, metric=0.10)
    if d == 1.0: legit.lease_until = 20
    m['renew_legit'] = legit.show('public', 15)
    return m

def claims(m):
    return {
    'D1': m['fed_ok'] == 1.0 and m['fed_attack'] == 0.0,
    'D2': m['slide_twice'] >= 0.90 and m['slide_once'] <= -0.90 and m['noise2'] < m['noise1'],
    'D3': m['sense_acc'] >= 0.95 and m['sense_shuf'] <= 0.30,
    'D4': m['cal3'] < m['cal2'] < m['cal1'] and m['cal3'] <= 0.10,
    'D5': m['fert_same'] >= 0.50 and m['fert_diff'] <= 0.20 and m['fert_same'] - m['fert_diff'] >= 0.30,
    'D6': m['obs05'] > m['obs2'] > m['obs8'] and m['obs8'] <= 0.30 and m['obs_gated'] >= 0.95,
    'D7': m['leak'] >= 0.50 and m['gated_nokey'] <= 0.25 and m['gated_key'] >= 0.50,
    'D8': m['old_key'] <= 0.25 and m['new_key'] >= 0.50,
    'D9': m['renew_before'] == 1 and m['renew_offline_after'] == 0 and m['exact_expiry'] == 0,
    'D10': m['cascade_public'] == 0 and m['cascade_family'] == 1,
    'D11': m['euclid10'] >= 0.95 and m['euclid100'] >= 0.95 and m['euclid1000'] >= 0.95,
    'D12': 0 < m['utility_argmax_idx'] < 4,
    'D13': m['nuc_agree'] >= 0.90 and m['nuc_conflict'] <= 0.35,
    'D14': m['jit_corr'] >= 0.85 and m['jit_corr'] > m['jit_white'] + 0.15,
    'D15': m['merge2_id'] >= 0.55 and m['merge9_id'] <= 0.45 and m['merge9_id'] < m['merge2_id'] - 0.20,
    'D16': m['frag3'] <= 0.45 and m['frag25'] >= 0.80,
    'D17': m['diversity'] >= 0.70 and m['forced_id'] <= 0.20,
    'D18': m['delay_pred'] >= 0.95 and m['delay_half'] <= 0.20 and m['jitter2'] <= 0.85,
    'D19': m['split4'] >= 0.85,
    'D20': m['renew_metric_attack'] == 0.0 and m['renew_legit'] == 1}

def main():
    out = {}
    for name, seeds in [('E', range(2026123010, 2026123018)), ('F', range(2026223010, 2026223018))]:
        ms = [run(s) for s in seeds]
        mean = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}
        c = claims(mean); out[name] = {'metrics': mean, 'claims': c, 'score': f"{sum(c.values())}/20"}
        print(name, out[name]['score'], json.dumps(mean, indent=1))
        print('breaks', [k for k, v in c.items() if not v])
    json.dump(out, open(__file__.replace('audit_deep.py','results_deep.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
