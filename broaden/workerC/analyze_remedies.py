#!/usr/bin/env python3
"""Tune post-hoc/boost constants on tuning seeds 4000-4099 (target CovB
0.90), evaluate all remedies on eval seeds 3000-3199. Success pre-stated:
CovB in [0.85,0.95] and RMSE ratio vs eval single <=1.00."""
import json, os
import numpy as np
from metrics import summarize, transform_P, nees_all, THR90

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'results')

def load(block, arm):
    d = np.load(os.path.join(RES, f'tier1_{block}_{arm}.npz'))
    return d

def err_of(d):
    return d['truth'] - d['mu']

# initial grid capped 1e3 hit endpoint on tuning CovB; extended to 1e8
# using tuning criterion only (eval not used for selection)
C_GRID = np.unique(np.concatenate([[1.0], np.logspace(0, 8, 321)]))

def tune_c(d, kind):
    """Choose c minimising |CovB_tuning-0.90|, tie smallest c.
    Fast path via NEES scaling: inflate NEES/c (sign kept);
    psd_inflate clip-NEES/c."""
    err = err_of(d)
    nees, clip, _ = nees_all(err, d['P'])
    base = nees if kind == 'inflate' else clip
    best = None
    for c in C_GRID:
        v = base / c
        covB = float(np.mean((v >= 0) & (v <= THR90))) if kind == 'inflate' \
            else float(np.mean(v <= THR90))
        key = (abs(covB - 0.90), c)
        if best is None or key < best[0]:
            best = (key, float(c), covB)
    # max achievable CovB on grid
    cmax = C_GRID[-1]; v = base / cmax
    covB_max = float(np.mean((v >= 0) & (v <= THR90))) if kind == 'inflate' \
        else float(np.mean(v <= THR90))
    return best[1], best[2], covB_max

def main():
    tuning = {a: load('tuning', a) for a in
              ['single', 'reuse', 'tempered', 'tau025', 'cavity']}
    boost_grid = [1.25, 1.5, 2.0, 3.0, 5.0, 8.0]
    boost_tuning = {}
    for b in boost_grid:
        d = load('tuning', f'boost{b}')
        s = summarize(err_of(d), d['P'], d['accepted'], d['weight'])
        boost_tuning[str(b)] = s
    b_best = min(boost_grid,
                 key=lambda b: (abs(boost_tuning[str(b)]['CovB'] - 0.90), b))
    print('boost tuning CovB:', {b: round(boost_tuning[str(b)]['CovB'], 4)
                                 for b in boost_grid}, 'best', b_best)

    tuned = {}
    for arm in ['single', 'reuse']:
        for kind in ['inflate', 'psd_inflate']:
            c, covB_t, covB_max = tune_c(tuning[arm], kind)
            tuned[f'{kind}_{arm}'] = dict(c=c, tuning_CovB=covB_t,
                                          tuning_CovB_at_cmax=covB_max)
            print(f'tune {kind} {arm}: c={c:.4g} tuningCovB={covB_t:.4f} '
                  f'maxCovB={covB_max:.4f}')
    tuned['boost'] = dict(b=b_best,
                          tuning_CovB=boost_tuning[str(b_best)]['CovB'])
    json.dump(dict(tuned=tuned, boost_tuning=boost_tuning,
                   boost_grid=boost_grid),
              open(os.path.join(RES, 'remedies_tuning.json'), 'w'), indent=1)
    # signal for boost eval run
    open(os.path.join(RES, 'boost_best.txt'), 'w').write(str(b_best))

    # ---- eval ----
    ev = {a: load('eval', a) for a in
          ['single', 'reuse', 'tempered', 'tau025', 'cavity', 'pred']}
    try:
        ev[f'boost{b_best}'] = load('eval', f'boost{b_best}')
        have_boost = True
    except FileNotFoundError:
        have_boost = False
        print('boost eval not yet run')
    single_rmse = summarize(err_of(ev['single']), ev['single']['P'])['rmse']
    rows = {}
    def add(name, d, P=None):
        s = summarize(err_of(d), d['P'] if P is None else P,
                      d['accepted'], d['weight'])
        s['rmse_ratio_vs_single'] = s['rmse'] / single_rmse
        s['success'] = bool(0.85 <= s['CovB'] <= 0.95
                            and s['rmse_ratio_vs_single'] <= 1.00)
        rows[name] = s
        print(f"{name:28s} CovA={s['CovA']:.3f} CovB={s['CovB']:.3f} "
              f"PSDonly={s['PSDonly']:.3f} clip={s['clipped']:.3f} "
              f"nonPSD={s['nonPSD']:.3f} rmse={s['rmse']:.4f} "
              f"ratio={s['rmse_ratio_vs_single']:.3f} trP={s['trace_P']:.4f} "
              f"success={s['success']}")
    add('single', ev['single'])
    add('reuse', ev['reuse'])
    add('pred_only', ev['pred'])
    for arm in ['reuse', 'single']:
        d = ev[arm]
        c = tuned[f'inflate_{arm}']['c']
        add(f'inflate_{arm}_c{c:.4g}', d, transform_P(d['P'], 'inflate', c))
        for eps in [1e-6, 1e-4, 1e-3]:
            add(f'floor_{arm}_eps{eps:g}', d, transform_P(d['P'], 'floor', eps))
        c2 = tuned[f'psd_inflate_{arm}']['c']
        add(f'psd_inflate_{arm}_c{c2:.4g}', d,
            transform_P(d['P'], 'psd_inflate', c2))
    add('cavity_reuse', ev['cavity'])
    if have_boost:
        add(f'boost_reuse_b{b_best}', ev[f'boost{b_best}'])
    add('tempered_reuse', ev['tempered'])
    add('tau025_single_control', ev['tau025'])
    # tuning summaries for base arms (context)
    tun_rows = {}
    for a, d in tuning.items():
        tun_rows[a] = summarize(err_of(d), d['P'], d['accepted'], d['weight'])
    out = dict(tuned=tuned, boost_tuning=boost_tuning, tuning_base=tun_rows,
               eval=rows, single_rmse_eval=single_rmse,
               success_criterion='CovB in [0.85,0.95] and RMSE ratio vs eval single <=1.00',
               eval_seeds='3000-3199', tuning_seeds='4000-4099')
    json.dump(out, open(os.path.join(RES, 'remedies_summary.json'), 'w'), indent=1)
    print('wrote remedies_summary.json')

if __name__ == '__main__':
    main()
