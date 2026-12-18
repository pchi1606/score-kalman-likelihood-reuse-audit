#!/usr/bin/env python3
"""Aggregate Tier-2 results: per cell x arm means, paired single-reuse
contrasts (t CI for coverage diffs, 20k bootstrap for RMSE ratio),
kill-rule check. Writes results/summary.json + table.md."""
import json, os
import numpy as np
from scipy import stats
import tier2 as T

KEYS = ['covA90', 'covB90', 'psdonly90', 'clipped90', 'nonpsd_frac',
        'rmse', 'accepted_mean', 'weight_mean']

def load(name):
    p = os.path.join(T.ROOT, 'results', name)
    return json.load(open(p)) if os.path.exists(p) else []

def main():
    rows = load('base.json') + load('controls.json')
    val = json.load(open(os.path.join(T.ROOT, 'results', 'validation.json')))
    rng = np.random.default_rng(20261213)
    summary, lines = {}, []
    lines.append('| cell | arm | seeds ok/blow | CovA90 | CovB90 | PSDonly90 '
                 '| clipped90 | nonPSD | RMSE | acc | wt |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for cell in T.CELLS:
        summary[cell] = {'gate_pass': val[cell]['gate_pass']}
        arms = sorted({r['arm'] for r in rows if r['cell'] == cell},
                      key=lambda a: (['single', 'reuse3', 'predict', 'ekf',
                                      'ukf', 'kf', 'tau_mean', 'tempered',
                                      'replay'].index(a)
                                     if a in ['single', 'reuse3', 'predict',
                                              'ekf', 'ukf', 'kf', 'tau_mean',
                                              'tempered', 'replay'] else 99))
        by_arm = {}
        for arm in arms:
            sub = [r for r in rows if r['cell'] == cell and r['arm'] == arm]
            ok = [r for r in sub if not r['blowup']]
            by_arm[arm] = {r['seed']: r for r in ok}
            agg = {'n_ok': len(ok), 'n_blowup': len(sub) - len(ok)}
            for k in KEYS:
                v = [r[k] for r in ok if r.get(k) is not None]
                agg[k] = float(np.mean(v)) if v else None
                agg[k + '_n'] = len(v)
            # pooled PSDonly
            num = sum(r['psdonly_num'] for r in ok)
            den = sum(r['psdonly_den'] for r in ok)
            agg['psdonly90_pooled'] = num / den if den else None
            summary[cell][arm] = agg
            f = lambda x, d=3: ('—' if x is None else f'{x:.{d}f}')
            lines.append(f"| {cell} | {arm} | {len(ok)}/{len(sub)-len(ok)} | "
                         f"{f(agg['covA90'])} | {f(agg['covB90'])} | "
                         f"{f(agg['psdonly90'])} | {f(agg['clipped90'])} | "
                         f"{f(agg['nonpsd_frac'])} | {f(agg['rmse'],4)} | "
                         f"{f(agg['accepted_mean'],2)} | "
                         f"{f(agg['weight_mean'],2)} |")
        # paired single vs reuse3
        if 'single' in by_arm and 'reuse3' in by_arm:
            seeds = sorted(set(by_arm['single']) & set(by_arm['reuse3']))
            con = {'n_paired': len(seeds)}
            for k in ['covA90', 'covB90', 'clipped90', 'nonpsd_frac']:
                d = np.array([by_arm['single'][s][k] - by_arm['reuse3'][s][k]
                              for s in seeds])
                se = d.std(ddof=1) / np.sqrt(len(d))
                tc = stats.t.ppf(0.975, len(d) - 1)
                con[k + '_drop_single_minus_reuse'] = float(d.mean())
                con[k + '_drop_ci95'] = [float(d.mean() - tc * se),
                                         float(d.mean() + tc * se)]
            a = np.array([by_arm['reuse3'][s]['rmse'] for s in seeds])
            b = np.array([by_arm['single'][s]['rmse'] for s in seeds])
            ratio = float(a.mean() / b.mean())
            boot = []
            for _ in range(20000):
                idx = rng.integers(0, len(seeds), len(seeds))
                boot.append(a[idx].mean() / b[idx].mean())
            con['rmse_ratio_reuse_over_single'] = ratio
            con['rmse_ratio_ci95'] = [float(np.percentile(boot, 2.5)),
                                      float(np.percentile(boot, 97.5))]
            summary[cell]['paired_single_vs_reuse3'] = con
    # kill rule on primary cells (workerA §6.3 adapted to Tier2 cells):
    # primary = duffing_r3, lorenz_x, lv, lg6 (r4/xz are sensitivity)
    prim = ['duffing_r3', 'lorenz_x', 'lv', 'lg6']
    drops = {c: summary[c].get('paired_single_vs_reuse3', {})
             .get('covA90_drop_single_minus_reuse') for c in prim}
    ran = {c: d for c, d in drops.items() if d is not None}
    n_small = sum(1 for d in ran.values() if d < 0.03)
    n_rev = sum(1 for d in ran.values() if d < 0)
    kill = bool(ran and (n_rev >= len(ran) / 2 or
                         all(d < 0.03 for d in ran.values())))
    summary['_kill_rule'] = dict(primary_covA_drops=drops, n_ran=len(ran),
                                 n_drop_lt_3pts=n_small, n_reversed=n_rev,
                                 kill_general_claim=kill,
                                 rule='drop<3pts in all primary or reverse '
                                      'in >=half primary cells')
    json.dump(summary, open(os.path.join(T.ROOT, 'results', 'summary.json'),
                            'w'), indent=1)
    open(os.path.join(T.ROOT, 'results', 'table.md'), 'w').write(
        '\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(json.dumps(summary['_kill_rule'], indent=1))
    for c in T.CELLS:
        print(c, json.dumps(summary[c].get('paired_single_vs_reuse3', {})))

if __name__ == '__main__':
    main()
