#!/usr/bin/env python3
"""Aggregate audit results: per arm/cond means, paired CIs (seed-level t),
median NEES (mean NEES is skew/non-PSD dominated; both reported)."""
import json, os, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))

def load(stage):
    return json.load(open(os.path.join(ROOT, 'results', f'{stage}.json')))

def by(rows, cond, arm):
    return {r['seed']: r for r in rows if r['cond'] == cond and r['arm'] == arm}

def paired_ci(diffs):
    d = np.array(diffs, float); n = len(d)
    if n < 2: return float(d.mean()), (np.nan, np.nan)
    se = d.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n-1)
    return float(d.mean()), (float(d.mean()-t*se), float(d.mean()+t*se))

def summ(rows, conds, arms):
    out = {}
    for c in conds:
        for a in arms:
            d = by(rows, c, a)
            if not d: continue
            rs = list(d.values())
            nees_steps = np.array([s for r in rs for s in r['nees_steps']])
            out[(c, a)] = dict(
                n_seeds=len(rs),
                rmse=float(np.mean([r['rmse'] for r in rs])),
                rmse_sd=float(np.std([r['rmse'] for r in rs], ddof=1)),
                nees_mean=float(np.mean([r['nees'] for r in rs])),
                nees_median_steps=float(np.median(nees_steps)),
                nees_neg_frac=float(np.mean(nees_steps < 0)),
                nis=float(np.mean([r['nis'] for r in rs])),
                cov90=float(np.mean([r['cov90'] for r in rs])),
                cov95=float(np.mean([r['cov95'] for r in rs])),
                lag1=float(np.mean([r['innov_lag1'] for r in rs])),
                acc=float(np.mean([r['accepted_mean'] for r in rs])),
                traceP=float(np.mean([r['trace_P'] for r in rs])),
                wall=float(np.mean([r['wall_s'] for r in rs])))
    return out

def paired(rows, cond, a, b, key):
    da, db = by(rows, cond, a), by(rows, cond, b)
    seeds = sorted(set(da) & set(db))
    return paired_ci([da[s][key] - db[s][key] for s in seeds]), len(seeds)

def fmt_table(s):
    lines = ["cond arm    seeds  RMSE   NEESmed NEESmean NIS   cov90 cov95 lag1  acc  traceP wall"]
    for (c, a), v in sorted(s.items()):
        lines.append(f"{c} {a:6s} {v['n_seeds']:4d} {v['rmse']:.4f} {v['nees_median_steps']:8.2f} "
                     f"{v['nees_mean']:9.1f} {v['nis']:.3f} {v['cov90']:.3f} {v['cov95']:.3f} "
                     f"{v['lag1']:+.3f} {v['acc']:.2f} {v['traceP']:.4f} {v['wall']:.2f}")
    return "\n".join(lines)

if __name__ == '__main__':
    stage = sys.argv[1]
    rows = load(stage)
    conds = sorted({r['cond'] for r in rows}); arms = sorted({r['arm'] for r in rows})
    s = summ(rows, conds, arms)
    print(fmt_table(s))
    for c in conds:
        for a, b, key, lab in [('skf0','skf3','cov90','cov90 single-reuse3'),
                               ('skf0','skf3','rmse','rmse single-reuse3'),
                               ('skf3','tau4','cov90','cov90 reuse3-tau4'),
                               ('ekf','iekf','cov90','cov90 ekf-iekf')]:
            if (c,a) in s and (c,b) in s:
                (m, ci), n = paired(rows, c, a, b, key)
                print(f"{c} paired {lab}: {m:+.4f} 95%CI [{ci[0]:+.4f},{ci[1]:+.4f}] n={n}")
        if (c,'skf0') in s and (c,'skf3') in s:
            print(f"{c} RMSE ratio reuse3/single (means): "
                  f"{s[(c,'skf3')]['rmse']/s[(c,'skf0')]['rmse']:.3f}; "
                  f"NEES median ratio: {s[(c,'skf3')]['nees_median_steps']/s[(c,'skf0')]['nees_median_steps']:.2f}; "
                  f"NEES mean ratio: {s[(c,'skf3')]['nees_mean']/s[(c,'skf0')]['nees_mean']:.2f}")
