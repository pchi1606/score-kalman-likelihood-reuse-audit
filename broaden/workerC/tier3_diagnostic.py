#!/usr/bin/env python3
"""Tier3 reuse blowup diagnostic: seed 3028 rcond sensitivity + per-seed
RMSE quantiles / blowup counts for all Tier3 arms."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(ROOT, "..", ".."))
sys.path.insert(0, os.path.join(BASE, "exec"))
sys.path.insert(0, os.path.join(BASE, "fix2"))
sys.path.insert(0, ROOT)
import audit as A
import audit2 as A2
import tier3 as T
from metrics import summarize

out = {}
for arm in ['single', 'reuse', 'pred']:
    d = np.load(os.path.join(ROOT, 'results', f'tier3_eval_{arm}.npz'))
    r = np.sqrt(np.mean((d['truth'] - d['mu']) ** 2, axis=(1, 2)))
    keep = r <= 1.0
    s_excl = summarize((d['truth'] - d['mu'])[keep], d['P'][keep],
                       d['accepted'][keep], d['weight'][keep]) if (~keep).any() else None
    out[arm] = dict(per_seed_rmse_quantiles={
                        str(q): float(np.quantile(r, q))
                        for q in [0, .5, .9, .95, .99, 1]},
                    n_rmse_gt_1=int((r > 1).sum()),
                    blowup_seeds=[int(s) for s in d['seeds'][r > 1]],
                    summary_excl_blowup=s_excl)
A.BETA = 0.6
S = A2.get_setup(False)
truth, obs = A.gen_truth_obs(S, 3028, 'C0', stochastic=True)
diag = []
for sr, tr in [(1e-6, 1e-8), (1e-10, 1e-10), (1e-8, 1e-10), (1e-6, 1e-12)]:
    T.SCORE_RCOND = sr; T.STEIN_RCOND = tr
    o = T.Tier3(r=3, beta=0.6).run(obs, n_refine=3)
    diag.append(dict(score_rcond=sr, stein_rcond=tr,
                     rmse=float(np.sqrt(np.mean((truth[1:] - o['mu']) ** 2))),
                     accepted_mean=float(np.mean(o['accepted'])),
                     max_abs_mu=float(np.max(np.abs(o['mu'])))))
out['seed3028_rcond_sensitivity'] = diag
json.dump(out, open(os.path.join(ROOT, 'results', 'tier3_diagnostic.json'), 'w'), indent=1)
print(json.dumps(out, indent=1)[:3000])
