#!/usr/bin/env python3
"""Tier3 eval summaries + agreement vs Tier1 same eval seeds/streams."""
import json, os
import numpy as np
from metrics import summarize
ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'results')

def load(p):
    return np.load(os.path.join(RES, p))

def main():
    out = {}
    single_rmse_t1 = None
    for arm in ['single', 'reuse', 'pred']:
        t3 = load(f'tier3_eval_{arm}.npz')
        t1 = load(f'tier1_eval_{arm}.npz')
        assert np.array_equal(t3['seeds'], t1['seeds'])
        assert np.max(np.abs(t3['truth'] - t1['truth'])) == 0.0
        s3 = summarize(t3['truth']-t3['mu'], t3['P'], t3['accepted'], t3['weight'])
        s1 = summarize(t1['truth']-t1['mu'], t1['P'], t1['accepted'], t1['weight'])
        if arm == 'single':
            single_rmse_t1 = s1['rmse']
            single_rmse_t3 = s3['rmse']
        agree = dict(
            mu_rms_diff=float(np.sqrt(np.mean((t3['mu']-t1['mu'])**2))),
            mu_max_abs_diff=float(np.max(np.abs(t3['mu']-t1['mu']))),
            P_fro_rel_mean=float(np.mean(
                np.linalg.norm(t3['P']-t1['P'], axis=(2, 3)) /
                np.maximum(np.linalg.norm(t1['P'], axis=(2, 3)), 1e-30))),
            trace_ratio_t3_over_t1=float(s3['trace_P']/s1['trace_P']),
            rmse_diff_t3_minus_t1=float(s3['rmse']-s1['rmse']),
            CovA_diff=float(s3['CovA']-s1['CovA']),
            CovB_diff=float(s3['CovB']-s1['CovB']),
            nonPSD_diff=float(s3['nonPSD']-s1['nonPSD']),
            per_seed_rmse_corr=float(np.corrcoef(
                np.sqrt(np.mean((t3['truth']-t3['mu'])**2, axis=(1, 2))),
                np.sqrt(np.mean((t1['truth']-t1['mu'])**2, axis=(1, 2))))[0, 1]),
            failures_t3=json.loads(str(t3['failures'])),
            failures_t1=json.loads(str(t1['failures'])),
            mean_wall_s_t3=float(np.mean(t3['wall_s'])),
            mean_wall_s_t1=float(np.mean(t1['wall_s'])),
        )
        out[arm] = dict(tier3=s3, tier1=s1, agreement=agree)
        print(arm, 'T3 CovA/B', round(s3['CovA'], 3), round(s3['CovB'], 3),
              'PSDonly', round(s3['PSDonly'], 3), 'clip', round(s3['clipped'], 3),
              'nonPSD', round(s3['nonPSD'], 3), 'rmse', round(s3['rmse'], 4),
              '| T1 CovA/B', round(s1['CovA'], 3), round(s1['CovB'], 3),
              'nonPSD', round(s1['nonPSD'], 3), 'rmse', round(s1['rmse'], 4),
              '| mu_rms_diff', round(agree['mu_rms_diff'], 4))
    for arm in out:
        out[arm]['tier3']['rmse_ratio_vs_tier3_single'] = \
            out[arm]['tier3']['rmse'] / single_rmse_t3
        out[arm]['tier1']['rmse_ratio_vs_tier1_single'] = \
            out[arm]['tier1']['rmse'] / single_rmse_t1
    json.dump(out, open(os.path.join(RES, 'tier3_summary.json'), 'w'), indent=1)
    print('wrote tier3_summary.json')

if __name__ == '__main__':
    main()
