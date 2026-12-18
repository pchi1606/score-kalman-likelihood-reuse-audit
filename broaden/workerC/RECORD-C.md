# Worker C record: remedies + Tier 3 reimplementation (n=4 oscillator primary)

Date 2026-12-13. Nothing sent. Write scope broaden/workerC/ only. procs<=2 throughout.
Plan: plan-review-2026-12-13/PLAN-V2.md + workerA-broaden.md 4.5/4.6/6. Base: exec/audit.py, fix2/audit2.py, companion (read-only imports for Tier 1; Tier 3 core imports no companion).

## Protocol
- Eval seeds 3000-3199 (200, fresh), tuning seeds 4000-4099 (100, disjoint). Same truth/obs streams per seed across arms (audit.gen_truth_obs). 25 steps, r=3, scalar obs q1, R=0.09, sigma=0.4, beta=0.6, kappa=0.3. Zero failures/blowups in Tier 1 arms (200/200, 100/100 each).
- Metrics pooled over 5000 eval seed-steps unless stated: CovA raw NEES<=chi2_90(4) (negative NEES covered), CovB 0<=NEES<=thr, PSDonly per-seed mean conditional on min-eig>=0 at relative rounding tolerance (strict pooled also in json), clipped = eig-clip-at-0 pseudoinverse NEES<=thr, nonPSD strict min-eig<0 fraction, RMSE pooled, ratio vs eval single. Singular P (nearest-PSD arms): NEES by pseudoinverse dropping rounding-scale eigenvalues (|w|<=1e-12 w_max); strict nonPSD on those rows is reconstruction rounding, nonPSD_rel in json is ~0.
- Success pre-stated (workerA 4.5): CovB in [0.85,0.95] AND RMSE ratio vs single <=1.00 on eval seeds.

## Remedies: definitions
- Inflation: P->cP post-hoc, mean kept, c per arm from grid targeting tuning CovB=0.90 (min |CovB-0.90|, tie smallest c). Initial c grid capped 1e3 hit its endpoint on tuning; grid extended to 1e8 using the tuning criterion only, eval not used for selection.
- Flooring: eigenvalues floored at eps in {1e-6,1e-4,1e-3} post-hoc, mean kept, no tuning.
- Nearest-PSD+inflation: eigenvalues clipped at 0, then cP, c tuned as inflation (pseudoinverse NEES).
- Cavity reuse: each reuse pass lam_refit - lam_lik + lam_lik = lam_refit (subtract previous likelihood contribution, re-add same likelihood; net recovery of refit alone, no extra likelihood weight), same accept-if-residual-falls rule, up to 3 passes. Single-arm cavity is a no-op by construction, not run.
- Variance-boosted reuse (our operationalisation in the spirit of Lei et al. multi-pass variance boosting): before each refit pass, centre recovered moments on posterior shift, scale degree-d centred moments by b^(d/2) (variance x b, mean kept), convert back, refit, add lam_lik; same acceptance rule. b grid {1.25,1.5,2,3,5,8} on tuning seeds targeting CovB=0.90.
- Tempered reuse promoted: weights [0.25,0.25,0.25,0.25]; tau025 single-pass equal-weight control.
- Inflation/flooring/nearest-PSD applied to reuse and single; cavity/boost/tempered are reuse arms.

## Tuning results (seeds 4000-4099)
- Boost tuning CovB by b: b=1.25: 0.067, b=1.5: 0.094, b=2.0: 0.112, b=3.0: 0.115, b=5.0: 0.115, b=8.0: 0.118. Best b=8.0 is the grid endpoint; CovB plateaus 0.115-0.118 for b>=3 as accepted passes fall (0.33 at b=3 to 0.17 at b=8), approaching single-arm behaviour, so no larger b was run. Target 0.90 unreachable in grid.
- inflate_single: c=2.113e+07, tuning CovB=0.755, CovB at grid max=0.755.
- psd_inflate_single: c=3350, tuning CovB=0.898, CovB at grid max=0.996.
- inflate_reuse: c=3.548e+07, tuning CovB=0.816, CovB at grid max=0.816.
- psd_inflate_reuse: c=6310, tuning CovB=0.900, CovB at grid max=0.998.
- Inflation cap: CovB cannot exceed fraction NEES>=0 (negative NEES stays negative under cP): tuning caps 0.816 reuse / 0.755 single, so CovB=0.90 is unreachable by inflation at any c; selected c is where the cap is essentially reached, hence astronomically large.
- Tuning base: single CovA/CovB 0.359/0.114, reuse 0.222/0.038, tempered 0.220/0.048, cavity 0.224/0.036.

## Eval results (seeds 3000-3199)
| arm | CovA | CovB | PSDonly | clipped | nonPSD | RMSE | ratio | traceP | success |
|---|---|---|---|---|---|---|---|---|---|
| single | 0.353 | 0.115 | 0.222 | 0.144 | 0.493 | 0.3453 | 1.000 | 0.03137 | no |
| reuse | 0.204 | 0.033 | 0.045 | 0.038 | 0.350 | 0.3389 | 0.982 | 0.01459 | no |
| pred_only | 0.846 | 0.846 | 0.846 | 0.846 | 0.000 | 0.3379 | 0.979 | 0.3822 | no |
| inflate_reuse_c3.548e+07 | 0.999 | 0.829 | 1.000 | 0.996 | 0.350 | 0.3389 | 0.982 | 5.178e+05 | no |
| floor_reuse_eps1e-06 | 0.029 | 0.029 | 0.029 | 0.029 | 0.000 | 0.3389 | 0.982 | 0.01485 | no |
| floor_reuse_eps0.0001 | 0.030 | 0.030 | 0.030 | 0.030 | 0.000 | 0.3389 | 0.982 | 0.01501 | no |
| floor_reuse_eps0.001 | 0.035 | 0.035 | 0.035 | 0.035 | 0.000 | 0.3389 | 0.982 | 0.01698 | no |
| psd_inflate_reuse_c6310 | 0.914 | 0.914 | 0.914 | 0.911 | 0.236 | 0.3389 | 0.982 | 93.68 | YES |
| inflate_single_c2.113e+07 | 1.000 | 0.762 | 1.000 | 0.993 | 0.493 | 0.3453 | 1.000 | 6.629e+05 | no |
| floor_single_eps1e-06 | 0.096 | 0.096 | 0.096 | 0.096 | 0.000 | 0.3453 | 1.000 | 0.03297 | no |
| floor_single_eps0.0001 | 0.098 | 0.098 | 0.098 | 0.098 | 0.000 | 0.3453 | 1.000 | 0.03311 | no |
| floor_single_eps0.001 | 0.106 | 0.106 | 0.106 | 0.106 | 0.000 | 0.3453 | 1.000 | 0.03489 | no |
| psd_inflate_single_c3350 | 0.922 | 0.922 | 0.922 | 0.915 | 0.345 | 0.3453 | 1.000 | 110.4 | YES |
| cavity_reuse | 0.225 | 0.033 | 0.035 | 0.040 | 0.398 | 0.3377 | 0.978 | 0.01254 | no |
| boost_reuse_b8.0 | 0.316 | 0.114 | 0.195 | 0.140 | 0.461 | 0.3438 | 0.996 | 0.03194 | no |
| tempered_reuse | 0.226 | 0.051 | 0.064 | 0.061 | 0.354 | 0.3378 | 0.978 | 0.01725 | no |
| tau025_single_control | 0.354 | 0.142 | 0.238 | 0.164 | 0.461 | 0.3439 | 0.996 | 0.03845 | no |

Accepted/weight means (eval): reuse acc 0.82 w 1.82; tempered acc 0.74 w 0.44; cavity acc 0.85 w 1.00; boost b=8 acc 0.18 w 1.18.

### Remedy verdict
- Only nearest-PSD+inflation meets the pre-stated criterion, for both reuse (CovB 0.914, ratio 0.982) and single (0.922, ratio 1.000), and it does so degenerately: c=6310 (reuse) / 3350 (single), mean traceP 93.7 / 110.4 against 0.015 / 0.031 unremedied and 0.382 predict-only. The ellipsoid is ~250-290x the predict-only trace and error in clipped directions is discarded by the pseudoinverse. Formal pass, not a usable calibrated covariance; any success claim must carry c and trace.
- Inflation fails at any c (CovB caps 0.829 reuse / 0.762 single on eval, the NEES>=0 fraction) despite c~3.5e7/2.1e7 and traceP ~5e5/7e5.
- Flooring fails and lowers CovA (reuse 0.204 -> 0.029-0.035): it removes negative-NEES steps from the covered count while floored directions still carry large error (median NEES 199 at eps=1e-3).
- Cavity reuse does not help: CovB 0.033, same as reuse, CovA 0.225 vs 0.204, nonPSD 0.398 vs 0.350, RMSE ratio 0.978. Removing the extra likelihood weight while keeping refit/recovery iteration leaves calibration unchanged, consistent with the refit step carrying the miscalibration.
- Variance boost b=8 is the best in-loop remedy (CovB 0.114 vs reuse 0.033, PSDonly 0.195, clipped 0.140) but far from 0.85, with nonPSD 0.461 and RMSE ratio 0.996; it mainly suppresses accepted passes (0.17 vs 0.82).
- Tempered reuse CovB 0.051 vs tau025 single control 0.142 at similar RMSE ratio (0.978 vs 0.996): tempering does not repair reuse calibration.
- Predict-only reference CovA=CovB=0.846, RMSE ratio 0.979: no update beats every updated arm on coverage at kept RMSE on these seeds.
- Kill-rule note (workerA 6.5): no non-degenerate remedy meets the criterion in this system; report as negative remedy result, do not tune on eval seeds. Multi-system remedy claim still owed (Lorenz, n=6b not in this task).

## Tier 3 bounded reimplementation
From equations in tier3.py (no companion imports in core; driver uses audit.gen_truth_obs only for identical streams).

| choice | Tier 3 | Tier 1 shipped |
|---|---|---|
| score fit | dense lstsq A lam=b, rcond=1e-6 | Jacobi Cholesky + iterative refinement, rcond=1e-10 |
| Stein recovery | dense lstsq from Stein rows, rcond=1e-8 | dense lstsq via precomputed structure, rcond=1e-10 |
| Stein closure (predict) | dense lstsq via pinv rcond=1e-8, lam fixed per interval | QR active rows, triangular solve / lstsq fallback 1e-8 |
| predict integrator | coupled RK4 (moments, mu), dt=0.005, linearisation at current mu | Euler dt=0.005, linear matrix at interval-start mu |
| initial moments | exact Gaussian centred (Wick) | 2M-sample MC moments |
| coupling self term | corrected: -kappa*n_neighbours on own-position shift | shipped: diagonal (extra damping) |
| retained conventions | r=3 K=4, likelihood lambda, accept-if-residual-falls up to 3 passes, r>2 recentring zeroes first moments, cov E[zz^T]-shift shift^T | same |

### Validation gates (all pass; eval arms run only after pass)
- V1 LG r=2 vs exact KF (RK4 Riccati), single and reuse: max mu diff 2.19e-15, max P diff 1.22e-15 (gate 1e-6); reuse accepted 0 (Gaussian branch).
- V2 predict cov vs Riccati, LG predict-only: r=2 and r=3 max relative Frobenius 1.09e-16 (gates 1e-4 / 0.02).
- V4 score/Stein roundtrip exact Gaussian r=3: max abs moment diff 1.58e-15, resid 2.02e-15 (gate 1e-3 deg<=2).
- V3 MC moments, one predict interval, nonlinear, N=100000 particles Euler dt=0.001: cov relative Frobenius 0.0054 (gate 0.05), mean abs diffs <= 0.0021 vs MC SE ~0.0007 (gate 5SE+0.002).
- Descriptive 25-step predict-only vs MC: cov rel Frobenius mean 0.017, final 0.084; final mean abs diff up to 0.150 (mu follows drift(mu), true mean does not; closure truncation accumulates). Not a gate.

### Tier 3 eval (seeds 3000-3199, same streams) and agreement vs Tier 1
| arm | tier | CovA | CovB | PSDonly | clipped | nonPSD | RMSE | traceP | acc |
|---|---|---|---|---|---|---|---|---|---|
| single | tier3 | 0.475 | 0.128 | 0.422 | 0.174 | 0.708 | 0.3430 | 0.03654 | 0.00 |
| single | tier1 | 0.353 | 0.115 | 0.222 | 0.144 | 0.493 | 0.3453 | 0.03137 | 0.00 |
| reuse | tier3 | 0.336 | 0.045 | 0.166 | 0.059 | 0.752 | 8.0825 | -0.0007924 | 0.96 |
| reuse | tier1 | 0.204 | 0.033 | 0.045 | 0.038 | 0.350 | 0.3389 | 0.01459 | 0.82 |
| pred | tier3 | 0.909 | 0.909 | 0.909 | 0.909 | 0.000 | 0.3380 | 0.4641 | 0.00 |
| pred | tier1 | 0.846 | 0.846 | 0.846 | 0.846 | 0.000 | 0.3379 | 0.3822 | 0.00 |

- single agreement: mu RMS diff 0.0813, max 0.4489; CovA diff +0.122, CovB diff +0.013, nonPSD diff +0.216; per-seed RMSE corr 0.956; mean wall s/seed T3 1.14 vs T1 1.54.
- reuse agreement: mu RMS diff 8.0774, max 1085.8571; CovA diff +0.132, CovB diff +0.011, nonPSD diff +0.402; per-seed RMSE corr -0.067; mean wall s/seed T3 1.51 vs T1 1.98.
- pred agreement: mu RMS diff 0.0013, max 0.0029; CovA diff +0.063, CovB diff +0.063, nonPSD diff +0.000; per-seed RMSE corr 1.000; mean wall s/seed T3 0.95 vs T1 0.43.
- Tier 3 reuse blowup: 1/200 seeds (3028) diverges from step 12, per-seed RMSE 114.2, pooled RMSE 8.08; median per-seed RMSE 0.314. Excluding that seed (sensitivity only, not headline): CovA 0.335, CovB 0.045, PSDonly 0.166, clipped 0.058, nonPSD 0.752, RMSE 0.3388 (ratio vs Tier 3 single 0.987). No non-finite failures; blowup is finite divergence, counted in headline.
- Seed 3028 rcond diagnostic: Stein rcond 1e-8 (Tier 3 choice) RMSE 114.2; Stein rcond 1e-10 RMSE 0.205 and 1e-12 RMSE 0.205 at either score rcond. The looser Stein tolerance, not the score fit, drives the divergence: implementation-sensitivity finding.
- Direction replicates under Tier 3: single->reuse CovA 0.475->0.336, CovB 0.128->0.045, clipped 0.174->0.059, at kept median RMSE. Tier 3 predict-only Cov 0.909 vs Tier 1 0.846 (corrected coupling + exact init + RK4 bundle; not separable here). Tier 3 nonPSD is higher (single 0.708 vs 0.493; reuse 0.752 vs 0.350) while CovB is slightly higher: solver/init/integrator bundle shifts indefiniteness rate materially, coverage conclusion unchanged.

## Files
- Code: metrics.py, remedies.py, analyze_remedies.py, tier3.py, run_tier3.py, tier3_diagnostic.py, analyze_tier3.py
- Results: results/remedies_summary.json, results/remedies_tuning.json, results/tier3_validation.json, results/tier3_summary.json, results/tier3_diagnostic.json, results/tier1_{tuning,eval}_*.npz, results/tier3_eval_*.npz (mu/P/truth/accepted per seed)
- Hashes: hashes.sha256
