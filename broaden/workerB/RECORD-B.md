# Worker B — Tier 2 systems (Score Kalman broadening), 2026-12-13

Label: **Tier 2 = our moment-predict generator + shipped update/recovery.**
Nothing sent. Write scope: `broaden/workerB/` only. Procs ≤ 2.
Plan basis: `plan-review-2026-12-13/PLAN-V2.md`,
`workerA-broaden.md` §4, §4.2, §6. Base code read: `exec/audit.py`,
`fix2/audit2.py`, companion `g0/companion/skf/numerics.py` +
`experiments/coupled_oscillators.py` (generic numerics, unmodified).

## Design (fixed before filter runs)

Generic polynomial-drift Dynkin generator (`tier2.py`): centered
z = x − mu, mu′ = f(mu) (shipped centering); exact expansion of
f(mu+z) − f(mu); moment ODE to degree K = 2r−2; unclosed terms resolved
by Stein closure. Quadratic drift needs only degree K+1 (closure
equations identical to shipped); cubic Duffing also needs K+2, so the
closure precompute is generalised to the needed unknown set in the
shipped dict format, dropping Stein terms above the unknown set as the
shipped precompute drops terms above K+1. Closure solve, score
matching, Stein/Gaussian recovery, recenter, acceptance rule
(resid_new < resid), thresholds: shipped code, audit/audit2 settings.
Exact Gaussian initial moments (shipped `gaussian_raw_moments_diag`).
Truth: Euler–Maruyama dt=0.001 from prior, paired across arms, audit
rng offsets (seed·100003+11/22/33). Fresh seeds 3000–3199, 200/cell.
Metrics per audit/audit2/audit3: CovA90 (negative NEES covered), CovB90
(not covered), PSDonly90 (per-seed mean over PSD steps; pooled in
summary.json), clipped90 (eigenvalue-clipped pseudoinverse NEES),
nonPSD fraction, RMSE (mean per-step; pooled also stored), accepted
passes, mean weight, blowups counted per arm-seed (metrics over
non-blowup seeds, counts stated). Paired single−reuse t CIs; RMSE ratio
reuse/single with 20k paired bootstrap.
Arms: single, reuse3, predict, EKF, UKF (shipped baselines,
kappa=max(0,3−n)); lg6 also exact-discretisation KF reference.
Controls (duffing_r3, lorenz_x): tau-mean (single pass, tau = realised
mean reuse weight), tempered (0.25×4), replay (single pass, per-step
realised reuse weight, same seed).
Kill rule: CovA drop <3 pts in all primary cells (duffing_r3, lorenz_x,
lv, lg6) or reversal in ≥half of primary cells kills the general claim
(r4/xz cells are sensitivity).

Cells (choices not fixed by the brief are ours, stated):
- duffing_r3, duffing_r4: n=2, dx1=x2, dx2=(x1−x1³−0.3x2)dt+0.15dW,
  obs x1, R=0.04, dt_pred=0.2, 25 steps, prior mean (0.8,0),
  cov diag(0.2²,0.2²).
- lorenz_x, lorenz_xz (r=3), lorenz_x_r4: n=3, (10,28,8/3), sigma=1.0
  all coords, dt_pred=0.05, 50 steps, obs x (resp. x,z), R=1.0/coord,
  prior mean (−8,8,27), cov I. Lorenz is a protocol-generality system,
  not an SKF claim by the audited authors.
- lv: n=2, alpha=1, beta=0.5, gamma=0.8, delta=0.3,
  dx1=(x1−0.5x1x2)dt+0.3dW, dx2=(0.3x1x2−0.8x2)dt+0.2dW, obs x1,
  R=0.09, dt_pred=0.2, 25 steps, r=3, prior mean (2.5,1.5),
  cov diag(0.3²,0.3²). Truth non-positivity fraction recorded.
- lg6: n=6 random stable A (seed 20261213; orthogonal similarity of
  diag(−0.3..−1.8) + 0.5·normalised skew part), sigma=0.4 all coords,
  obs x1,x3, R=0.09, dt_pred=0.15, 25 steps, r=3, prior sd 0.15.
  Exact KF reference arm included.

Validation gate per generator, before filter runs (`validate.py`):
one dt_pred predict from prior and from a shifted mean vs 10⁶-particle
MC: |mean err| ≤ 0.05·sd_MC + 3·MC-SE per coord, cov rel. Frobenius
≤ 0.10, diag var rel. err ≤ 0.15; lg6 also vs exact Riccati
discretisation (cov relF ≤ 0.02). Full-horizon predict-only vs MC is
informational only. A failing generator is reported not run; no silent
tuning (the only post-first-look changes were MC vectorisation and
checkpointing; gate criteria unchanged).

Gate outcome: duffing_r3/r4, lv, lg6 PASS (cov relF ≤ 0.0032; lg6
Riccati relF 0.0037). Lorenz cells initially FAIL on mean only
(err 0.121/0.103 vs tol 0.041/0.050; cov relF 0.0175 passed), identical
across r/obs. Diagnostic: error is Euler discretisation mismatch —
generator dt_ode=0.005 (shipped oscillator value) vs MC/truth dt=0.001
at |f|≈160; mean err at dt_ode 0.0025/0.001/0.0005 was
0.046/0.0015/0.013, i.e. the Dynkin terms are not the source.
Amendment (disclosed, v1 fail preserved in
`results/validation_v1_lorenz_fail.json`): Lorenz dt_ode=0.001 for
generator and baselines; re-gate PASS (mean err ≤0.0015, cov relF
0.0030). All other cells keep dt_ode=0.005.
Full-horizon predict-only (informational): blows up for duffing_r3 and
all Lorenz cells; duffing_r4 cov relF 2.44; lv 0.041; lg6 0.008.
Predict-arm blowups in filter runs are therefore expected and counted,
not hidden.

## Results

All cells ran (200 seeds/arm; base 7200 rows, controls 1200 rows).
Tier 2 label applies to every number below.

| cell | arm | seeds ok/blow | CovA90 | CovB90 | PSDonly90 | clipped90 | nonPSD | RMSE | acc | wt |
|---|---|---|---|---|---|---|---|---|---|---|
| duffing_r3 | single | 200/0 | 0.253 | 0.144 | 0.170 | 0.218 | 0.164 | 0.2235 | 0.00 | 1.00 |
| duffing_r3 | reuse3 | 200/0 | 0.225 | 0.072 | 0.083 | 0.161 | 0.196 | 0.2011 | 1.54 | 2.54 |
| duffing_r3 | predict | 0/200 | — | — | — | — | — | — | — | — |
| duffing_r3 | ekf | 200/0 | 0.911 | 0.911 | 0.911 | 0.911 | 0.000 | 0.1040 | 0.00 | 1.00 |
| duffing_r3 | ukf | 200/0 | 0.926 | 0.926 | 0.926 | 0.926 | 0.000 | 0.1039 | 0.00 | 1.00 |
| duffing_r3 | tau_mean | 200/0 | 0.171 | 0.095 | 0.103 | 0.149 | 0.115 | 0.1921 | 0.00 | 2.54 |
| duffing_r3 | tempered | 200/0 | 0.201 | 0.074 | 0.078 | 0.155 | 0.170 | 0.1876 | 1.25 | 0.56 |
| duffing_r3 | replay | 200/0 | 0.193 | 0.087 | 0.098 | 0.151 | 0.155 | 0.1956 | 0.00 | 2.54 |
| duffing_r4 | single | 200/0 | 0.483 | 0.082 | 0.219 | 0.206 | 0.694 | 0.1892 | 0.00 | 1.00 |
| duffing_r4 | reuse3 | 200/0 | 0.483 | 0.020 | 0.046 | 0.132 | 0.821 | 0.1762 | 1.31 | 2.31 |
| duffing_r4 | predict | 200/0 | 0.853 | 0.770 | 0.834 | 0.853 | 0.120 | 0.1751 | 0.00 | 0.00 |
| duffing_r4 | ekf | 200/0 | 0.911 | 0.911 | 0.911 | 0.911 | 0.000 | 0.1040 | 0.00 | 1.00 |
| duffing_r4 | ukf | 200/0 | 0.926 | 0.926 | 0.926 | 0.926 | 0.000 | 0.1039 | 0.00 | 1.00 |
| lorenz_x | single | 200/0 | 0.047 | 0.046 | 0.046 | 0.046 | 0.002 | 6.7224 | 0.00 | 1.00 |
| lorenz_x | reuse3 | 200/0 | 0.080 | 0.023 | 0.025 | 0.031 | 0.104 | 6.6854 | 1.97 | 2.97 |
| lorenz_x | predict | 0/200 | — | — | — | — | — | — | — | — |
| lorenz_x | ekf | 200/0 | 0.872 | 0.872 | 0.872 | 0.872 | 0.000 | 0.6828 | 0.00 | 1.00 |
| lorenz_x | ukf | 200/0 | 0.938 | 0.938 | 0.938 | 0.938 | 0.000 | 0.6740 | 0.00 | 1.00 |
| lorenz_x | tau_mean | 200/0 | 0.041 | 0.041 | 0.041 | 0.041 | 0.001 | 6.6631 | 0.00 | 2.97 |
| lorenz_x | tempered | 200/0 | 0.070 | 0.021 | 0.021 | 0.028 | 0.080 | 6.6196 | 1.79 | 0.70 |
| lorenz_x | replay | 200/0 | 0.041 | 0.041 | 0.041 | 0.041 | 0.001 | 6.6637 | 0.00 | 2.97 |
| lorenz_xz | single | 200/0 | 0.060 | 0.022 | 0.021 | 0.028 | 0.075 | 6.1815 | 0.00 | 1.00 |
| lorenz_xz | reuse3 | 200/0 | 0.149 | 0.008 | 0.010 | 0.028 | 0.296 | 6.3844 | 2.30 | 3.30 |
| lorenz_xz | predict | 0/200 | — | — | — | — | — | — | — | — |
| lorenz_xz | ekf | 200/0 | 0.888 | 0.888 | 0.888 | 0.888 | 0.000 | 0.4874 | 0.00 | 1.00 |
| lorenz_xz | ukf | 200/0 | 0.942 | 0.942 | 0.942 | 0.942 | 0.000 | 0.4845 | 0.00 | 1.00 |
| lorenz_x_r4 | single | 200/0 | 0.085 | 0.029 | 0.030 | 0.036 | 0.108 | 6.4689 | 0.00 | 1.00 |
| lorenz_x_r4 | reuse3 | 200/0 | 0.308 | 0.008 | 0.015 | 0.052 | 0.591 | 6.5087 | 2.26 | 3.26 |
| lorenz_x_r4 | predict | 0/200 | — | — | — | — | — | — | — | — |
| lorenz_x_r4 | ekf | 200/0 | 0.872 | 0.872 | 0.872 | 0.872 | 0.000 | 0.6828 | 0.00 | 1.00 |
| lorenz_x_r4 | ukf | 200/0 | 0.938 | 0.938 | 0.938 | 0.938 | 0.000 | 0.6740 | 0.00 | 1.00 |
| lv | single | 200/0 | 0.140 | 0.139 | 0.140 | 0.140 | 0.001 | 0.7009 | 0.00 | 1.00 |
| lv | reuse3 | 200/0 | 0.143 | 0.138 | 0.138 | 0.142 | 0.007 | 0.5236 | 1.58 | 2.58 |
| lv | predict | 200/0 | 0.919 | 0.919 | 0.919 | 0.919 | 0.000 | 0.5170 | 0.00 | 0.00 |
| lv | ekf | 200/0 | 0.909 | 0.909 | 0.909 | 0.909 | 0.000 | 0.1960 | 0.00 | 1.00 |
| lv | ukf | 200/0 | 0.910 | 0.910 | 0.910 | 0.910 | 0.000 | 0.1961 | 0.00 | 1.00 |
| lg6 | single | 200/0 | 0.293 | 0.195 | 0.239 | 0.192 | 0.372 | 0.3143 | 0.00 | 1.00 |
| lg6 | reuse3 | 200/0 | 0.268 | 0.060 | 0.063 | 0.076 | 0.610 | 0.2777 | 1.92 | 2.92 |
| lg6 | predict | 200/0 | 0.902 | 0.902 | 0.902 | 0.902 | 0.000 | 0.2753 | 0.00 | 0.00 |
| lg6 | ekf | 200/0 | 0.897 | 0.897 | 0.897 | 0.897 | 0.000 | 0.2419 | 0.00 | 1.00 |
| lg6 | ukf | 200/0 | 0.936 | 0.936 | 0.936 | 0.936 | 0.000 | 0.2418 | 0.00 | 1.00 |
| lg6 | kf | 200/0 | 0.897 | 0.897 | 0.897 | 0.897 | 0.000 | 0.2419 | 0.00 | 1.00 |

Paired single-minus-reuse drops (95% CI) and RMSE ratio reuse/single
(20k bootstrap), from `results/summary.json`:
- duffing_r3: CovA +0.027 [0.000, 0.055], CovB +0.072 [0.055, 0.090],
  clipped +0.057 [0.033, 0.080], nonPSD 0.164→0.196, RMSE ratio 0.900
  [0.784, 1.036], accepted 1.54, weight 2.54.
- duffing_r4: CovA 0.000 [−0.020, 0.020], CovB +0.062 [0.050, 0.073],
  clipped +0.075 [0.055, 0.094], nonPSD 0.694→0.821, ratio 0.932
  [0.914, 0.950].
- lorenz_x: CovA −0.033 [−0.040, −0.026] (reversal), CovB +0.023
  [0.017, 0.029], clipped +0.015 [0.009, 0.021], nonPSD 0.002→0.104,
  ratio 0.994 [0.979, 1.010].
- lorenz_xz: CovA −0.089, CovB +0.014, clipped 0.000,
  nonPSD 0.075→0.296, ratio 1.033 [1.002, 1.065].
- lorenz_x_r4: CovA −0.223, CovB +0.021, clipped −0.016,
  nonPSD 0.108→0.591, ratio 1.006 [0.983, 1.029].
- lv: CovA −0.003 [−0.017, 0.011], CovB +0.001, clipped −0.002,
  nonPSD 0.001→0.007, ratio 0.747 [0.730, 0.764]. Truth never
  non-positive (frac 0.000).
- lg6: CovA +0.025 [0.006, 0.044], CovB +0.136 [0.121, 0.151],
  clipped +0.116 [0.102, 0.130], nonPSD 0.372→0.610, ratio 0.883
  [0.875, 0.892]. Exact KF CovA 0.897 = EKF 0.897 (reference checks).

Controls: duffing_r3 tau-mean (tau=2.537) CovA 0.171/CovB 0.095,
replay 0.193/0.087, tempered 0.201/0.074 vs reuse 0.225/0.072 and
single 0.253/0.144 — equal-weight single passes sit below reuse on
CovA and above on CovB; tempered does not restore calibration.
lorenz_x tau-mean (tau=2.966) 0.041/0.041, replay 0.041/0.041,
tempered 0.070/0.021 vs reuse 0.080/0.023, single 0.047/0.046 —
reuse CovA gain is negative-NEES accounting, not weight alone.

Reading, plainly:
1. **Kill rule fires for the general CovA claim**: primary-cell CovA
   drops are duffing_r3 +2.7 pts, lorenz_x −3.3, lv −0.3, lg6 +2.5 —
   all <3 pts and half reversed. By the pre-registered rule the
   general reuse-CovA-drop claim is killed at Tier 2; do not carry it
   as a cross-system headline.
2. The reuse harm is real but convention-dependent: CovB and clipped
   drops are positive and significant in duffing (r3/r4), lorenz_x and
   lg6; nonPSD rate rises under reuse in every cell. CovA reversals
   (Lorenz, esp. r4 −22 pts) are negative-NEES inflation from
   indefinite recovered covariance, the same accounting issue as
   Tier 1, here large enough to flip the sign.
3. Single-pass SKF is already far from nominal in every Tier 2 cell
   (CovA 0.047–0.483 vs EKF/UKF 0.87–0.94; Lorenz RMSE 6.7 vs EKF
   0.68 — the recovered covariance collapses and the mean stops
   tracking). Predict-only is near nominal where it survives (lv
   0.919, lg6 0.902, duffing_r4 0.853) and blows up on all 200 seeds
   for duffing_r3 and all Lorenz cells (closure instability without
   updates). So at Tier 2 the update/recovery step, not predict,
   localises the collapse, and reuse is a second-order effect on an
   already-collapsed single pass — a floor effect that bounds any
   reuse-drop claim. LV is the exception cell: reuse is neutral on
   coverage and improves RMSE (ratio 0.747), still far below nominal.
4. r=4 does not restore calibration (duffing CovB 0.082 single,
   nonPSD 0.694; lorenz_r4 nonPSD 0.108→0.591 under reuse), so the
   indefiniteness is not a cubic-truncation artefact in these cells.
Caveat: Tier 2 generators are ours; a generator defect that passes the
one-step MC gate but distorts multi-step moments cannot be excluded,
and predict-only blowups show closure fragility. Numbers must not be
pooled with Tier 1 without tier labels.

## Files / hashes

`tier2.py` (generators+runner), `validate.py` (gates), `analyze.py`,
`results/{validation,validation_v1_lorenz_fail,base,controls,summary}.json`,
`results/table.md`, logs, `hashes.sha256` (sha256 of code, record and
result files at completion; record hash in that file predates this
section). Reproduce: `python3 validate.py && python3 tier2.py --stage
base --seeds 3000:200 --procs 2 && python3 tier2.py --stage controls
--seeds 3000:200 --procs 2 && python3 analyze.py` (checkpoint-resume;
delete results/base.json + controls.json for a clean rerun).
