# Worker A Tier1+order+grid preregistration (written before any broadening run)
Date 2026-12-13. Nothing sent. Source plan: plan-review-2026-12-13/workerA-broaden.md
sections 4,4.1,4.3,4.4,6; PLAN-V2. Code base exec/audit.py, fix2/audit2.py,
audit3.py (PSDonly/clip), audit4.py (replay), companion g0/companion as released
(shipped predict coupling entry retained; no correction arm in Worker A scope).

Common: gamma .3 alpha 1, dt_pred .15 dt_ode .005, prior mean q=[.3,-.2,.1,-.3][:Nosc]
p=0, cov .15^2 I, truth stochastic Euler dt .001, streams seed*100003+11/22/33
(x0/proc/meas) paired across arms within cell. Arms single=(1,), reuse3=(1,1,1,1)
residual-acceptance as released, accepted logged. Metrics 90%: CovA (neg NEES
covered), CovB (not), PSDonly (min eig>=0 steps, per-seed mean + pooled),
clipped (eig clip pseudoinverse), nonPSD frac, RMSE (mean step RMSE), accepted,
weight, blowups (exception/nonfinite per seed-arm, counted, metrics over completed).
RMSE ratio reuse/single = ratio of arm means, paired seed bootstrap 95% CI (10k);
CovA drop paired bootstrap CI. Procs<=2, OMP threads 1.

Validation FIRST: n=4 r=3 obs q1 MC init (2M rng999, cached exec mc_init_n4),
seeds 1000-1199 single+reuse; must approx reproduce v17 CovA .370/.208
(also per-seed vs stored full3_c0). Failure stops broadening (plan 6.7).

Fresh seeds 3000-3199 (200) all new cells. Tier1 r=3 sigma.4 R.09 beta.6 kappa.3
25 steps, EXACT Gaussian init at n>=6 (plan 4.1; state change vs n=4 MC):
n6 obs q1; n6 obs q1,q3; n8 obs q1; n8 obs q1,q3.
Arms single,reuse3,predict-only,EKF,UKF. Controls at n6 q1q3 + n8 q1q3:
tau-mean single tau=1+mean accepted reuse passes measured in that cell
(same evaluation seeds; in-sample mean matching, stated), tempered reuse
(.25,.25,.25,.25), replay single with per-step tau=realised reuse weight
same seed/step. No tempered equal-mean arm in Worker A task spec.
Order: r=4 n=4 obs q1 MC init (2M rng999, K=6 moments), arms
single,reuse3,predict-only,tau-mean (tau from r4 reuse accepted).
Grid n=4 r=3 MC init, one-factor, single+reuse+EKF, 200 seeds:
sigma .1/.2/.8; R var .01/.36 matched truth+filter; beta .3/1.2; kappa 0/.6;
horizon 100 (also steps1-25 slice); obs q1+q2; obs q1+p1; obs q1 every 2nd
step (update steps 0,2,4..; skipped steps predict-scored, obs noise still drawn).
All other params primary values; matched truth/filter unless stated.

Timing pilot FIRST (after validation): 5 seeds 3000-3004 single/reuse/predict/
EKF/UKF for n6_q1q3, n8_q1q3, r4_n4; single/reuse horizon100 grid cell.
Project cell core-h = 200 x sum arm per-seed means (tau/replay proxied by
single, tempered by reuse). Cell projected >8 core-h cut to pilot reporting
only, decision recorded before full run of that cell; no other seed reduction.
Pilot seed results checkpoint-reused in full cells (subset of 3000-3199).

Kill: reuse CovA drop <3 pts or reverse in >=half of Tier1 primary cells
(n6q1,n6q1q3,n8q1,n8q1q3) kills general reuse claim (Tier1 scope; Tier2
cells are other workers). Order: r4 CovB>=.85 and nonPSD<5% and reuse-neutral
=> cubic-specific reframe. >5% blowups in a cell reported as result.

AMENDMENT 2026-12-13 (after timing pilot, before any full new cell):
Pilot projections: n6_q1q3 3.63, n8_q1q3 38.01, r4_n4 2.68,
grid_horizon100 0.80 core-h. n8 exceeds 8 core-h gate under shipped
solver implementation. Profile n8 predict: 27.0/32.8s in dense QR
(1168x432, once/step) inside build_stein_factorization; recovery
dense SVD lstsq 1320x494 per pass; compensated-residual Python loop.
Before cutting n8, exact-algebra solver optimization adopted subject
to equivalence validation: (i) Stein closure LS via normal-equations
Cholesky (same LS system; fallback to companion QR/lstsq path on
Cholesky failure or cond guard), (ii) recovery LS same with fallback
to companion stein_recovery_precomp, (iii) compensated residual
vectorized over rows (elementwise identical operations/order over
columns). No model, acceptance, threshold, or rcond change.
Equivalence must show CovA identical and RMSE diff <1e-9 on n4 subset
vs stored v17, n6 pilot seeds, n8 pilot seeds vs slow-path pilot;
then pilot rerun for timing gate. If equivalence fails, optimization
rejected and n8 cut to pilot per gate. Slow pilot copies retained.
Amendment correction: plain normal equations FAILED equivalence
(recovery lam magnitudes to 1e6, cond ~1e9; CovA diff to .36).
Column-equilibrated normal equations + iterative refinement:
sol diff <=4e-9 vs gelsd on captured n8 systems. Revalidate all.
Amendment 2: per-call fast recovery diff <=6e-15 (n4) / <=4e-9 (n8
captured), predict trajectories exact, yet single/reuse CovA per-seed
diffs large: trajectory fp-sensitivity (1e-14 m_post perturbation
shifts 20-seed CovA mean by .016). Per-seed equivalence unattainable
for any solver change. Aggregate equivalence test instead: fast
solver n4 seeds1000-1199 single+reuse vs shipped .370/.208; adopt
fast uniformly for broadening cells iff |CovA diff|<=.02 both arms
and RMSE-ratio diff<=.01; else reject optimization, n8 cut to pilot.
Validation headline remains shipped-path run.
