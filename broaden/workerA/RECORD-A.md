# Worker A RECORD — Tier1 dimension/obs + r=4 order + n=4 robustness grid

Date 2026-12-13. Nothing sent. Design/prereg: PREREG.md. Code: broaden.py, analyze.py. Per-seed results: results/<cell>.json; aggregate: results/summary.json. Companion as released (shipped predict entry retained). Fresh seeds 3000-3199 unless stated. Exact init n>=6; MC init n=4 (incl r=4). Tau matched per cell from measured mean accepted reuse passes, same seeds (in-sample).

## Validation n=4 (seeds 1000-1199, MC init)
single CovA 0.370 (v17 .370), reuse CovA 0.208 (v17 .208); CovB 0.110/0.034 (.110/.034); PSDonly 0.202/0.046 (.202/.046); clip 0.151/0.042 (.151/.042); nonPSD 0.508/0.351 (.508/.351); RMSE ratio 0.984 (.984); accepted 0.813; blowups 0/0 of 200.

## Solver optimization equivalence (PREREG amendments)
Shipped dense QR/SVD path projected n8_q1q3 at 38.0 core-h (slow pilot retained in results/pilot_slow/). Fast path: column-equilibrated normal-equations Cholesky for Stein closure/recovery LS systems with iterative refinement and fallback to companion path on cond guard; vectorized compensated residual. Per-call recovery sol diff <=6e-15 (n4) and <=4e-9 (captured n8); predict trajectories exact; per-seed single/reuse CovA is fp-sensitive (1e-14 perturbation shifts 20-seed CovA mean .016), so equivalence judged in aggregate on n4 200 seeds:
- shipped: single CovA 0.3704, reuse CovA 0.2078, CovB 0.1102/0.0340, nonPSD 0.5078/0.3514, RMSE ratio 0.9840, accepted 0.8134
- fast: single CovA 0.3718, reuse CovA 0.2016, CovB 0.1106/0.0334, nonPSD 0.5056/0.3560, RMSE ratio 0.9815, accepted 0.8108
Adoption rule |CovA diff|<=.02, |ratio diff|<=.01: PASS. All broadening cells use fast path uniformly; validation headline above is shipped path. Fallback counts per arm in summary.json.

## Timing pilot (5 seeds 3000-3004, per-seed mean s; gate >8 core-h/cell)
- n6_q1q3: single 1.24, reuse 3.06, predict 0.76, ekf 0.05, ukf 0.31; projected 0.61 core-h for full arms ['single', 'reuse', 'predict', 'ekf', 'ukf', 'tau', 'tempered', 'replay']
- n8_q1q3: single 8.27, reuse 23.17, predict 2.54, ekf 0.07, ukf 0.45; projected 4.12 core-h for full arms ['single', 'reuse', 'predict', 'ekf', 'ukf', 'tau', 'tempered', 'replay']
- r4_n4: single 1.22, reuse 8.22, predict 1.01; projected 0.65 core-h for full arms ['single', 'reuse', 'predict', 'tau']
- grid_horizon100: single 3.02, reuse 4.29, ekf 0.31; projected 0.42 core-h for full arms ['single', 'reuse', 'ekf']

## All cells (90% coverage; PSDonly per-seed mean, pooled in summary.json)

| Cell | Arm | n_ok/n | Blow | CovA | CovB | PSDonly | Clip | NonPSD | RMSE | Acc | Wt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| valid_n4 | single | 200/200 | 0 | 0.370 | 0.110 | 0.202 | 0.151 | 0.508 | 0.3167 | 0.000 | 1.000 |
| valid_n4 | reuse | 200/200 | 0 | 0.208 | 0.034 | 0.046 | 0.042 | 0.351 | 0.3117 | 0.813 | 1.813 |
| n6_q1 | single | 199/200 | 1 | 0.452 | 0.085 | 0.344 | 0.090 | 0.775 | 0.3158 | 0.000 | 1.000 |
| n6_q1 | reuse | 198/200 | 2 | 0.236 | 0.024 | 0.038 | 0.026 | 0.552 | 0.3127 | 1.007 | 2.007 |
| n6_q1 | predict | 200/200 | 0 | 0.787 | 0.787 | 0.787 | 0.787 | 0.000 | 0.3119 | 0.000 | 0.000 |
| n6_q1 | ekf | 200/200 | 0 | 0.888 | 0.888 | 0.888 | 0.888 | 0.000 | 0.2800 | 0.000 | 1.000 |
| n6_q1 | ukf | 200/200 | 0 | 0.909 | 0.909 | 0.909 | 0.909 | 0.000 | 0.2779 | 0.000 | 1.000 |
| n6_q1q3 | single | 200/200 | 0 | 0.448 | 0.081 | 0.348 | 0.085 | 0.764 | 0.3161 | 0.000 | 1.000 |
| n6_q1q3 | reuse | 197/200 | 3 | 0.208 | 0.014 | 0.012 | 0.014 | 0.553 | 0.3126 | 0.973 | 1.973 |
| n6_q1q3 | predict | 200/200 | 0 | 0.787 | 0.787 | 0.787 | 0.787 | 0.000 | 0.3119 | 0.000 | 0.000 |
| n6_q1q3 | ekf | 200/200 | 0 | 0.903 | 0.903 | 0.903 | 0.903 | 0.000 | 0.2408 | 0.000 | 1.000 |
| n6_q1q3 | ukf | 200/200 | 0 | 0.922 | 0.922 | 0.922 | 0.922 | 0.000 | 0.2404 | 0.000 | 1.000 |
| n6_q1q3 | tau | 200/200 | 0 | 0.417 | 0.054 | 0.250 | 0.056 | 0.775 | 0.3152 | 0.000 | 1.973 |
| n6_q1q3 | tempered | 198/200 | 2 | 0.206 | 0.025 | 0.030 | 0.027 | 0.481 | 0.3129 | 0.894 | 0.473 |
| n6_q1q3 | replay | 197/197 | 0 | 0.420 | 0.040 | 0.184 | 0.043 | 0.801 | 0.3169 | 0.000 | 1.973 |
| n8_q1 | single | 200/200 | 0 | 0.463 | 0.066 | 0.401 | 0.063 | 0.843 | 0.3307 | 0.000 | 1.000 |
| n8_q1 | reuse | 174/200 | 26 | 0.247 | 0.013 | 0.028 | 0.013 | 0.665 | 0.3295 | 1.248 | 2.248 |
| n8_q1 | predict | 200/200 | 0 | 0.701 | 0.701 | 0.701 | 0.701 | 0.000 | 0.3285 | 0.000 | 0.000 |
| n8_q1 | ekf | 200/200 | 0 | 0.891 | 0.891 | 0.891 | 0.891 | 0.000 | 0.3024 | 0.000 | 1.000 |
| n8_q1 | ukf | 200/200 | 0 | 0.910 | 0.910 | 0.910 | 0.910 | 0.000 | 0.3013 | 0.000 | 1.000 |
| n8_q1q3 | single | 200/200 | 0 | 0.457 | 0.066 | 0.415 | 0.067 | 0.834 | 0.3334 | 0.000 | 1.000 |
| n8_q1q3 | reuse | 176/200 | 24 | 0.248 | 0.013 | 0.020 | 0.014 | 0.661 | 0.3254 | 1.274 | 2.274 |
| n8_q1q3 | predict | 200/200 | 0 | 0.701 | 0.701 | 0.701 | 0.701 | 0.000 | 0.3285 | 0.000 | 0.000 |
| n8_q1q3 | ekf | 200/200 | 0 | 0.891 | 0.891 | 0.891 | 0.891 | 0.000 | 0.2754 | 0.000 | 1.000 |
| n8_q1q3 | ukf | 200/200 | 0 | 0.914 | 0.914 | 0.914 | 0.914 | 0.000 | 0.2750 | 0.000 | 1.000 |
| n8_q1q3 | tau | 200/200 | 0 | 0.439 | 0.047 | 0.291 | 0.045 | 0.843 | 0.3314 | 0.000 | 2.274 |
| n8_q1q3 | tempered | 176/200 | 24 | 0.245 | 0.025 | 0.042 | 0.026 | 0.592 | 0.3290 | 1.148 | 0.537 |
| n8_q1q3 | replay | 176/176 | 0 | 0.440 | 0.041 | 0.281 | 0.040 | 0.856 | 0.3286 | 0.000 | 2.274 |
| r4_n4 | single | 200/200 | 0 | 0.413 | 0.096 | 0.287 | 0.123 | 0.673 | 0.3359 | 0.000 | 1.000 |
| r4_n4 | reuse | 197/200 | 3 | 0.455 | 0.036 | 0.313 | 0.042 | 0.889 | 0.3046 | 2.106 | 3.106 |
| r4_n4 | predict | 200/200 | 0 | 0.847 | 0.847 | 0.847 | 0.847 | 0.000 | 0.3052 | 0.000 | 0.000 |
| r4_n4 | tau | 198/200 | 2 | 0.402 | 0.066 | 0.208 | 0.090 | 0.703 | 0.3146 | 0.000 | 3.106 |
| grid_sigma0.1 | single | 200/200 | 0 | 0.367 | 0.089 | 0.235 | 0.119 | 0.591 | 0.1402 | 0.000 | 1.000 |
| grid_sigma0.1 | reuse | 200/200 | 0 | 0.219 | 0.022 | 0.029 | 0.033 | 0.401 | 0.1319 | 0.806 | 1.806 |
| grid_sigma0.1 | ekf | 200/200 | 0 | 0.914 | 0.914 | 0.914 | 0.914 | 0.000 | 0.1159 | 0.000 | 1.000 |
| grid_sigma0.2 | single | 200/200 | 0 | 0.335 | 0.105 | 0.209 | 0.139 | 0.505 | 0.1880 | 0.000 | 1.000 |
| grid_sigma0.2 | reuse | 200/200 | 0 | 0.214 | 0.038 | 0.045 | 0.048 | 0.368 | 0.1811 | 0.807 | 1.807 |
| grid_sigma0.2 | ekf | 200/200 | 0 | 0.915 | 0.915 | 0.915 | 0.915 | 0.000 | 0.1595 | 0.000 | 1.000 |
| grid_sigma0.8 | single | 200/200 | 0 | 0.323 | 0.072 | 0.109 | 0.115 | 0.526 | 0.6379 | 0.000 | 1.000 |
| grid_sigma0.8 | reuse | 200/200 | 0 | 0.225 | 0.030 | 0.032 | 0.042 | 0.475 | 0.6330 | 0.899 | 1.899 |
| grid_sigma0.8 | ekf | 200/200 | 0 | 0.877 | 0.877 | 0.877 | 0.877 | 0.000 | 0.4898 | 0.000 | 1.000 |
| grid_R0.01 | single | 200/200 | 0 | 0.308 | 0.071 | 0.136 | 0.098 | 0.507 | 0.3080 | 0.000 | 1.000 |
| grid_R0.01 | reuse | 200/200 | 0 | 0.217 | 0.029 | 0.052 | 0.036 | 0.503 | 0.3057 | 1.005 | 2.005 |
| grid_R0.01 | ekf | 200/200 | 0 | 0.894 | 0.894 | 0.894 | 0.894 | 0.000 | 0.2385 | 0.000 | 1.000 |
| grid_R0.36 | single | 200/200 | 0 | 0.364 | 0.127 | 0.246 | 0.168 | 0.485 | 0.3084 | 0.000 | 1.000 |
| grid_R0.36 | reuse | 200/200 | 0 | 0.200 | 0.039 | 0.053 | 0.051 | 0.335 | 0.3061 | 0.764 | 1.764 |
| grid_R0.36 | ekf | 200/200 | 0 | 0.906 | 0.906 | 0.906 | 0.906 | 0.000 | 0.2770 | 0.000 | 1.000 |
| grid_beta0.3 | single | 200/200 | 0 | 0.370 | 0.109 | 0.226 | 0.150 | 0.548 | 0.3063 | 0.000 | 1.000 |
| grid_beta0.3 | reuse | 200/200 | 0 | 0.206 | 0.040 | 0.042 | 0.051 | 0.375 | 0.3002 | 0.797 | 1.797 |
| grid_beta0.3 | ekf | 200/200 | 0 | 0.907 | 0.907 | 0.907 | 0.907 | 0.000 | 0.2584 | 0.000 | 1.000 |
| grid_beta1.2 | single | 200/200 | 0 | 0.352 | 0.125 | 0.210 | 0.155 | 0.458 | 0.3760 | 0.000 | 1.000 |
| grid_beta1.2 | reuse | 200/200 | 0 | 0.208 | 0.033 | 0.044 | 0.042 | 0.369 | 0.3705 | 0.847 | 1.847 |
| grid_beta1.2 | ekf | 200/200 | 0 | 0.877 | 0.877 | 0.877 | 0.877 | 0.000 | 0.2816 | 0.000 | 1.000 |
| grid_kappa0 | single | 200/200 | 0 | 0.378 | 0.116 | 0.233 | 0.155 | 0.545 | 0.3313 | 0.000 | 1.000 |
| grid_kappa0 | reuse | 199/200 | 1 | 0.214 | 0.034 | 0.048 | 0.045 | 0.374 | 0.3247 | 0.816 | 1.816 |
| grid_kappa0 | ekf | 200/200 | 0 | 0.896 | 0.896 | 0.896 | 0.896 | 0.000 | 0.2724 | 0.000 | 1.000 |
| grid_kappa0.6 | single | 200/200 | 0 | 0.352 | 0.106 | 0.199 | 0.139 | 0.497 | 0.3041 | 0.000 | 1.000 |
| grid_kappa0.6 | reuse | 200/200 | 0 | 0.192 | 0.025 | 0.030 | 0.032 | 0.385 | 0.2974 | 0.823 | 1.823 |
| grid_kappa0.6 | ekf | 200/200 | 0 | 0.903 | 0.903 | 0.903 | 0.903 | 0.000 | 0.2535 | 0.000 | 1.000 |
| grid_horizon100 | single | 187/200 | 13 | 0.218 | 0.029 | 0.039 | 0.045 | 0.383 | 2.8706 | 0.000 | 1.000 |
| grid_horizon100 | reuse | 186/200 | 14 | 0.174 | 0.008 | 0.011 | 0.012 | 0.359 | 2.8801 | 0.683 | 1.683 |
| grid_horizon100 | ekf | 187/200 | 13 | 0.896 | 0.896 | 0.896 | 0.896 | 0.000 | 2.7585 | 0.000 | 1.000 |
| grid_obs_q1q2 | single | 200/200 | 0 | 0.318 | 0.107 | 0.203 | 0.130 | 0.422 | 0.3115 | 0.000 | 1.000 |
| grid_obs_q1q2 | reuse | 200/200 | 0 | 0.159 | 0.017 | 0.019 | 0.027 | 0.307 | 0.3064 | 0.865 | 1.865 |
| grid_obs_q1q2 | ekf | 200/200 | 0 | 0.901 | 0.901 | 0.901 | 0.901 | 0.000 | 0.2078 | 0.000 | 1.000 |
| grid_obs_q1p1 | single | 200/200 | 0 | 0.392 | 0.074 | 0.196 | 0.097 | 0.673 | 0.3445 | 0.000 | 1.000 |
| grid_obs_q1p1 | reuse | 200/200 | 0 | 0.352 | 0.017 | 0.105 | 0.028 | 0.833 | 0.3083 | 1.940 | 2.940 |
| grid_obs_q1p1 | ekf | 200/200 | 0 | 0.904 | 0.904 | 0.904 | 0.904 | 0.000 | 0.2305 | 0.000 | 1.000 |
| grid_obs_q1every2 | single | 200/200 | 0 | 0.388 | 0.216 | 0.291 | 0.257 | 0.330 | 0.3108 | 0.000 | 0.520 |
| grid_obs_q1every2 | reuse | 200/200 | 0 | 0.222 | 0.077 | 0.099 | 0.090 | 0.317 | 0.3059 | 0.575 | 1.095 |
| grid_obs_q1every2 | ekf | 200/200 | 0 | 0.907 | 0.907 | 0.907 | 0.907 | 0.000 | 0.2675 | 0.000 | 1.000 |

## Paired reuse vs single (bootstrap 95% CI, 10k seed resamples)

| Cell | n paired | CovA drop [CI] | RMSE ratio [CI] | tau |
|---|---|---|---|---|
| valid_n4 | 200 | 0.163 [0.142, 0.184] | 0.984 [0.975, 0.993] | — |
| n6_q1 | 197 | 0.215 [0.197, 0.234] | 0.988 [0.983, 0.993] | — |
| n6_q1q3 | 197 | 0.241 [0.222, 0.259] | 0.989 [0.983, 0.994] | 1.9732 |
| n8_q1 | 174 | 0.214 [0.196, 0.231] | 0.995 [0.991, 0.999] | — |
| n8_q1q3 | 176 | 0.213 [0.192, 0.233] | 0.988 [0.984, 0.993] | 2.2736 |
| r4_n4 | 197 | -0.043 [-0.062, -0.024] | 0.908 [0.772, 0.998] | 3.1060 |
| grid_sigma0.1 | 200 | 0.147 [0.125, 0.170] | 0.941 [0.926, 0.955] | — |
| grid_sigma0.2 | 200 | 0.121 [0.100, 0.144] | 0.963 [0.953, 0.974] | — |
| grid_sigma0.8 | 200 | 0.099 [0.077, 0.121] | 0.992 [0.985, 0.999] | — |
| grid_R0.01 | 200 | 0.091 [0.072, 0.109] | 0.992 [0.985, 1.000] | — |
| grid_R0.36 | 200 | 0.164 [0.143, 0.185] | 0.992 [0.984, 1.001] | — |
| grid_beta0.3 | 200 | 0.164 [0.142, 0.185] | 0.980 [0.971, 0.989] | — |
| grid_beta1.2 | 200 | 0.144 [0.124, 0.165] | 0.985 [0.978, 0.993] | — |
| grid_kappa0 | 199 | 0.164 [0.144, 0.184] | 0.978 [0.970, 0.987] | — |
| grid_kappa0.6 | 200 | 0.161 [0.138, 0.183] | 0.978 [0.970, 0.986] | — |
| grid_horizon100 | 186 | 0.044 [0.033, 0.055] | 0.999 [0.989, 1.000] | — |
| grid_obs_q1q2 | 200 | 0.159 [0.140, 0.179] | 0.984 [0.975, 0.993] | — |
| grid_obs_q1p1 | 200 | 0.040 [0.020, 0.058] | 0.895 [0.883, 0.907] | — |
| grid_obs_q1every2 | 200 | 0.166 [0.144, 0.188] | 0.984 [0.979, 0.990] | — |

Horizon100 steps1-25 slice: single CovA25 0.364 CovB25 0.114 PSDonly25 0.224 clip25 0.151 nonPSD25 0.510 RMSE25 0.3069; reuse CovA25 0.195 CovB25 0.032 PSDonly25 0.044 clip25 0.040 nonPSD25 0.361 RMSE25 0.3009; ekf CovA25 0.907 CovB25 0.907 PSDonly25 0.907 clip25 0.907 nonPSD25 0.000 RMSE25 0.2574.

## Kill rule (Tier1 primary ['n6_q1', 'n6_q1q3', 'n8_q1', 'n8_q1q3'])
CovA drops: {'n6_q1': 0.21522842639593906, 'n6_q1q3': 0.2408121827411168, 'n8_q1': 0.21379310344827596, 'n8_q1q3': 0.21272727272727274}; cells drop<3pts/reverse: []; general-claim killed (>=half, all 4 cells complete): False.
Order r=4: {'single_covB': 0.0958, 'single_nonpsd': 0.6731999999999999, 'reuse_covB': 0.03593908629441624, 'covA_drop': -0.04304568527918784} (cubic-specific reframe if CovB>=.85, nonPSD<.05, reuse-neutral).

## Hashes (sha256)
- PREREG.md c88b9fe814e6ec39ba38b4603371a6870d8ef9d109618ca6442ff12dcb497db3
- broaden.py c469aad1f8716bb6d593d26fe94954391133f651fe591815e826faaeac572b82
- analyze.py 70fbc53659e158588636d90cdf530c25b301512f0e96eeadb7a8bb9bcdfa0712
- results/summary.json a33b27f6f51427935071575ef17cf4a7e20f8cb477f9f8f36379422924b1025e
- results/valid_n4.json f60eb084a04cbf56905a5a0bee67051e7d6fe3478746be9ce9b4123c53f71740
- results/n6_q1.json e31f32ef5bb7718a97f94054bcdfbb59ba871508b5a862e3c42f3edeaf278432
- results/n6_q1q3.json 877ed98db5e7c6196ef97e08209a15315c95a1e4afa4cebffc77aacbe5ffdfac
- results/n8_q1.json 6bead8e86a4693df3f90b13133bf75b9eb2028f069dc2626098937887b25f0b4
- results/n8_q1q3.json 577afe459986af3d8cd78bedc6b94202b65722a89c528c29038be240222ae15f
- results/r4_n4.json 074ba3ac7b2f8c4ff0e99329bafb641b4bbf474a1a7a50df93a5f1c10c8920c8
- results/grid_sigma0.1.json 10fbc22c69b8d59deef6a7eb64b2933b0a5669169c3dd4986446b636015e89d9
- results/grid_sigma0.2.json 2f82d9dd4dcd6b92b949724f8edb387af960bc4e5de5ba65a13ebb57d262c538
- results/grid_sigma0.8.json 0e7464a5a1e1580ea53857f3f592a6adcfe7a553d5883d923386d4126f7e7787
- results/grid_R0.01.json 3f62ce9c8176a7f83354cfd08334c0d847d7e83b7e96cf024ee56a6e9dbf29fa
- results/grid_R0.36.json 39683322058510d24182ecfdc4cb91dad6971eb6f16177fa945e1098a735d886
- results/grid_beta0.3.json e829360a7b919eebd37a640477178d30c1476b07512c4379475f09a7d0841e09
- results/grid_beta1.2.json 6d71b44393a6a46ed54bd891f8782215b0d21ff02eec9722ba7567b74e2f6cb4
- results/grid_kappa0.json 024bfb357cc8797a7e7637442decfd70369d86cf80e321a632e13c079bc0f471
- results/grid_kappa0.6.json d59b5e73c77a736d2d658c7db2791c77358337ed4e9c0cddb2c76ad05401817c
- results/grid_horizon100.json aed485ccc51e40053033135160cfc98ece519715872d4c2bed94a246f2c37b5f
- results/grid_obs_q1q2.json 6449e84afeffc2a6700c7a3bee6355f2ba0be96415e5e50703d9917b6d478c95
- results/grid_obs_q1p1.json 1c90d448d62dd09a918046e1d3fbc3c943c5d65e98f9bef6b0ba92a845d6989e
- results/grid_obs_q1every2.json ef6a6d09a7bf53989962c4181e1b82623ebdd3e8a53b11e441005cba40f60bec
