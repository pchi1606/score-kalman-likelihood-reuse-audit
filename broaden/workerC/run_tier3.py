#!/usr/bin/env python3
"""Tier3 validation + eval runs (seeds 3000-3199, same truth/obs streams
via exec/audit.gen_truth_obs; Tier3 core itself imports no companion).
Validation gates (pre-stated):
 V1 LG r=2 single+reuse vs exact KF (RK4 Riccati predict): max|mu diff|
    and max|P diff| < 1e-6 over 25 steps, seed 3000 stream.
 V2 predict covariance vs Riccati: LG r=2 and r=3 predict-only P_pred
    vs RK4 Riccati, max relative Frobenius < 1e-4 (r2) / reported (r3),
    gate r3 < 0.02.
 V3 MC moments: one predict interval from exact init, nonlinear beta=.6,
    N=100000 particles Euler dt=0.001 (truth scheme): Tier3 mu/P after
    interval vs MC mean/cov; gate mean abs diff < 5 MC SE + 0.002 and
    cov relative Frobenius < 0.05. Also 25-step predict-only vs MC
    reported descriptively (closure truncation accumulates).
 V4 score/Stein roundtrip on exact Gaussian moments r=3: recovered
    deg<=2 moments vs input, max abs reported, gate < 1e-3.
If any gate fails: stop, do not run eval arms (report in json)."""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(ROOT, "..", ".."))
sys.path.insert(0, os.path.join(BASE, "exec"))
sys.path.insert(0, os.path.join(BASE, "fix2"))
sys.path.insert(0, ROOT)
import audit as A
import audit2 as A2
from tier3 import Tier3, drift, GAMMA, ALPHA, KAPPA, SIGMA, DT_PRED, DT_ODE, R_VAR
from metrics import summarize

RES = os.path.join(ROOT, 'results')

def exact_kf(obs, beta=0.0):
    """Continuous-discrete KF, RK4 Riccati predict dt=0.005, linear drift."""
    N = 2; n = 4
    F = np.zeros((n, n))
    for i in range(N): F[i, N + i] = 1.0
    for j in range(N):
        ii = N + j; F[ii, ii] = -GAMMA; F[ii, j] = -ALPHA
        if j > 0: F[ii, j - 1] += KAPPA; F[ii, j] -= KAPPA
        if j < N - 1: F[ii, j + 1] += KAPPA; F[ii, j] -= KAPPA
    Q = np.zeros((n, n)); Q[2, 2] = Q[3, 3] = SIGMA ** 2
    C = np.zeros((1, n)); C[0, 0] = 1.0
    mu = np.array([0.3, -0.2, 0.0, 0.0]); P = 0.15 ** 2 * np.eye(n)
    mus_p, Ps_p, mus, Ps = [], [], [], []
    for y in obs:
        for _ in range(int(round(DT_PRED / DT_ODE))):
            def f(mu_, P_):
                return F @ mu_, F @ P_ + P_ @ F.T + Q
            k1 = f(mu, P); k2 = f(mu + DT_ODE/2*k1[0], P + DT_ODE/2*k1[1])
            k3 = f(mu + DT_ODE/2*k2[0], P + DT_ODE/2*k2[1])
            k4 = f(mu + DT_ODE*k3[0], P + DT_ODE*k3[1])
            mu = mu + DT_ODE/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0])
            P = P + DT_ODE/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            P = (P + P.T) / 2
        mus_p.append(mu.copy()); Ps_p.append(P.copy())
        S_inn = C @ P @ C.T + R_VAR
        K = P @ C.T / S_inn[0, 0]
        mu = mu + K[:, 0] * (y[0] - (C @ mu)[0])
        P = P - np.outer(K[:, 0], C @ P)
        P = (P + P.T) / 2
        mus.append(mu.copy()); Ps.append(P.copy())
    return dict(mu=np.array(mus), P=np.array(Ps),
                mu_pred=np.array(mus_p), P_pred=np.array(Ps_p))

def mc_moments(n_steps, N=100000, seed=12345, beta=0.6):
    rng = np.random.default_rng(seed)
    mu0 = np.array([0.3, -0.2, 0.0, 0.0])
    x = mu0 + 0.15 * rng.standard_normal((N, 4))
    dt = 0.001; sub = int(round(DT_PRED / dt))
    means, covs = [], []
    for _ in range(n_steps):
        for _ in range(sub):
            q, p = x[:, :2], x[:, 2:]
            dq = p.copy()
            dp = np.empty_like(p)
            dp[:, 0] = -GAMMA*p[:, 0] - ALPHA*q[:, 0] - beta*q[:, 0]**2 + KAPPA*(q[:, 1]-q[:, 0])
            dp[:, 1] = -GAMMA*p[:, 1] - ALPHA*q[:, 1] - beta*q[:, 1]**2 + KAPPA*(q[:, 0]-q[:, 1])
            x[:, :2] += dt * dq
            x[:, 2:] += dt * dp + SIGMA*np.sqrt(dt)*rng.standard_normal((N, 2))
        means.append(x.mean(axis=0)); covs.append(np.cov(x.T))
    return np.array(means), np.array(covs), N

def validate():
    out = {}
    A.BETA = 0.6
    S = A2.get_setup(False)
    _truth, obs = A.gen_truth_obs(S, 3000, 'C0', stochastic=True)
    kf = exact_kf(obs)
    # V1 LG r2
    t3r2 = Tier3(r=2, beta=0.0)
    for arm, nr in [('single', 0), ('reuse', 3)]:
        o = t3r2.run(obs, n_refine=nr)
        out[f'V1_lg_r2_{arm}'] = dict(
            max_mu_diff=float(np.max(np.abs(o['mu'] - kf['mu']))),
            max_P_diff=float(np.max(np.abs(o['P'] - kf['P']))),
            accepted_mean=float(np.mean(o['accepted'])))
    out['V1_pass'] = bool(all(out[f'V1_lg_r2_{a}']['max_mu_diff'] < 1e-6 and
                              out[f'V1_lg_r2_{a}']['max_P_diff'] < 1e-6
                              for a in ['single', 'reuse']))
    # V2 predict cov vs Riccati (predict-only; kf pred is with updates,
    # so recompute Riccati-only by exact_kf on zero obs is wrong: do direct)
    # Riccati-only trajectory:
    ric = exact_kf_pred_only()
    for r in [2, 3]:
        o = Tier3(r=r, beta=0.0).run(obs, pred_only=True)
        rel = [np.linalg.norm(o['P_pred'][t]-ric['P_pred'][t]) /
               np.linalg.norm(ric['P_pred'][t]) for t in range(25)]
        out[f'V2_predcov_r{r}'] = dict(max_rel_fro=float(np.max(rel)),
                                       mean_rel_fro=float(np.mean(rel)),
                                       max_mu_diff=float(np.max(np.abs(o['mu_pred']-ric['mu_pred']))))
    out['V2_pass'] = bool(out['V2_predcov_r2']['max_rel_fro'] < 1e-4 and
                          out['V2_predcov_r3']['max_rel_fro'] < 0.02)
    # V4 roundtrip
    t3 = Tier3(r=3, beta=0.6)
    m_in = t3.gauss_centered_moments(t3.x0_cov)
    lam = t3.score_fit(m_in)
    m_rec, resid = t3.stein_recovery(lam)
    deg = np.array([sum(a) for a in t3.indices])
    out['V4_roundtrip'] = dict(
        max_abs_deg_le2=float(np.max(np.abs(m_rec[deg <= 2]-m_in[deg <= 2]))),
        max_abs_all=float(np.max(np.abs(m_rec-m_in))), resid=float(resid),
        lam_cubic_max=float(np.max(np.abs([lam[t3.bmap[a]] for a in t3.basis if sum(a) == 3]))))
    out['V4_pass'] = bool(out['V4_roundtrip']['max_abs_deg_le2'] < 1e-3)
    # V3 MC one interval + 25 step descriptive
    means, covs, N = mc_moments(25)
    o = t3.run(obs, pred_only=True)
    se_mean = np.sqrt(np.diag(covs[0]) / N)
    out['V3_mc_1step'] = dict(
        mean_abs_diff=np.abs(o['mu_pred'][0]-means[0]).tolist(),
        mc_se_mean=se_mean.tolist(),
        cov_rel_fro=float(np.linalg.norm(o['P_pred'][0]-covs[0])/np.linalg.norm(covs[0])),
        N=N)
    out['V3_pass'] = bool(np.all(np.abs(o['mu_pred'][0]-means[0]) < 5*se_mean+0.002)
                          and out['V3_mc_1step']['cov_rel_fro'] < 0.05)
    rel25 = [np.linalg.norm(o['P_pred'][t]-covs[t])/np.linalg.norm(covs[t])
             for t in range(25)]
    out['V3_mc_25step_descriptive'] = dict(
        cov_rel_fro_mean=float(np.mean(rel25)), cov_rel_fro_max=float(np.max(rel25)),
        cov_rel_fro_final=float(rel25[-1]),
        mean_abs_diff_final=np.abs(o['mu_pred'][-1]-means[-1]).tolist())
    out['all_pass'] = bool(out['V1_pass'] and out['V2_pass'] and
                           out['V3_pass'] and out['V4_pass'])
    return out

def exact_kf_pred_only():
    # Riccati predict with no updates: reuse exact_kf machinery by
    # monkey-free direct loop
    N, n = 2, 4
    F = np.zeros((n, n))
    for i in range(N): F[i, N+i] = 1.0
    for j in range(N):
        ii = N+j; F[ii, ii] = -GAMMA; F[ii, j] = -ALPHA
        if j > 0: F[ii, j-1] += KAPPA; F[ii, j] -= KAPPA
        if j < N-1: F[ii, j+1] += KAPPA; F[ii, j] -= KAPPA
    Q = np.zeros((n, n)); Q[2, 2] = Q[3, 3] = SIGMA**2
    mu = np.array([0.3, -0.2, 0.0, 0.0]); P = 0.15**2*np.eye(n)
    mus, Ps = [], []
    for _ in range(25):
        for _ in range(int(round(DT_PRED/DT_ODE))):
            def f(mu_, P_): return F@mu_, F@P_+P_@F.T+Q
            k1 = f(mu, P); k2 = f(mu+DT_ODE/2*k1[0], P+DT_ODE/2*k1[1])
            k3 = f(mu+DT_ODE/2*k2[0], P+DT_ODE/2*k2[1])
            k4 = f(mu+DT_ODE*k3[0], P+DT_ODE*k3[1])
            mu = mu+DT_ODE/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0])
            P = P+DT_ODE/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]); P = (P+P.T)/2
        mus.append(mu.copy()); Ps.append(P.copy())
    return dict(mu_pred=np.array(mus), P_pred=np.array(Ps))

_T3 = None
def run_one(task):
    seed, arm = task
    global _T3
    A.BETA = 0.6
    S = A2.get_setup(False)
    truth, obs = A.gen_truth_obs(S, seed, 'C0', stochastic=True)
    if _T3 is None:
        _T3 = Tier3(r=3, beta=0.6)
    t0 = time.time()
    try:
        if arm == 'single': o = _T3.run(obs, n_refine=0)
        elif arm == 'reuse': o = _T3.run(obs, n_refine=3)
        elif arm == 'pred': o = _T3.run(obs, pred_only=True)
        else: raise ValueError(arm)
        return dict(seed=seed, arm=arm, ok=True, wall_s=time.time()-t0,
                    truth=truth[1:], mu=o['mu'], P=o['P'],
                    mu_pred=o['mu_pred'], P_pred=o['P_pred'],
                    accepted=o['accepted'], weight=o['weight'])
    except Exception as e:
        return dict(seed=seed, arm=arm, ok=False, wall_s=time.time()-t0,
                    error=f"{type(e).__name__}: {e}", truth=truth[1:])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate-only', action='store_true')
    ap.add_argument('--procs', type=int, default=2)
    args = ap.parse_args()
    assert args.procs <= 2
    os.makedirs(RES, exist_ok=True)
    val = validate()
    json.dump(val, open(os.path.join(RES, 'tier3_validation.json'), 'w'), indent=1)
    print(json.dumps(val, indent=1))
    if not val['all_pass']:
        print('VALIDATION FAILED: Tier3 eval arms NOT run')
        return
    if args.validate_only:
        return
    from multiprocessing import Pool
    for arm in ['single', 'reuse', 'pred']:
        path = os.path.join(RES, f'tier3_eval_{arm}.npz')
        if os.path.exists(path):
            print('skip', path); continue
        tasks = [(s, arm) for s in range(3000, 3200)]
        t0 = time.time(); res = []
        with Pool(args.procs) as pool:
            for r in pool.imap_unordered(run_one, tasks):
                res.append(r)
        res.sort(key=lambda r: r['seed'])
        ok = [r for r in res if r['ok']]
        fail = [dict(seed=r['seed'], error=r['error']) for r in res if not r['ok']]
        np.savez_compressed(path, seeds=np.array([r['seed'] for r in ok]),
                            truth=np.array([r['truth'] for r in ok]),
                            mu=np.array([r['mu'] for r in ok]),
                            P=np.array([r['P'] for r in ok]),
                            mu_pred=np.array([r['mu_pred'] for r in ok]),
                            P_pred=np.array([r['P_pred'] for r in ok]),
                            accepted=np.array([r['accepted'] for r in ok]),
                            weight=np.array([r['weight'] for r in ok]),
                            failures=json.dumps(fail),
                            wall_s=np.array([r['wall_s'] for r in ok]))
        print(f"tier3 {arm}: ok={len(ok)}/200 fail={len(fail)} wall={time.time()-t0:.0f}s "
              f"mean_arm_s={np.mean([r['wall_s'] for r in ok]):.2f}", flush=True)

if __name__ == '__main__':
    main()
