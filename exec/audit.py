#!/usr/bin/env python3
"""Score Kalman likelihood-reuse calibration audit (PLAN-V2 execution).

Refactors companion driver (MIT, g0/companion) into parameterized arms.
Deviations from companion driver, all recorded:
 - initial moments: driver default 2M-sample MC moments (rng 999, fixed
   across seeds/arms), cached; refactor validated bit-exact vs G0.
   Exact Gaussian init changes RMSE drastically (sensitivity, see report).
 - truth stochastic (plan) except validate mode (deterministic, as G0).
 - covariance extracted from recovered second moments (proper centering:
   E[zz^T]-s s^T posterior; raw variant also stored).
 - reuse acceptance logged by replicating iterative_refine_update logic
   with identical calls/thresholds (resid_new < resid).
 - EnKF ensemble 200 (plan) vs companion 500.
Arms: skf0 skf1 skf2 skf3 (n_refine), tau2 tau4 (lam_lik scaled, single),
ekf ukf enkf iekf.
Conditions: C0 matched R; C1 filter R/4; C2 filter R*4; C3 outliers
(5% obs noise replaced by N(0,25R_true)), filter R matched.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
from scipy import sparse
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.abspath(__file__))
COMP = os.path.join(ROOT, "..", "g0", "companion")
sys.path.insert(0, os.path.abspath(COMP))

from experiments.coupled_oscillators import (
    build_linear_matrix, build_quadratic_map, enum_multi_indices,
    precompute_stein_structure, recenter_posterior)
from skf.numerics import (
    precompute_score_matching_structure, score_match_precomp,
    precompute_stein_recovery_structure, build_stein_factorization,
    stein_closure_precomp, stein_recovery_precomp, _gaussian_recovery,
    raw_to_centered as raw_to_centered_shared, gaussian_raw_moments_diag,
    unit_vec)
from skf.baselines import EKF, UKF, EnKF

GAMMA, ALPHA, BETA, KAPPA, SIGMA = 0.3, 1.0, 0.6, 0.3, 0.4
DT_PRED, DT_ODE, N_MEAS, R_TRUE_VAR = 0.15, 0.005, 25, 0.3**2
INIT_Q = [0.3, -0.2, 0.1, -0.3, 0.15, 0.25, -0.1, 0.2]

def setup(N_osc):
    n = 2 * N_osc; r = 3; K = 2 * r - 2
    x0_mean = np.zeros(n); x0_mean[:N_osc] = INIT_Q[:N_osc]
    x0_cov = 0.15**2 * np.eye(n)
    obs_idx = list(range(0, N_osc, 2))
    C = np.zeros((len(obs_idx), n))
    for k, i in enumerate(obs_idx): C[k, i] = 1.0
    sm_basis = enum_multi_indices(n, r)
    indices = enum_multi_indices(n, K)
    idx_map = {a: i for i, a in enumerate(indices)}
    score_pre = precompute_score_matching_structure(sm_basis, idx_map, n)
    quad_map = build_quadratic_map(N_osc, BETA, indices, idx_map, n, K)
    unc_targets = sorted({t for _, t, _, typ in quad_map if typ == 'unclosed'})
    stein_pre = precompute_stein_structure(indices, idx_map, n, K, sm_basis,
                                           unclosed_list=unc_targets)
    rec_pre = precompute_stein_recovery_structure(sm_basis, n, K, indices=indices)
    unc_rhs = np.array([a for a, _, _, typ in quad_map if typ == 'unclosed'], dtype=np.intp)
    unc_unk = np.array([stein_pre['unk_map'][t] for _, t, _, typ in quad_map
                        if typ == 'unclosed'], dtype=np.intp)
    unc_cf = np.array([c for _, _, c, typ in quad_map if typ == 'unclosed'])
    kq = [(a, idx_map[t], c) for a, t, c, typ in quad_map
          if typ == 'known' and t in idx_map]
    cache = os.path.join(ROOT, 'results', f'mc_init_n{n}.npz')
    if os.path.exists(cache):
        m_raw0 = np.load(cache)['m_raw']
    else:
        rng_init = np.random.default_rng(999)
        samples = rng_init.multivariate_normal(x0_mean, x0_cov, 2_000_000)
        m_raw0 = np.zeros(len(indices))
        for ii, alpha in enumerate(indices):
            val = np.ones(len(samples))
            for d in range(n):
                if alpha[d] > 0: val *= samples[:, d]**alpha[d]
            m_raw0[ii] = np.mean(val)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, m_raw=m_raw0)
    return dict(N_osc=N_osc, n=n, r=r, K=K, x0_mean=x0_mean, x0_cov=x0_cov,
                obs_idx=obs_idx, C=C, sm_basis=sm_basis, indices=indices,
                idx_map=idx_map, score_pre=score_pre, stein_pre=stein_pre,
                rec_pre=rec_pre, unc_rhs=unc_rhs, unc_unk=unc_unk,
                unc_cf=unc_cf, kq=kq, m_raw0=m_raw0,
                basis_map={a: i for i, a in enumerate(sm_basis)})

def drift(x, N_osc):
    d = np.zeros_like(x); q, p = x[:N_osc], x[N_osc:]
    d[:N_osc] = p
    for j in range(N_osc):
        d[N_osc+j] = -GAMMA*p[j] - ALPHA*q[j] - BETA*q[j]**2
        if j > 0: d[N_osc+j] += KAPPA*(q[j-1]-q[j])
        if j < N_osc-1: d[N_osc+j] += KAPPA*(q[j+1]-q[j])
    return d

def jac(x, N_osc):
    n = 2*N_osc; J = np.zeros((n, n))
    for i in range(N_osc): J[i, N_osc+i] = 1.0
    for j in range(N_osc):
        ii = N_osc+j; J[ii, ii] = -GAMMA; J[ii, j] = -ALPHA - 2*BETA*x[j]
        if j > 0: J[ii, j-1] += KAPPA; J[ii, j] -= KAPPA
        if j < N_osc-1: J[ii, j+1] += KAPPA; J[ii, j] -= KAPPA
    return J

def gen_truth_obs(S, seed, cond, stochastic=True):
    """Paired stream per (seed,cond-class). C0/C1/C2 share y; C3 own y."""
    N_osc, n, C = S['N_osc'], S['n'], S['C']
    rng_x0 = np.random.default_rng(seed * 100003 + 11)
    rng_proc = np.random.default_rng(seed * 100003 + 22)
    rng_meas = np.random.default_rng(seed * 100003 + 33)
    if stochastic:
        x = rng_x0.multivariate_normal(S['x0_mean'], S['x0_cov'])
    else:
        x = S['x0_mean'].copy()
    traj = [x.copy()]; obs = []
    dt_t = 0.001; sub = int(round(DT_PRED / dt_t))
    for step in range(N_MEAS):
        for _ in range(sub if stochastic else int(DT_PRED/DT_ODE)):
            dt = dt_t if stochastic else DT_ODE
            x = x + dt * drift(x, N_osc)
            if stochastic:
                x[N_osc:] += SIGMA * np.sqrt(dt) * rng_proc.standard_normal(N_osc)
        traj.append(x.copy())
        y = C @ x + rng_meas.normal(0, np.sqrt(R_TRUE_VAR), len(S['obs_idx']))
        if cond == 'C3':
            rng_out = np.random.default_rng(seed * 100003 + 44 + step)
            mask = rng_out.random(len(y)) < 0.05
            if mask.any():
                y = y.copy()
                y[mask] = (C @ x)[mask] + rng_out.normal(
                    0, np.sqrt(25*R_TRUE_VAR), mask.sum())
        obs.append(y)
    return np.array(traj), obs

def cov_from_moments(m_z, S):
    n, idx = S['n'], S['idx_map']
    m1 = np.array([m_z[idx[unit_vec(n, d)]] for d in range(n)])
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = [0]*n; a[i] += 1; a[j] += 1
            P[i, j] = m_z[idx[tuple(a)]]
    return m1, P - np.outer(m1, m1), P

def run_skf(S, obs, R_filt_var, n_refine=0, tau=1.0):
    N_osc, n, C = S['N_osc'], S['n'], S['C']
    indices, idx_map = S['indices'], S['idx_map']
    m_raw = S['m_raw0']
    mu = np.array([m_raw[idx_map[unit_vec(n, d)]] for d in range(n)])
    m_z = raw_to_centered_shared(m_raw, indices, idx_map, n, mu)
    lam, *_ = score_match_precomp(m_z, S['score_pre'])
    R_inv = np.eye(len(S['obs_idx'])) / R_filt_var
    mus_p, Ps_p, mus, Ps, Ps_raw, accepted = [], [], [], [], [], []
    for step in range(N_MEAS):
        y = obs[step]
        L = build_linear_matrix(N_osc, GAMMA, ALPHA, BETA, KAPPA, SIGMA,
                                mu, indices, idx_map, n)
        if S['kq']:
            L = L + sparse.csr_matrix(
                ([c for _, _, c in S['kq']],
                 ([a for a, _, _ in S['kq']], [b for _, b, _ in S['kq']])),
                shape=(len(indices), len(indices)))
        fact = build_stein_factorization(S['stein_pre'], lam, dense_threshold=1500)
        for _ in range(int(DT_PRED/DT_ODE)):
            sol = stein_closure_precomp(m_z, S['stein_pre'], fact)
            dm = L.dot(m_z)
            np.add.at(dm, S['unc_rhs'], S['unc_cf'] * sol[S['unc_unk']])
            m_z = m_z + DT_ODE * dm
            mu = mu + DT_ODE * drift(mu, N_osc)
        lam, *_ = score_match_precomp(m_z, S['score_pre'])
        m1p, Pp, _ = cov_from_moments(m_z, S)
        mus_p.append(mu.copy()); Ps_p.append(Pp)
        y_z = y - C @ mu
        Q_z = C.T @ R_inv @ C; eta = C.T @ R_inv @ y_z
        lam_lik = np.zeros(len(S['sm_basis']))
        bm = S['basis_map']
        for i in range(n):
            ei = unit_vec(n, i)
            if ei in bm: lam_lik[bm[ei]] = -eta[i]
            eii = unit_vec(n, i, 2)
            if eii in bm: lam_lik[bm[eii]] = Q_z[i, i] / 2
            for j2 in range(i+1, n):
                eij = [0]*n; eij[i] = 1; eij[j2] = 1; eij = tuple(eij)
                if eij in bm: lam_lik[bm[eij]] = Q_z[i, j2]
        lam_lik = lam_lik * tau
        # replicate iterative_refine_update with acceptance logging
        lam_post = lam + lam_lik
        gauss = _gaussian_recovery(lam_post, S['score_pre']["basis"],
                                   S['rec_pre']["indices"], n)
        acc = 0
        if gauss is not None:
            m_post, resid = gauss
        else:
            m_post, _, _, _, resid = stein_recovery_precomp(
                lam_post, S['rec_pre'], dense_threshold=1000,
                atol=1e-8, btol=1e-8)
            for _ in range(n_refine):
                lam_refit, *_ = score_match_precomp(m_post, S['score_pre'])
                if not np.all(np.isfinite(lam_refit)): break
                m_new, _, _, _, resid_new = stein_recovery_precomp(
                    lam_refit + lam_lik, S['rec_pre'], dense_threshold=1000,
                    atol=1e-8, btol=1e-8)
                if resid_new < resid and np.all(np.isfinite(m_new)):
                    m_post, resid, acc = m_new, resid_new, acc + 1
                else:
                    break
        accepted.append(acc)
        shift = np.array([m_post[idx_map[unit_vec(n, d)]] for d in range(n)])
        mu = mu + shift
        m_z = recenter_posterior(m_post, indices, idx_map, shift, S['r'])
        # proper cov: second moments of m_post minus shift outer
        _, Ppost, Praw = cov_from_moments(m_post, S)
        mus.append(mu.copy()); Ps.append(Ppost); Ps_raw.append(Praw)
        lam, *_ = score_match_precomp(m_z, S['score_pre'])
        if not np.all(np.isfinite(m_z)):
            raise RuntimeError(f"SKF blowup step {step}")
    return dict(mu_pred=np.array(mus_p), P_pred=np.array(Ps_p),
                mu=np.array(mus), P=np.array(Ps), P_raw=np.array(Ps_raw),
                accepted=np.array(accepted))

def run_baseline(S, obs, R_filt_var, kind, seed):
    N_osc, n, C = S['N_osc'], S['n'], S['C']
    Q_c = np.zeros((n, n))
    for i in range(N_osc): Q_c[N_osc+i, N_osc+i] = SIGMA**2
    R = R_filt_var * np.eye(len(S['obs_idx']))
    f = lambda x: drift(x, N_osc); h = lambda x: C @ x
    if kind == 'ekf' or kind == 'iekf':
        filt = EKF(f, h, Q_c, R, S['x0_mean'], S['x0_cov'],
                   F_jac=lambda x: jac(x, N_osc), H_jac=lambda x: C)
    elif kind == 'ukf':
        filt = UKF(f, h, Q_c, R, S['x0_mean'], S['x0_cov'],
                   kappa=max(0.0, 3.0 - n))
    elif kind == 'enkf':
        filt = EnKF(f, h, Q_c, R, S['x0_mean'], S['x0_cov'], N_ens=200,
                    rng=np.random.default_rng(seed * 100003 + 77))
    mus_p, Ps_p, mus, Ps = [], [], [], []
    for y in obs:
        filt.predict(DT_PRED, DT_ODE)
        mus_p.append(filt.x.copy()); Ps_p.append(filt.P.copy())
        if kind == 'iekf':
            # iterated EKF update (Gauss-Newton); H linear => equals EKF
            x_pred, P_pred = filt.x.copy(), filt.P.copy()
            x_it = x_pred.copy()
            for _ in range(20):
                Hm = C; S_inn = Hm @ P_pred @ Hm.T + R
                K = P_pred @ Hm.T @ np.linalg.inv(S_inn)
                x_new = x_pred + K @ (y - h(x_it) - Hm @ (x_pred - x_it))
                if np.linalg.norm(x_new - x_it) < 1e-12:
                    x_it = x_new; break
                x_it = x_new
            filt.x = x_it
            IKH = np.eye(n) - K @ C
            filt.P = IKH @ P_pred @ IKH.T + K @ R @ K.T
        else:
            filt.update(y)
        mus.append(filt.x.copy()); Ps.append(filt.P.copy())
    return dict(mu_pred=np.array(mus_p), P_pred=np.array(Ps_p),
                mu=np.array(mus), P=np.array(Ps),
                P_raw=np.array(Ps), accepted=np.zeros(N_MEAS, dtype=int))

ARMS = {'skf0': ('skf', 0, 1.0), 'skf1': ('skf', 1, 1.0),
        'skf2': ('skf', 2, 1.0), 'skf3': ('skf', 3, 1.0),
        'tau2': ('skf', 0, 2.0), 'tau4': ('skf', 0, 4.0),
        'ekf': ('ekf',), 'ukf': ('ukf',), 'enkf': ('enkf',), 'iekf': ('iekf',)}
R_SCALE = {'C0': 1.0, 'C1': 0.25, 'C2': 4.0, 'C3': 1.0}

def metrics(S, truth, obs, out, R_filt_var):
    n, C = S['n'], S['C']; m_obs = len(S['obs_idx'])
    err = truth[1:] - out['mu']                     # (T,n)
    rmse_step = np.sqrt(np.mean(err**2, axis=1))
    nees, cov90, cov95, psd_fail = [], [], [], 0
    for t in range(N_MEAS):
        P = (out['P'][t] + out['P'][t].T) / 2
        try:
            v = float(err[t] @ np.linalg.solve(P, err[t]))
            if not np.isfinite(v): raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            v = np.nan; psd_fail += 1
        nees.append(v)
        cov90.append(v <= chi2.ppf(0.90, n)); cov95.append(v <= chi2.ppf(0.95, n))
    nis, innov = [], []
    for t in range(N_MEAS):
        nu = obs[t] - C @ out['mu_pred'][t]
        S_inn = C @ out['P_pred'][t] @ C.T + R_filt_var*np.eye(m_obs)
        nis.append(float(nu @ np.linalg.solve(S_inn, nu)))
        innov.append(nu)
    innov = np.array(innov)
    if m_obs == 1:
        a = innov[:, 0] - innov[:, 0].mean()
        lag1 = float(np.sum(a[1:]*a[:-1]) / np.sum(a*a)) if np.sum(a*a) > 0 else np.nan
    else:
        lag1s = []
        for k in range(m_obs):
            a = innov[:, k] - innov[:, k].mean()
            lag1s.append(np.sum(a[1:]*a[:-1]) / np.sum(a*a))
        lag1 = float(np.mean(lag1s))
    return dict(rmse=float(rmse_step.mean()),
                rmse_pooled=float(np.sqrt(np.mean(err**2))),
                nees=float(np.nanmean(nees)), nis=float(np.mean(nis)),
                cov90=float(np.mean(cov90)), cov95=float(np.mean(cov95)),
                innov_lag1=lag1, accepted_mean=float(np.mean(out['accepted'])),
                psd_fail=int(psd_fail),
                trace_P=float(np.mean([np.trace(P) for P in out['P']])),
                nees_steps=[float(v) for v in nees],
                cov90_steps=[bool(v) for v in cov90])

_SETUP_CACHE = {}
def run_one(task):
    N_osc, seed, cond, arm, stochastic = task
    if N_osc not in _SETUP_CACHE: _SETUP_CACHE[N_osc] = setup(N_osc)
    S = _SETUP_CACHE[N_osc]
    truth, obs = gen_truth_obs(S, seed, cond, stochastic)
    R_filt = R_TRUE_VAR * R_SCALE[cond]
    t0 = time.time()
    spec = ARMS[arm]
    if spec[0] == 'skf':
        out = run_skf(S, obs, R_filt, n_refine=spec[1], tau=spec[2])
    else:
        out = run_baseline(S, obs, R_filt, spec[0], seed)
    m = metrics(S, truth, obs, out, R_filt)
    m.update(seed=seed, cond=cond, arm=arm, n=2*N_osc, wall_s=time.time()-t0)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--seeds', required=True, help='start:count')
    ap.add_argument('--arms', required=True)
    ap.add_argument('--conds', default='C0')
    ap.add_argument('--n-osc', type=int, default=2)
    ap.add_argument('--deterministic', action='store_true')
    ap.add_argument('--procs', type=int, default=4)
    args = ap.parse_args()
    start, count = [int(v) for v in args.seeds.split(':')]
    seeds = list(range(start, start+count))
    tasks = [(args.n_osc, s, c, a, not args.deterministic)
             for c in args.conds.split(',') for a in args.arms.split(',')
             for s in seeds]
    out_path = os.path.join(ROOT, 'results', f'{args.stage}.json')
    done = {}
    if os.path.exists(out_path):
        for r in json.load(open(out_path)):
            done[(r['cond'], r['arm'], r['seed'])] = r
    todo = [t for t in tasks if (t[2], t[3], t[1]) not in done]
    print(f"stage={args.stage} tasks={len(tasks)} done={len(tasks)-len(todo)} "
          f"todo={len(todo)}", flush=True)
    t0 = time.time()
    if todo:
        from multiprocessing import Pool
        with Pool(args.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(run_one, todo)):
                done[(r['cond'], r['arm'], r['seed'])] = r
                if (i+1) % 20 == 0 or i+1 == len(todo):
                    json.dump(list(done.values()), open(out_path, 'w'))
                    print(f"  {i+1}/{len(todo)} elapsed={time.time()-t0:.0f}s",
                          flush=True)
        json.dump(list(done.values()), open(out_path, 'w'))
    print(f"DONE {args.stage} wall={time.time()-t0:.1f}s -> {out_path}")

if __name__ == '__main__':
    main()
