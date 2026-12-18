#!/usr/bin/env python3
"""Tier 2 broadening (Worker B): OUR moment-predict generators (Dynkin)
+ SHIPPED update/recovery (g0/companion skf/numerics.py, unmodified).

Label: Tier 2 = our generator + shipped update/recovery. Not Tier 1
(shipped driver), not Tier 3 (independent reimplementation).

Generator construction (generic polynomial drift):
  dx = f(x) dt + diag(sigma) dW,  f_i(x) = sum_terms c * x^gamma.
  Center z = x - mu(t), mu' = f(mu)  (same centering as shipped driver).
  dz = [f(mu+z) - f(mu)] dt + diag(sigma) dW.
  Dynkin: d/dt E[z^alpha] = sum_i alpha_i E[z^{alpha-e_i}(f_i(mu+z)-f_i(mu))]
          + 0.5 sum_i sigma_i^2 alpha_i(alpha_i-1) E[z^{alpha-2e_i}].
  f(mu+z)-f(mu) expanded exactly: sum_{0<delta<=gamma} c*binom(gamma,delta)
          mu^{gamma-delta} z^delta.  Moment terms of degree <=K are known;
  degree >K are unclosed and resolved by Stein closure. For quadratic
  drift only degree K+1 arises (identical equations to shipped closure);
  cubic Duffing also needs K+2 (two closure layers): our closure
  precompute generalises the shipped dict format to the needed unknown
  set, dropping Stein-identity terms above the unknown set exactly as
  the shipped precompute drops terms above K+1. The closure SOLVE
  (build_stein_factorization / stein_closure_precomp), score matching
  (score_match_precomp), recovery (stein_recovery_precomp,
  _gaussian_recovery) and recenter_posterior are shipped code, called
  with the same thresholds/acceptance rule as exec/audit.py + fix2/audit2.py.

Cells (pre-registered in RECORD-B.md before runs; seeds 3000-3199):
  duffing_r3/r4, lorenz_x, lorenz_xz, lorenz_x_r4, lv, lg6.
Arms: single, reuse3, predict, ekf, ukf (+kf exact-discretisation for lg6);
controls tau_mean / tempered / replay for duffing_r3 and lorenz_x.
Exact Gaussian initial moments (shipped gaussian_raw_moments_diag).
"""
import argparse, itertools, json, os, sys, time
from math import comb
import numpy as np
from scipy import sparse
from scipy.linalg import expm
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.abspath(__file__))
COMP = os.path.abspath(os.path.join(ROOT, "..", "..", "g0", "companion"))
sys.path.insert(0, COMP)
from experiments.coupled_oscillators import enum_multi_indices, recenter_posterior
from skf.numerics import (precompute_score_matching_structure, score_match_precomp,
                          precompute_stein_recovery_structure,
                          build_stein_factorization, stein_closure_precomp,
                          stein_recovery_precomp, _gaussian_recovery,
                          raw_to_centered, gaussian_raw_moments_diag, unit_vec)
from skf.baselines import EKF, UKF

DT_ODE = 0.005

# ---------------- systems: polynomial drift terms (coeff, gamma) per coord
def sys_duffing():
    # dx1=x2 ; dx2=(x1 - x1^3 - 0.3 x2) + 0.15 dW
    return dict(fam='duffing', n=2, sigma=np.array([0.0, 0.15]),
                terms=[[(1.0, (0, 1))],
                       [(1.0, (1, 0)), (-1.0, (3, 0)), (-0.3, (0, 1))]],
                x0_mean=np.array([0.8, 0.0]), x0_cov=np.diag([0.2**2, 0.2**2]),
                obs_idx=[0], R=0.04, dt_pred=0.2, steps=25)

def sys_lorenz():
    s, rho, b = 10.0, 28.0, 8.0/3.0
    return dict(fam='lorenz', n=3, sigma=np.array([1.0, 1.0, 1.0]),
                terms=[[(-s, (1, 0, 0)), (s, (0, 1, 0))],
                       [(rho, (1, 0, 0)), (-1.0, (0, 1, 0)), (-1.0, (1, 0, 1))],
                       [(-b, (0, 0, 1)), (1.0, (1, 1, 0))]],
                x0_mean=np.array([-8.0, 8.0, 27.0]),
                x0_cov=np.eye(3) * 1.0,
                obs_idx=[0], R=1.0, dt_pred=0.05, steps=50, dt_ode=0.001)

def sys_lv():
    # dx1=(alpha x1 - beta x1 x2)+0.3 dW ; dx2=(delta x1 x2 - gamma x2)+0.2 dW
    al, be, ga, de = 1.0, 0.5, 0.8, 0.3
    return dict(fam='lv', n=2, sigma=np.array([0.3, 0.2]),
                terms=[[(al, (1, 0)), (-be, (1, 1))],
                       [(de, (1, 1)), (-ga, (0, 1))]],
                x0_mean=np.array([2.5, 1.5]),
                x0_cov=np.diag([0.3**2, 0.3**2]),
                obs_idx=[0], R=0.09, dt_pred=0.2, steps=25)

def lg6_matrix():
    rng = np.random.default_rng(20261213)
    Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    A = Q @ np.diag(-np.linspace(0.3, 1.8, 6)) @ Q.T
    S = rng.standard_normal((6, 6)); S = (S - S.T) / 2
    A = A + 0.5 * S / np.linalg.norm(S)
    return A

def sys_lg6():
    A = lg6_matrix()
    terms = [[(float(A[i, j]), tuple(1 if k == j else 0 for k in range(6)))
              for j in range(6)] for i in range(6)]
    return dict(fam='lg6', n=6, sigma=np.full(6, 0.4), terms=terms, A=A,
                x0_mean=np.array([0.3, -0.2, 0.1, -0.3, 0.15, 0.25]),
                x0_cov=np.diag(np.full(6, 0.15**2)),
                obs_idx=[0, 2], R=0.09, dt_pred=0.15, steps=25)

CELLS = {}
def _cell(name, sysfn, r, obs_idx=None):
    CELLS[name] = dict(sysfn=sysfn, r=r, obs_idx=obs_idx)
_cell('duffing_r3', sys_duffing, 3)
_cell('duffing_r4', sys_duffing, 4)
_cell('lorenz_x', sys_lorenz, 3)
_cell('lorenz_xz', sys_lorenz, 3, obs_idx=[0, 2])
_cell('lorenz_x_r4', sys_lorenz, 4)
_cell('lv', sys_lv, 3)
_cell('lg6', sys_lg6, 3)

def drift(sysd, x):
    fam = sysd['fam']
    if fam == 'duffing':
        return np.array([x[1], x[0] - x[0]**3 - 0.3 * x[1]])
    if fam == 'lorenz':
        return np.array([10.0 * (x[1] - x[0]),
                         x[0] * (28.0 - x[2]) - x[1],
                         x[0] * x[1] - (8.0/3.0) * x[2]])
    if fam == 'lv':
        return np.array([x[0] - 0.5 * x[0] * x[1],
                         0.3 * x[0] * x[1] - 0.8 * x[1]])
    return sysd['A'] @ x

def jac(sysd, x):
    fam = sysd['fam']
    if fam == 'duffing':
        return np.array([[0.0, 1.0], [1.0 - 3.0 * x[0]**2, -0.3]])
    if fam == 'lorenz':
        return np.array([[-10.0, 10.0, 0.0],
                         [28.0 - x[2], -1.0, -x[0]],
                         [x[1], x[0], -8.0/3.0]])
    if fam == 'lv':
        return np.array([[1.0 - 0.5 * x[1], -0.5 * x[0]],
                         [0.3 * x[1], 0.3 * x[0] - 0.8]])
    return sysd['A'].copy()

# ---------------- generator setup
def closure_precompute(indices, idx_map, n, K, sm_basis, unclosed_list):
    """Generalised shipped Stein-closure structure (unknowns deg>K)."""
    unclosed_list = sorted(set(tuple(a) for a in unclosed_list))
    unk_map = {g: j for j, g in enumerate(unclosed_list)}
    mat_row, mat_col, mat_aa, mat_wt = [], [], [], []
    rb_row, rb_midx, rb_cf = [], [], []
    rc_row, rc_aa, rc_midx, rc_wt = [], [], [], []
    row = 0
    for beta in indices:
        if sum(beta) < 1: continue
        for i in range(n):
            if beta[i] < 1: continue
            bm = list(beta); bm[i] -= 1; bm = tuple(bm)
            tmp_m, tmp_c, has = [], [], False
            for aa, a_sm in enumerate(sm_basis):
                if a_sm[i] == 0: continue
                gam = tuple(a_sm[k] + beta[k] - (1 if k == i else 0)
                            for k in range(n))
                if gam in unk_map:
                    tmp_m.append((unk_map[gam], aa, float(a_sm[i]))); has = True
                elif sum(gam) <= K and gam in idx_map:
                    tmp_c.append((aa, idx_map[gam], float(a_sm[i])))
                # terms above unknown set dropped (shipped convention)
            if not has: continue
            for col, aa, wt in tmp_m:
                mat_row.append(row); mat_col.append(col)
                mat_aa.append(aa); mat_wt.append(wt)
            for aa, mi, wt in tmp_c:
                rc_row.append(row); rc_aa.append(aa)
                rc_midx.append(mi); rc_wt.append(wt)
            rb_row.append(row); rb_midx.append(idx_map[bm])
            rb_cf.append(float(beta[i]))
            row += 1
    z = np.array([], dtype=np.intp); zf = np.array([])
    return dict(n_unk=len(unclosed_list), n_rows=row, N_mom=len(indices),
                unclosed_list=unclosed_list, unk_map=unk_map,
                mat_row=np.array(mat_row, dtype=np.intp),
                mat_col=np.array(mat_col, dtype=np.intp),
                mat_aa=np.array(mat_aa, dtype=np.intp),
                mat_wt=np.array(mat_wt),
                rhs_base_row=np.array(rb_row, dtype=np.intp),
                rhs_base_midx=np.array(rb_midx, dtype=np.intp),
                rhs_base_coeff=np.array(rb_cf),
                rhs_base_const_row=z, rhs_base_const_coeff=zf,
                rhs_corr_row=np.array(rc_row, dtype=np.intp),
                rhs_corr_aa=np.array(rc_aa, dtype=np.intp),
                rhs_corr_midx=np.array(rc_midx, dtype=np.intp),
                rhs_corr_wt=np.array(rc_wt),
                rhs_corr_const_row=z, rhs_corr_const_aa=z,
                rhs_corr_const_wt=zf)

def setup(cell):
    spec = CELLS[cell]; sysd = spec['sysfn']()
    sysd.setdefault('dt_ode', DT_ODE)
    if spec['obs_idx'] is not None: sysd['obs_idx'] = spec['obs_idx']
    n, r = sysd['n'], spec['r']; K = 2 * r - 2
    obs_idx = sysd['obs_idx']
    C = np.zeros((len(obs_idx), n))
    for k, i in enumerate(obs_idx): C[k, i] = 1.0
    sm_basis = enum_multi_indices(n, r)
    indices = enum_multi_indices(n, K)
    idx_map = {a: i for i, a in enumerate(indices)}
    # Dynkin terms: known (row,col,base,mu_pow) ; unclosed (row,target,base,mu_pow)
    known, unclosed = [], []
    for ii, al in enumerate(indices):
        for i in range(n):
            if al[i] == 0: continue
            for c, g in sysd['terms'][i]:
                for delta in itertools.product(*[range(gd + 1) for gd in g]):
                    if sum(delta) == 0: continue
                    bc = c * al[i]
                    mupow = []
                    for d in range(n):
                        bc *= comb(g[d], delta[d]); mupow.append(g[d] - delta[d])
                    tgt = tuple(al[d] - (1 if d == i else 0) + delta[d]
                                for d in range(n))
                    if sum(tgt) <= K:
                        known.append((ii, idx_map[tgt], bc, tuple(mupow)))
                    else:
                        unclosed.append((ii, tgt, bc, tuple(mupow)))
            if al[i] >= 2 and sysd['sigma'][i] != 0:
                tgt = list(al); tgt[i] -= 2; tgt = tuple(tgt)
                known.append((ii, idx_map[tgt],
                              0.5 * sysd['sigma'][i]**2 * al[i] * (al[i] - 1),
                              tuple([0] * n)))
    unc_targets = sorted({t for _, t, _, _ in unclosed})
    stein_pre = closure_precompute(indices, idx_map, n, K, sm_basis, unc_targets)
    unc = [(a, stein_pre['unk_map'][t], bc, mp) for a, t, bc, mp in unclosed]
    m_raw0 = gaussian_raw_moments_diag(indices, idx_map, sysd['x0_mean'],
                                       np.diag(sysd['x0_cov']))
    return dict(cell=cell, sysd=sysd, n=n, r=r, K=K, C=C, obs_idx=obs_idx,
                sm_basis=sm_basis, indices=indices, idx_map=idx_map,
                score_pre=precompute_score_matching_structure(sm_basis, idx_map, n),
                stein_pre=stein_pre,
                rec_pre=precompute_stein_recovery_structure(sm_basis, n, K,
                                                            indices=indices),
                known=known, unc=unc, m_raw0=m_raw0,
                k_rows=np.array([a for a,_,_,_ in known],dtype=np.intp),
                k_cols=np.array([b for _,b,_,_ in known],dtype=np.intp),
                k_base=np.array([bc for _,_,bc,_ in known]),
                k_mupow=np.array([mp for _,_,_,mp in known],dtype=np.intp),
                u_rows=np.array([a for a,_,_,_ in unc],dtype=np.intp),
                u_idx=np.array([u for _,u,_,_ in unc],dtype=np.intp),
                u_base=np.array([bc for _,_,bc,_ in unc]),
                u_mupow=np.array([mp for _,_,_,mp in unc],dtype=np.intp),
                basis_map={a: i for i, a in enumerate(sm_basis)})

def _mu_factor(mu, mupow):
    v = 1.0
    for d, p in enumerate(mupow):
        if p: v *= mu[d] ** p
    return v

def predict_step(S, mu, m_z, lam):
    """One dt_pred predict: shipped closure solve + our Dynkin RHS, Euler
    substeps DT_ODE, mu by drift(mu). Returns mu, m_z (centered)."""
    sysd = S['sysd']; n_mom = len(S['indices'])
    fact = build_stein_factorization(S['stein_pre'], lam, dense_threshold=1500)
    maxpow = int(max(S['k_mupow'].max(initial=0),
                     S['u_mupow'].max(initial=0)))
    for _ in range(int(round(sysd['dt_pred'] / sysd['dt_ode']))):
        mup = np.ones((S['n'], maxpow + 1))
        for p in range(1, maxpow + 1): mup[:, p] = mup[:, p-1] * mu
        vals = S['k_base'] * np.prod(mup[np.arange(S['n'])[None, :],
                                         S['k_mupow']], axis=1)
        dm = np.bincount(S['k_rows'], weights=vals * m_z[S['k_cols']],
                         minlength=n_mom)
        if S['unc']:
            sol = stein_closure_precomp(m_z, S['stein_pre'], fact)
            uvals = S['u_base'] * np.prod(mup[np.arange(S['n'])[None, :],
                                              S['u_mupow']], axis=1)
            np.add.at(dm, S['u_rows'], uvals * sol[S['u_idx']])
        m_z = m_z + sysd['dt_ode'] * dm
        mu = mu + sysd['dt_ode'] * drift(sysd, mu)
        if not np.all(np.isfinite(m_z)):
            raise RuntimeError('predict blowup')
    return mu, m_z

def cov_from_moments(S, m_z):
    n, idx = S['n'], S['idx_map']
    m1 = np.array([m_z[idx[unit_vec(n, d)]] for d in range(n)])
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = [0] * n; a[i] += 1; a[j] += 1
            P[i, j] = m_z[idx[tuple(a)]]
    return m1, P - np.outer(m1, m1)

# ---------------- truth / obs (paired, audit rng stream offsets)
def gen_truth_obs(S, seed):
    sysd = S['sysd']; n = S['n']
    rng_x0 = np.random.default_rng(seed * 100003 + 11)
    rng_proc = np.random.default_rng(seed * 100003 + 22)
    rng_meas = np.random.default_rng(seed * 100003 + 33)
    x = rng_x0.multivariate_normal(sysd['x0_mean'], sysd['x0_cov'])
    traj, obs = [x.copy()], []
    dt_t = 0.001; sub = int(round(sysd['dt_pred'] / dt_t))
    for _ in range(sysd['steps']):
        for _ in range(sub):
            x = x + dt_t * drift(sysd, x) + \
                sysd['sigma'] * np.sqrt(dt_t) * rng_proc.standard_normal(n)
        traj.append(x.copy())
        obs.append(S['C'] @ x + rng_meas.normal(0, np.sqrt(sysd['R']),
                                                len(S['obs_idx'])))
    return np.array(traj), obs

# ---------------- SKF arms (shipped update/recovery, audit2 weights form)
def run_skf(S, obs, weights=(1.0,), pred_only=False, tau_steps=None):
    sysd, n, C = S['sysd'], S['n'], S['C']
    indices, idx_map = S['indices'], S['idx_map']
    mu = sysd['x0_mean'].copy()
    m_z = raw_to_centered(S['m_raw0'], indices, idx_map, n, mu)
    lam, *_ = score_match_precomp(m_z, S['score_pre'])
    R_inv = np.eye(len(S['obs_idx'])) / sysd['R']
    mus_p, Ps_p, mus, Ps, accepted, wsum = [], [], [], [], [], []
    for step in range(sysd['steps']):
        mu, m_z = predict_step(S, mu, m_z, lam)
        lam, *_ = score_match_precomp(m_z, S['score_pre'])
        _, Pp = cov_from_moments(S, m_z)
        mus_p.append(mu.copy()); Ps_p.append(Pp)
        if pred_only:
            mus.append(mu.copy()); Ps.append(Pp)
            accepted.append(0); wsum.append(0.0); continue
        y_z = obs[step] - C @ mu
        Q_z = C.T @ R_inv @ C; eta = C.T @ R_inv @ y_z
        lam_lik = np.zeros(len(S['sm_basis'])); bm = S['basis_map']
        for i in range(n):
            if unit_vec(n, i) in bm: lam_lik[bm[unit_vec(n, i)]] = -eta[i]
            if unit_vec(n, i, 2) in bm:
                lam_lik[bm[unit_vec(n, i, 2)]] = Q_z[i, i] / 2
            for j2 in range(i + 1, n):
                eij = [0] * n; eij[i] = 1; eij[j2] = 1; eij = tuple(eij)
                if eij in bm: lam_lik[bm[eij]] = Q_z[i, j2]
        w = (tau_steps[step],) if tau_steps is not None else weights
        lam_post = lam + w[0] * lam_lik
        gauss = _gaussian_recovery(lam_post, S['score_pre']['basis'],
                                   S['rec_pre']['indices'], n)
        acc, wtot = 0, w[0]
        if gauss is not None:
            m_post, resid = gauss
        else:
            m_post, _, _, _, resid = stein_recovery_precomp(
                lam_post, S['rec_pre'], dense_threshold=1000,
                atol=1e-8, btol=1e-8)
            for wj in w[1:]:
                lam_refit, *_ = score_match_precomp(m_post, S['score_pre'])
                if not np.all(np.isfinite(lam_refit)): break
                m_new, _, _, _, resid_new = stein_recovery_precomp(
                    lam_refit + wj * lam_lik, S['rec_pre'],
                    dense_threshold=1000, atol=1e-8, btol=1e-8)
                if resid_new < resid and np.all(np.isfinite(m_new)):
                    m_post, resid, acc, wtot = m_new, resid_new, acc + 1, wtot + wj
                else:
                    break
        accepted.append(acc); wsum.append(wtot)
        shift = np.array([m_post[idx_map[unit_vec(n, d)]] for d in range(n)])
        mu = mu + shift
        m_z = recenter_posterior(m_post, indices, idx_map, shift, S['r'])
        _, Ppost = cov_from_moments(S, m_post)
        mus.append(mu.copy()); Ps.append(Ppost)
        lam, *_ = score_match_precomp(m_z, S['score_pre'])
        if not (np.all(np.isfinite(m_z)) and np.all(np.isfinite(mu))):
            raise RuntimeError(f'SKF blowup step {step}')
    return dict(mu_pred=np.array(mus_p), P_pred=np.array(Ps_p),
                mu=np.array(mus), P=np.array(Ps),
                accepted=np.array(accepted), weight_sum=np.array(wsum))

def run_baseline(S, obs, kind):
    sysd, n, C = S['sysd'], S['n'], S['C']
    Q_c = np.diag(sysd['sigma'] ** 2)
    R = sysd['R'] * np.eye(len(S['obs_idx']))
    f = lambda x: drift(sysd, x); h = lambda x: C @ x
    if kind == 'ekf':
        filt = EKF(f, h, Q_c, R, sysd['x0_mean'], sysd['x0_cov'],
                   F_jac=lambda x: jac(sysd, x), H_jac=lambda x: C)
    elif kind == 'ukf':
        filt = UKF(f, h, Q_c, R, sysd['x0_mean'], sysd['x0_cov'],
                   kappa=max(0.0, 3.0 - n))
    elif kind == 'kf':  # exact discretisation, lg6 only
        A = sysd['A']; dt = sysd['dt_pred']
        Ad = expm(A * dt)
        M = expm(np.block([[-A, Q_c], [np.zeros_like(A), A.T]]) * dt)
        Qd = M[:n, n:] @ Ad.T; Qd = (Qd + Qd.T) / 2
        mu, P = sysd['x0_mean'].copy(), sysd['x0_cov'].copy()
        mus_p, Ps_p, mus, Ps = [], [], [], []
        for y in obs:
            mu = Ad @ mu; P = Ad @ P @ Ad.T + Qd
            mus_p.append(mu.copy()); Ps_p.append(P.copy())
            K = P @ C.T @ np.linalg.inv(C @ P @ C.T + R)
            mu = mu + K @ (y - C @ mu)
            IKH = np.eye(n) - K @ C
            P = IKH @ P @ IKH.T + K @ R @ K.T
            mus.append(mu.copy()); Ps.append(P.copy())
        return dict(mu_pred=np.array(mus_p), P_pred=np.array(Ps_p),
                    mu=np.array(mus), P=np.array(Ps),
                    accepted=np.zeros(sysd['steps'], dtype=int),
                    weight_sum=np.ones(sysd['steps']))
    mus_p, Ps_p, mus, Ps = [], [], [], []
    for y in obs:
        filt.predict(sysd['dt_pred'], sysd['dt_ode'])
        mus_p.append(filt.x.copy()); Ps_p.append(filt.P.copy())
        filt.update(y)
        mus.append(filt.x.copy()); Ps.append(filt.P.copy())
        if not (np.all(np.isfinite(filt.x)) and np.all(np.isfinite(filt.P))):
            raise RuntimeError(f'{kind} blowup')
    return dict(mu_pred=np.array(mus_p), P_pred=np.array(Ps_p),
                mu=np.array(mus), P=np.array(Ps),
                accepted=np.zeros(sysd['steps'], dtype=int),
                weight_sum=np.ones(sysd['steps']))

# ---------------- metrics (audit/audit2/audit3 conventions)
def metrics(S, truth, out):
    n = S['n']; err = truth[1:] - out['mu']; T = len(err)
    thr = chi2.ppf(0.90, n)
    nees, nees_clip, min_eig = [], [], []
    for t in range(T):
        P = (out['P'][t] + out['P'][t].T) / 2
        try:
            v = float(err[t] @ np.linalg.solve(P, err[t]))
            if not np.isfinite(v): v = np.nan
        except np.linalg.LinAlgError:
            v = np.nan
        nees.append(v)
        w, V = np.linalg.eigh(P); min_eig.append(float(w[0]))
        comp = V.T @ err[t]; keep = w > 0
        nees_clip.append(float(np.sum(comp[keep]**2 / w[keep])))
    nees = np.array(nees); min_eig = np.array(min_eig)
    psd = min_eig >= 0
    return dict(
        rmse=float(np.mean(np.sqrt(np.mean(err**2, axis=1)))),
        rmse_pooled=float(np.sqrt(np.mean(err**2))),
        covA90=float(np.mean(nees <= thr)),
        covB90=float(np.mean((nees >= 0) & (nees <= thr))),
        psdonly90=(float(np.mean(nees[psd] <= thr)) if psd.any() else None),
        psdonly_num=int(np.sum(nees[psd] <= thr)), psdonly_den=int(np.sum(psd)),
        clipped90=float(np.mean(np.array(nees_clip) <= thr)),
        nonpsd_frac=float(np.mean(min_eig < 0)),
        nees_neg_frac=float(np.mean(nees < 0)),
        nees_nan_frac=float(np.mean(~np.isfinite(nees))),
        accepted_mean=float(np.mean(out['accepted'])),
        weight_mean=float(np.mean(out['weight_sum'])),
        weight_steps=[float(v) for v in out['weight_sum']],
        trace_P=float(np.mean([np.trace(P) for P in out['P']])))

ARMS = {'single': ('skf', (1.0,)), 'reuse3': ('skf', (1.0, 1.0, 1.0, 1.0)),
        'predict': ('pred',), 'ekf': ('base', 'ekf'), 'ukf': ('base', 'ukf'),
        'kf': ('base', 'kf'), 'tempered': ('skf', (0.25, 0.25, 0.25, 0.25))}
_CACHE = {}
_TRUTH = {}
def run_one(task):
    cell, seed, arm, extra = task
    if cell not in _CACHE: _CACHE[cell] = setup(cell)
    S = _CACHE[cell]
    if (cell, seed) not in _TRUTH:
        if len(_TRUTH) > 64: _TRUTH.clear()
        _TRUTH[(cell, seed)] = gen_truth_obs(S, seed)
    truth, obs = _TRUTH[(cell, seed)]
    t0 = time.time()
    base = dict(cell=cell, seed=seed, arm=arm, blowup=0,
                truth_nonpos_frac=float(np.mean(np.any(truth[1:] <= 0, axis=1))))
    try:
        if arm == 'tau_mean':
            out = run_skf(S, obs, weights=(extra,))
        elif arm == 'replay':
            out = run_skf(S, obs, tau_steps=extra)
        elif ARMS[arm][0] == 'skf':
            out = run_skf(S, obs, weights=ARMS[arm][1])
        elif ARMS[arm][0] == 'pred':
            out = run_skf(S, obs, pred_only=True)
        else:
            out = run_baseline(S, obs, ARMS[arm][1])
        base.update(metrics(S, truth, out))
    except Exception as e:
        base.update(blowup=1, error=f'{type(e).__name__}: {e}')
    base['wall_s'] = time.time() - t0
    return base

def run_tasks(tasks, out_path, procs=2):
    done = {}
    if os.path.exists(out_path):
        for r in json.load(open(out_path)):
            done[(r['cell'], r['arm'], r['seed'])] = r
    todo = [t for t in tasks if (t[0], t[2], t[1]) not in done]
    print(f'{out_path}: tasks={len(tasks)} done={len(tasks)-len(todo)} '
          f'todo={len(todo)}', flush=True)
    if todo:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            for i, r in enumerate(pool.imap_unordered(run_one, todo)):
                done[(r['cell'], r['arm'], r['seed'])] = r
                if (i + 1) % 100 == 0 or i + 1 == len(todo):
                    json.dump(list(done.values()), open(out_path, 'w'))
                    print(f'  {i+1}/{len(todo)}', flush=True)
        json.dump(list(done.values()), open(out_path, 'w'))
    return list(done.values())

BASE_ARMS = ['single', 'reuse3', 'predict', 'ekf', 'ukf']
CONTROL_CELLS = ['duffing_r3', 'lorenz_x']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['base', 'controls', 'pilot'])
    ap.add_argument('--cells', default=','.join(CELLS))
    ap.add_argument('--seeds', default='3000:200')
    ap.add_argument('--procs', type=int, default=2)
    args = ap.parse_args()
    assert args.procs <= 2
    start, count = [int(v) for v in args.seeds.split(':')]
    seeds = list(range(start, start + count))
    cells = args.cells.split(',')
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    if args.stage in ('base', 'pilot'):
        tasks = []
        for cell in cells:
            arms = BASE_ARMS + (['kf'] if cell == 'lg6' else [])
            tasks += [(cell, s, a, None) for a in arms for s in seeds]
        tasks.sort(key=lambda t: (t[1], t[0], t[2]))
        run_tasks(tasks, os.path.join(ROOT, 'results',
                                      f'{args.stage}.json'), args.procs)
    else:
        base = json.load(open(os.path.join(ROOT, 'results', 'base.json')))
        tasks = []
        for cell in CONTROL_CELLS:
            if cell not in cells: continue
            reuse = {r['seed']: r for r in base
                     if r['cell'] == cell and r['arm'] == 'reuse3'}
            ok = [r for r in reuse.values() if not r['blowup']]
            tau_mean = float(np.mean([r['weight_mean'] for r in ok]))
            print(f'{cell} tau_mean={tau_mean:.6f} from {len(ok)} reuse seeds')
            json.dump({cell: tau_mean},
                      open(os.path.join(ROOT, 'results',
                                        f'tau_mean_{cell}.json'), 'w'))
            for s in seeds:
                tasks.append((cell, s, 'tau_mean', tau_mean))
                tasks.append((cell, s, 'tempered', None))
                if s in reuse and not reuse[s]['blowup']:
                    tasks.append((cell, s, 'replay', reuse[s]['weight_steps']))
        run_tasks(tasks, os.path.join(ROOT, 'results', 'controls.json'),
                  args.procs)
    print('DONE', args.stage)

if __name__ == '__main__':
    main()
