#!/usr/bin/env python3
"""Worker A Tier1+order+grid broadening. Parameterized from exec/audit.py +
fix2/audit2.py/audit3.py/audit4.py logic; companion g0 as released.
See PREREG.md. Checkpointed per cell in results/<cell>.json; resumable.
Usage: broaden.py --cells valid_n4 --procs 2
       broaden.py --pilot --procs 2
       broaden.py --cells n6_q1,n6_q1q3,... --procs 2 [--seeds 3000:200]
"""
import argparse, hashlib, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from scipy import sparse
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "g0", "companion"))
from experiments.coupled_oscillators import (
    build_linear_matrix, build_quadratic_map, enum_multi_indices,
    precompute_stein_structure, recenter_posterior)
from skf.numerics import (
    precompute_score_matching_structure, score_match_precomp,
    precompute_stein_recovery_structure, build_stein_factorization,
    stein_closure_precomp, stein_recovery_precomp, _gaussian_recovery,
    raw_to_centered, gaussian_raw_moments_diag, unit_vec,
    assemble_A_b_precomp)
from scipy.linalg import cho_factor, cho_solve
from skf.baselines import EKF, UKF

GAMMA, ALPHA = 0.3, 1.0
DT_PRED, DT_ODE = 0.15, 0.005
INIT_Q = [0.3, -0.2, 0.1, -0.3, 0.15, 0.25, -0.1, 0.2]

# cell: dict(Nosc, r, obs, init, sigma, Rvar, beta, kappa, horizon, every2, arms, seeds)
def base(**kw):
    d = dict(Nosc=2, r=3, obs=[0], init="mc", sigma=0.4, Rvar=0.09, beta=0.6,
             kappa=0.3, horizon=25, every2=False,
             arms=["single", "reuse", "predict", "ekf", "ukf"], seeds=(3000, 200))
    d.update(kw); return d

CTRL = ["single", "reuse", "predict", "ekf", "ukf", "tau", "tempered", "replay"]
GRID = ["single", "reuse", "ekf"]
CELLS = {
    "valid_n4": base(arms=["single", "reuse"], seeds=(1000, 200)),
    "n6_q1":   base(Nosc=3, obs=[0], init="exact"),
    "n6_q1q3": base(Nosc=3, obs=[0, 2], init="exact", arms=CTRL),
    "n8_q1":   base(Nosc=4, obs=[0], init="exact"),
    "n8_q1q3": base(Nosc=4, obs=[0, 2], init="exact", arms=CTRL),
    "r4_n4":   base(r=4, arms=["single", "reuse", "predict", "tau"]),
    "grid_sigma0.1": base(sigma=0.1, arms=GRID),
    "grid_sigma0.2": base(sigma=0.2, arms=GRID),
    "grid_sigma0.8": base(sigma=0.8, arms=GRID),
    "grid_R0.01": base(Rvar=0.01, arms=GRID),
    "grid_R0.36": base(Rvar=0.36, arms=GRID),
    "grid_beta0.3": base(beta=0.3, arms=GRID),
    "grid_beta1.2": base(beta=1.2, arms=GRID),
    "grid_kappa0": base(kappa=0.0, arms=GRID),
    "grid_kappa0.6": base(kappa=0.6, arms=GRID),
    "grid_horizon100": base(horizon=100, arms=GRID),
    "grid_obs_q1q2": base(obs=[0, 1], arms=GRID),
    "grid_obs_q1p1": base(obs=[0, 2], arms=GRID),
    "grid_obs_q1every2": base(every2=True, arms=GRID),
}
WEIGHTS = {"single": (1.0,), "reuse": (1.0, 1.0, 1.0, 1.0),
           "tempered": (0.25, 0.25, 0.25, 0.25)}

def mc_init_moments(n, indices, x0_mean, x0_cov, r):
    cache = os.path.join(HERE, "results", f"mc_init_n{n}_r{r}.npz")
    if n == 4 and r == 3:
        orig = os.path.join(ROOT, "exec", "results", "mc_init_n4.npz")
        if os.path.exists(orig):
            return np.load(orig)["m_raw"]
    if os.path.exists(cache):
        return np.load(cache)["m_raw"]
    rng = np.random.default_rng(999)
    samples = rng.multivariate_normal(x0_mean, x0_cov, 2_000_000)
    m = np.zeros(len(indices))
    for ii, alpha in enumerate(indices):
        val = np.ones(len(samples))
        for d in range(n):
            if alpha[d] > 0:
                val *= samples[:, d] ** alpha[d]
        m[ii] = np.mean(val)
    np.savez(cache, m_raw=m)
    return m

def setup(cfg):
    Nosc, r = cfg["Nosc"], cfg["r"]
    n = 2 * Nosc; K = 2 * r - 2
    x0_mean = np.zeros(n); x0_mean[:Nosc] = INIT_Q[:Nosc]
    x0_cov = 0.15 ** 2 * np.eye(n)
    obs_idx = list(cfg["obs"])
    C = np.zeros((len(obs_idx), n))
    for k, i in enumerate(obs_idx):
        C[k, i] = 1.0
    sm_basis = enum_multi_indices(n, r)
    indices = enum_multi_indices(n, K)
    idx_map = {a: i for i, a in enumerate(indices)}
    score_pre = precompute_score_matching_structure(sm_basis, idx_map, n)
    quad_map = build_quadratic_map(Nosc, cfg["beta"], indices, idx_map, n, K)
    unc_targets = sorted({t for _, t, _, typ in quad_map if typ == "unclosed"})
    stein_pre = precompute_stein_structure(indices, idx_map, n, K, sm_basis,
                                           unclosed_list=unc_targets)
    rec_pre = precompute_stein_recovery_structure(sm_basis, n, K, indices=indices)
    unc_rhs = np.array([a for a, _, _, typ in quad_map if typ == "unclosed"], dtype=np.intp)
    unc_unk = np.array([stein_pre["unk_map"][t] for _, t, _, typ in quad_map
                        if typ == "unclosed"], dtype=np.intp)
    unc_cf = np.array([c for _, _, c, typ in quad_map if typ == "unclosed"])
    kq = [(a, idx_map[t], c) for a, t, c, typ in quad_map
          if typ == "known" and t in idx_map]
    kq_mat = sparse.csr_matrix(
        ([c for _, _, c in kq], ([a for a, _, _ in kq], [b for _, b, _ in kq])),
        shape=(len(indices), len(indices))) if kq else None
    if cfg["init"] == "exact":
        m_raw0 = gaussian_raw_moments_diag(indices, idx_map, x0_mean, np.diag(x0_cov))
    else:
        m_raw0 = mc_init_moments(n, indices, x0_mean, x0_cov, r)
    return dict(cfg=cfg, Nosc=Nosc, n=n, r=r, K=K, x0_mean=x0_mean, x0_cov=x0_cov,
                obs_idx=obs_idx, C=C, sm_basis=sm_basis, indices=indices,
                idx_map=idx_map, score_pre=score_pre, stein_pre=stein_pre,
                rec_pre=rec_pre, unc_rhs=unc_rhs, unc_unk=unc_unk, unc_cf=unc_cf,
                kq_mat=kq_mat, m_raw0=m_raw0,
                basis_map={a: i for i, a in enumerate(sm_basis)})


# --- Exact-algebra fast solvers (PREREG amendment). Same LS systems as
# companion; fallback to companion path on failure/cond guard. ---
FALLBACKS = {"closure": 0, "recovery": 0}

def _comp_resid_vec(A, x, b):
    r = b.copy(); c = np.zeros(len(b))
    for j in range(A.shape[1]):
        prod = A[:, j] * x[j]
        y = -prod - c
        t = r + y
        c = (t - r) - y
        r = t
    return r

def _solve_spd_fast(A, b, rcond=1e-10):
    M = A.shape[0]
    diag_A = np.diag(A).copy(); diag_A[diag_A < 1e-30] = 1.0
    d_inv = 1.0 / np.sqrt(diag_A)
    A_s = A * np.outer(d_inv, d_inv); b_s = b * d_inv
    try:
        L, low = cho_factor(A_s, check_finite=False)
        x_s = cho_solve((L, low), b_s, check_finite=False)
        for _ in range(3):
            r_s = _comp_resid_vec(A_s, x_s, b_s)
            if np.linalg.norm(r_s) < 1e-15 * np.linalg.norm(b_s):
                break
            x_s = x_s + cho_solve((L, low), r_s, check_finite=False)
        return x_s * d_inv
    except np.linalg.LinAlgError:
        pass
    U, s, Vt = np.linalg.svd(A_s, full_matrices=False)
    thresh = rcond * s[0]
    s_inv = np.where(s > thresh, 1.0 / s, 0.0)
    x_s = Vt.T @ (s_inv * (U.T @ b_s))
    for _ in range(3):
        r_s = _comp_resid_vec(A_s, x_s, b_s)
        if np.linalg.norm(r_s) < 1e-15 * np.linalg.norm(b_s):
            break
        x_s = x_s + Vt.T @ (s_inv * (U.T @ r_s))
    return x_s * d_inv

def score_fast(m_z, S):
    pre = S["score_pre"]
    A, b = assemble_A_b_precomp(m_z, pre, sparse_output=False)
    mask = pre["mask"]
    lam_nc = _solve_spd_fast(A[np.ix_(mask, mask)], b[mask])
    lam = np.zeros(pre["M"]); lam[mask] = lam_nc
    return lam

def closure_factor_fast(S, lam):
    p = S["stein_pre"]; n_rows, n_unk = p["n_rows"], p["n_unk"]
    vals = lam[p["mat_aa"]] * p["mat_wt"] if len(p["mat_row"]) > 0 else []
    A_sp = sparse.coo_matrix((vals, (p["mat_row"], p["mat_col"])),
                             shape=(n_rows, n_unk)).tocsr()
    A_sp.sum_duplicates()
    row_norms = np.asarray(A_sp.multiply(A_sp).sum(axis=1)).ravel()
    active = row_norms > 1e-60
    A_act = A_sp[active]
    if A_act.shape[0] == 0:
        return None
    C_corr = None
    if len(p["rhs_corr_row"]) > 0:
        C_corr = sparse.csr_matrix(
            (lam[p["rhs_corr_aa"]] * p["rhs_corr_wt"],
             (p["rhs_corr_row"], p["rhs_corr_midx"])),
            shape=(n_rows, p["N_mom"]))
    const_corr = np.zeros(n_rows)
    if len(p.get("rhs_corr_const_row", [])) > 0:
        np.add.at(const_corr, p["rhs_corr_const_row"],
                  lam[p["rhs_corr_const_aa"]] * p["rhs_corr_const_wt"])
    try:
        colnorm = np.sqrt(np.asarray(A_act.multiply(A_act).sum(axis=0)).ravel())
        dscale = 1.0 / np.maximum(colnorm, 1e-300)
        A_s = A_act.multiply(dscale).tocsr()
        ATA = (A_s.T @ A_s).toarray()
        ATA = (ATA + ATA.T) / 2
        cho = cho_factor(ATA, check_finite=False)
        d = np.abs(np.diag(cho[0]))
        if (d.max() / max(d.min(), 1e-300)) ** 2 > 1e14:
            raise np.linalg.LinAlgError("cond guard")
    except np.linalg.LinAlgError:
        FALLBACKS["closure"] += 1
        fact = build_stein_factorization(p, lam, dense_threshold=1500)
        return ("companion", fact, active, C_corr, const_corr, None)
    return ("fast", A_s, cho, active, C_corr, const_corr, dscale)

def closure_fast(S, m_z, fact):
    if fact is None:
        return np.zeros(S["stein_pre"]["n_unk"])
    p = S["stein_pre"]; n_rows = p["n_rows"]
    b = np.zeros(n_rows)
    if len(p["rhs_base_row"]) > 0:
        b[p["rhs_base_row"]] = p["rhs_base_coeff"] * m_z[p["rhs_base_midx"]]
    if len(p.get("rhs_base_const_row", [])) > 0:
        b[p["rhs_base_const_row"]] += p["rhs_base_const_coeff"]
    mode, a1, a2, active, C_corr, const_corr, dscale = fact
    if C_corr is not None:
        b = b - C_corr.dot(m_z)
    b = b - const_corr
    b_act = b[active]
    if not np.all(np.isfinite(b_act)):
        return np.zeros(p["n_unk"])
    if mode == "companion":
        return stein_closure_precomp(m_z, p, a1)
    sol = dscale * cho_solve(a2, a1.T @ b_act, check_finite=False)
    if not np.all(np.isfinite(sol)):
        return np.zeros(p["n_unk"])
    return sol

def recovery_fast(S, lam):
    pre = S["rec_pre"]
    rhs = np.zeros(pre["n_rows"])
    if len(pre["rhs_base_row"]) > 0:
        rhs[pre["rhs_base_row"]] += pre["rhs_base"]
    if len(pre["rhs_lam_row"]) > 0:
        np.add.at(rhs, pre["rhs_lam_row"],
                  -(lam[pre["rhs_lam_aa"]] * pre["rhs_lam_coeff"]))
    rows = np.concatenate([pre["base_row"], pre["lam_row"]])
    cols = np.concatenate([pre["base_col"], pre["lam_col"]])
    data = np.concatenate([pre["base_coeff"],
                           lam[pre["lam_aa"]] * pre["lam_coeff"]])
    A = np.zeros((pre["n_rows"], pre["n_unk"]))
    if len(rows) > 0:
        np.add.at(A, (rows, cols), data)
    try:
        dscale = 1.0 / np.maximum(np.linalg.norm(A, axis=0), 1e-300)
        A_s = A * dscale
        ATA = A_s.T @ A_s; ATA = (ATA + ATA.T) / 2
        cho = cho_factor(ATA, check_finite=False)
        d = np.abs(np.diag(cho[0]))
        if (d.max() / max(d.min(), 1e-300)) ** 2 > 1e14:
            raise np.linalg.LinAlgError("cond guard")
        sol = dscale * cho_solve(cho, A_s.T @ rhs, check_finite=False)
        for _ in range(2):
            r = rhs - A @ sol
            if np.linalg.norm(r) < 1e-14 * max(np.linalg.norm(rhs), 1e-300):
                break
            sol = sol + dscale * cho_solve(cho, A_s.T @ r, check_finite=False)
        if not np.all(np.isfinite(sol)):
            raise np.linalg.LinAlgError("nonfinite")
    except np.linalg.LinAlgError:
        FALLBACKS["recovery"] += 1
        m_z, _, _, _, resid = stein_recovery_precomp(
            lam, pre, dense_threshold=1000, atol=1e-8, btol=1e-8)
        return m_z, resid
    resid = float(np.linalg.norm(A @ sol - rhs))
    indices = pre["indices"]; idx_map = pre["idx_map"]
    m_z = np.zeros(len(indices))
    m_z[idx_map[tuple([0] * len(indices[0]))]] = 1.0
    for g, j in pre["unk_map"].items():
        m_z[idx_map[g]] = sol[j]
    return m_z, resid

def drift(x, cfg):
    Nosc = cfg["Nosc"]; d = np.zeros_like(x); q, p = x[:Nosc], x[Nosc:]
    d[:Nosc] = p
    for j in range(Nosc):
        d[Nosc + j] = -GAMMA * p[j] - ALPHA * q[j] - cfg["beta"] * q[j] ** 2
        if j > 0:
            d[Nosc + j] += cfg["kappa"] * (q[j - 1] - q[j])
        if j < Nosc - 1:
            d[Nosc + j] += cfg["kappa"] * (q[j + 1] - q[j])
    return d

def jac(x, cfg):
    Nosc = cfg["Nosc"]; n = 2 * Nosc; J = np.zeros((n, n))
    for i in range(Nosc):
        J[i, Nosc + i] = 1.0
    for j in range(Nosc):
        ii = Nosc + j; J[ii, ii] = -GAMMA; J[ii, j] = -ALPHA - 2 * cfg["beta"] * x[j]
        if j > 0:
            J[ii, j - 1] += cfg["kappa"]; J[ii, j] -= cfg["kappa"]
        if j < Nosc - 1:
            J[ii, j + 1] += cfg["kappa"]; J[ii, j] -= cfg["kappa"]
    return J

def gen_truth_obs(S, seed):
    cfg = S["cfg"]; Nosc, C = S["Nosc"], S["C"]
    rng_x0 = np.random.default_rng(seed * 100003 + 11)
    rng_proc = np.random.default_rng(seed * 100003 + 22)
    rng_meas = np.random.default_rng(seed * 100003 + 33)
    x = rng_x0.multivariate_normal(S["x0_mean"], S["x0_cov"])
    traj = [x.copy()]; obs = []
    dt_t = 0.001; sub = int(round(DT_PRED / dt_t))
    for step in range(cfg["horizon"]):
        for _ in range(sub):
            x = x + dt_t * drift(x, cfg)
            x[Nosc:] += cfg["sigma"] * np.sqrt(dt_t) * rng_proc.standard_normal(Nosc)
        traj.append(x.copy())
        obs.append(C @ x + rng_meas.normal(0, np.sqrt(cfg["Rvar"]), len(S["obs_idx"])))
    return np.array(traj), obs

def cov_from_moments(m_z, S):
    n, idx = S["n"], S["idx_map"]
    m1 = np.array([m_z[idx[unit_vec(n, d)]] for d in range(n)])
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = [0] * n; a[i] += 1; a[j] += 1
            P[i, j] = m_z[idx[tuple(a)]]
    return m1, P - np.outer(m1, m1)

def run_skf(S, obs, weights=None, taus=None, pred_only=False):
    cfg = S["cfg"]; Nosc, n, C = S["Nosc"], S["n"], S["C"]
    indices, idx_map = S["indices"], S["idx_map"]
    m_raw = S["m_raw0"]
    mu = np.array([m_raw[idx_map[unit_vec(n, d)]] for d in range(n)])
    m_z = raw_to_centered(m_raw, indices, idx_map, n, mu)
    lam = score_fast(m_z, S)
    R_inv = np.eye(len(S["obs_idx"])) / cfg["Rvar"]
    mus, Ps, accepted, wsum = [], [], [], []
    for step in range(cfg["horizon"]):
        L = build_linear_matrix(Nosc, GAMMA, ALPHA, cfg["beta"], cfg["kappa"],
                                cfg["sigma"], mu, indices, idx_map, n)
        if S["kq_mat"] is not None:
            L = L + S["kq_mat"]
        fact = closure_factor_fast(S, lam)
        for _ in range(int(DT_PRED / DT_ODE)):
            sol = closure_fast(S, m_z, fact)
            dm = L.dot(m_z)
            np.add.at(dm, S["unc_rhs"], S["unc_cf"] * sol[S["unc_unk"]])
            m_z = m_z + DT_ODE * dm
            mu = mu + DT_ODE * drift(mu, cfg)
        lam = score_fast(m_z, S)
        _, Pp = cov_from_moments(m_z, S)
        if pred_only or (cfg["every2"] and step % 2 == 1):
            mus.append(mu.copy()); Ps.append(Pp)
            accepted.append(0); wsum.append(0.0)
            if not np.all(np.isfinite(m_z)):
                raise RuntimeError(f"SKF blowup step {step}")
            continue
        y = obs[step]; y_z = y - C @ mu
        Q_z = C.T @ R_inv @ C; eta = C.T @ R_inv @ y_z
        lam_lik = np.zeros(len(S["sm_basis"])); bm = S["basis_map"]
        for i in range(n):
            ei = unit_vec(n, i)
            if ei in bm:
                lam_lik[bm[ei]] = -eta[i]
            eii = unit_vec(n, i, 2)
            if eii in bm:
                lam_lik[bm[eii]] = Q_z[i, i] / 2
            for j2 in range(i + 1, n):
                eij = [0] * n; eij[i] = 1; eij[j2] = 1; eij = tuple(eij)
                if eij in bm:
                    lam_lik[bm[eij]] = Q_z[i, j2]
        w = (float(taus[step]),) if taus is not None else weights
        lam_post = lam + w[0] * lam_lik
        gauss = _gaussian_recovery(lam_post, S["score_pre"]["basis"],
                                   S["rec_pre"]["indices"], n)
        acc = 0; wtot = w[0]
        if gauss is not None:
            m_post, resid = gauss
        else:
            m_post, resid = recovery_fast(S, lam_post)
            for ww in w[1:]:
                lam_refit = score_fast(m_post, S)
                if not np.all(np.isfinite(lam_refit)):
                    break
                m_new, resid_new = recovery_fast(S, lam_refit + ww * lam_lik)
                if resid_new < resid and np.all(np.isfinite(m_new)):
                    m_post, resid, acc, wtot = m_new, resid_new, acc + 1, wtot + ww
                else:
                    break
        accepted.append(acc); wsum.append(wtot)
        shift = np.array([m_post[idx_map[unit_vec(n, d)]] for d in range(n)])
        mu = mu + shift
        m_z = recenter_posterior(m_post, indices, idx_map, shift, S["r"])
        _, Ppost = cov_from_moments(m_post, S)
        mus.append(mu.copy()); Ps.append(Ppost)
        lam = score_fast(m_z, S)
        if not (np.all(np.isfinite(m_z)) and np.all(np.isfinite(mu))):
            raise RuntimeError(f"SKF blowup step {step}")
    return dict(mu=np.array(mus), P=np.array(Ps),
                accepted=np.array(accepted), weight_sum=np.array(wsum))

def run_baseline(S, obs, kind):
    cfg = S["cfg"]; Nosc, n, C = S["Nosc"], S["n"], S["C"]
    Q_c = np.zeros((n, n))
    for i in range(Nosc):
        Q_c[Nosc + i, Nosc + i] = cfg["sigma"] ** 2
    R = cfg["Rvar"] * np.eye(len(S["obs_idx"]))
    if kind == "ekf":
        filt = EKF(lambda x: drift(x, cfg), lambda x: C @ x, Q_c, R,
                   S["x0_mean"], S["x0_cov"],
                   F_jac=lambda x: jac(x, cfg), H_jac=lambda x: C)
    else:
        filt = UKF(lambda x: drift(x, cfg), lambda x: C @ x, Q_c, R,
                   S["x0_mean"], S["x0_cov"], kappa=max(0.0, 3.0 - n))
    mus, Ps = [], []
    for step, y in enumerate(obs):
        filt.predict(DT_PRED, DT_ODE)
        if not (cfg["every2"] and step % 2 == 1):
            filt.update(y)
        mus.append(filt.x.copy()); Ps.append(filt.P.copy())
        if not np.all(np.isfinite(filt.x)):
            raise RuntimeError(f"{kind} blowup step {step}")
    T = cfg["horizon"]
    return dict(mu=np.array(mus), P=np.array(Ps),
                accepted=np.zeros(T, dtype=int), weight_sum=np.ones(T))

def metrics(S, truth, out, upto=None):
    n = S["n"]; T = upto or S["cfg"]["horizon"]
    err = truth[1:T + 1] - out["mu"][:T]
    thr = chi2.ppf(0.90, n)
    nees, nees_clip, min_eig = [], [], []
    for t in range(T):
        P = (out["P"][t] + out["P"][t].T) / 2
        try:
            v = float(err[t] @ np.linalg.solve(P, err[t]))
            if not np.isfinite(v):
                v = np.nan
        except np.linalg.LinAlgError:
            v = np.nan
        nees.append(v)
        w, V = np.linalg.eigh(P)
        min_eig.append(float(w[0]))
        comp = V.T @ err[t]; keep = w > 0
        nees_clip.append(float(np.sum(comp[keep] ** 2 / w[keep])))
    nees = np.array(nees); min_eig = np.array(min_eig); nees_clip = np.array(nees_clip)
    psd = min_eig >= 0
    return dict(
        covA=float(np.mean(nees <= thr)),
        covB=float(np.mean((nees >= 0) & (nees <= thr))),
        psdonly=float(np.mean(nees[psd] <= thr)) if psd.any() else None,
        psdonly_num=int(np.sum(nees[psd] <= thr)), psdonly_den=int(np.sum(psd)),
        clip=float(np.mean(nees_clip <= thr)),
        nonpsd=float(np.mean(min_eig < 0)),
        rmse=float(np.mean(np.sqrt(np.mean(err ** 2, axis=1)))),
        nees_median=float(np.nanmedian(nees)),
        accepted_mean=float(np.mean(out["accepted"][:T])),
        weight_mean=float(np.mean(out["weight_sum"][:T])))

_CACHE = {}
def run_one(task):
    cell, seed, arm, tau, taus = task
    if cell not in _CACHE:
        _CACHE[cell] = setup(CELLS[cell])
    S = _CACHE[cell]
    truth, obs = gen_truth_obs(S, seed)
    fb0 = dict(FALLBACKS)
    t0 = time.time()
    try:
        if arm in WEIGHTS:
            out = run_skf(S, obs, weights=WEIGHTS[arm])
        elif arm == "tau":
            out = run_skf(S, obs, weights=(float(tau),))
        elif arm == "replay":
            out = run_skf(S, obs, taus=taus)
        elif arm == "predict":
            out = run_skf(S, obs, pred_only=True)
        else:
            out = run_baseline(S, obs, arm)
        m = metrics(S, truth, out)
        if S["cfg"]["horizon"] > 25:
            m25 = metrics(S, truth, out, upto=25)
            m.update({k + "25": v for k, v in m25.items()})
        m["weight_sum"] = [float(v) for v in out["weight_sum"]]
        m["blowup"] = False
    except Exception as e:
        m = dict(blowup=True, error=f"{type(e).__name__}: {e}")
    m.update(cell=cell, seed=seed, arm=arm, wall_s=time.time() - t0,
             closure_fallbacks=FALLBACKS["closure"] - fb0["closure"],
             recovery_fallbacks=FALLBACKS["recovery"] - fb0["recovery"])
    if arm == "tau":
        m["tau"] = float(tau)
    return m

def load_cell(cell):
    p = os.path.join(HERE, "results", f"{cell}.json")
    if os.path.exists(p):
        return json.load(open(p))
    return {}

def save_cell(cell, done):
    p = os.path.join(HERE, "results", f"{cell}.json")
    tmp = p + ".tmp"
    json.dump(done, open(tmp, "w"))
    os.replace(tmp, p)

def run_tasks(tasks, procs, label):
    """tasks grouped; checkpoint into per-cell files as results arrive."""
    from multiprocessing import Pool
    if not tasks:
        print(f"{label}: nothing to do", flush=True); return
    print(f"{label}: {len(tasks)} tasks, procs={procs}", flush=True)
    t0 = time.time(); stores = {}
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
            cell = r["cell"]
            if cell not in stores:
                stores[cell] = load_cell(cell)
            stores[cell][f"{r['arm']}|{r['seed']}"] = r
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                for c, d in stores.items():
                    save_cell(c, d)
                print(f"  {label} {i+1}/{len(tasks)} elapsed={time.time()-t0:.0f}s",
                      flush=True)
    for c, d in stores.items():
        save_cell(c, d)
    print(f"DONE {label} wall={time.time()-t0:.0f}s", flush=True)

def cell_tasks(cell, seeds, arms, done):
    tasks = []
    tau = None; replay_taus = {}
    if "tau" in arms or "replay" in arms:
        reuse = [done[k] for k in done if k.startswith("reuse|")
                 and not done[k].get("blowup")]
        have = {r["seed"] for r in reuse}
        if len(have & set(seeds)) < 100:
            raise RuntimeError(f"{cell}: tau/replay need reuse complete first")
        # reuse blowup seeds: tau from completed; replay only where weight
        # sequence exists (n reported in record)
        tau = 1.0 + float(np.mean([r["accepted_mean"] for r in reuse
                                   if r["seed"] in set(seeds)]))
        replay_taus = {r["seed"]: r["weight_sum"] for r in reuse}
        meta_p = os.path.join(HERE, "results", "cell_meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        meta.setdefault(cell, {})["tau"] = tau
        meta[cell]["tau_basis"] = "1+mean accepted reuse, same seeds"
        json.dump(meta, open(meta_p, "w"), indent=1)
        print(f"{cell}: tau={tau:.4f}", flush=True)
    for arm in arms:
        for s in seeds:
            if f"{arm}|{s}" in done:
                continue
            if arm == "replay" and s not in replay_taus:
                continue
            tasks.append((cell, s, arm, tau, replay_taus.get(s)))
    return tasks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--seeds", default="", help="override start:count")
    args = ap.parse_args()
    assert args.procs <= 2
    if args.pilot:
        plan = [("n6_q1q3", ["single", "reuse", "predict", "ekf", "ukf"]),
                ("n8_q1q3", ["single", "reuse", "predict", "ekf", "ukf"]),
                ("r4_n4", ["single", "reuse", "predict"]),
                ("grid_horizon100", ["single", "reuse", "ekf"])]
        for cell, arms in plan:
            done = load_cell(cell)
            seeds = list(range(3000, 3005))
            tasks = [(cell, s, a, None, None) for a in arms for s in seeds
                     if f"{a}|{s}" not in done]
            run_tasks(tasks, args.procs, f"pilot {cell}")
        # projections
        proj = {}
        for cell, arms in plan:
            done = load_cell(cell)
            per = {}
            for a in arms:
                ws = [done[k]["wall_s"] for k in done if k.startswith(a + "|")]
                per[a] = float(np.mean(ws)) if ws else None
            full_arms = CELLS[cell]["arms"]
            proxy = {"tau": "single", "replay": "single", "tempered": "reuse"}
            tot = 0.0
            for a in full_arms:
                src = proxy.get(a, a)
                tot += per.get(src) or per.get("single") or 0.0
            proj[cell] = dict(per_seed_s=per, projected_core_h=200 * tot / 3600,
                              full_arms=full_arms)
            print(cell, per, "projected core-h", round(proj[cell]["projected_core_h"], 2))
        json.dump(proj, open(os.path.join(HERE, "results", "timing_pilot.json"), "w"),
                  indent=1)
        return
    for cell in args.cells.split(","):
        cfg = CELLS[cell]
        if args.seeds:
            st, ct = [int(v) for v in args.seeds.split(":")]
            seeds = list(range(st, st + ct))
        else:
            st, ct = cfg["seeds"]; seeds = list(range(st, st + ct))
        arms = cfg["arms"]
        phase1 = [a for a in arms if a not in ("tau", "replay")]
        phase2 = [a for a in arms if a in ("tau", "replay")]
        # reuse first within phase1 for early tau availability / failures
        phase1.sort(key=lambda a: 0 if a == "reuse" else 1)
        done = load_cell(cell)
        run_tasks(cell_tasks(cell, seeds, phase1, done), args.procs, cell + " p1")
        if phase2:
            done = load_cell(cell)
            run_tasks(cell_tasks(cell, seeds, phase2, done), args.procs, cell + " p2")

if __name__ == "__main__":
    main()
