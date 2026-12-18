#!/usr/bin/env python3
"""Worker C remedies, n=4 oscillator primary (Tier 1 shipped driver via
exec/audit.py + fix2/audit2.py logic, read-only imports).
Eval seeds 3000-3199, tuning 4000-4099 disjoint. procs<=2.
In-loop arms (stored mu/P/truth per seed):
 single (1,), reuse (1,1,1,1), tempered (.25,.25,.25,.25),
 tau025 (.25,) equal-weight control, cavity, boost_b (tuning grid),
 pred (predict-only, Tier1 comparator for Tier3), plus boost_best on eval.
Cavity: reuse pass lam_refit - lam_lik + lam_lik = lam_refit (subtract
 previous likelihood contribution before re-adding the same likelihood;
 net effect is recovery of the refit alone, no extra likelihood weight),
 same accept-if-residual-falls rule, up to 3 passes.
Variance-boosted reuse (in spirit of Lei et al. multi-pass variance
 boosting, our operationalisation): before each refit pass, centre the
 recovered moments on the posterior shift, scale degree-d centred
 moments by b^(d/2) (variance x b, mean kept), convert back to the
 prediction frame, refit, add lam_lik; same acceptance rule.
Post-hoc arms are applied in analyze_remedies.py from stored P.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(ROOT, "..", ".."))
sys.path.insert(0, os.path.join(BASE, "exec"))
sys.path.insert(0, os.path.join(BASE, "fix2"))
import audit as A
import audit2 as A2
from experiments.coupled_oscillators import recenter_posterior, build_linear_matrix
from skf.numerics import (score_match_precomp, build_stein_factorization,
                          stein_closure_precomp, stein_recovery_precomp,
                          _gaussian_recovery, raw_to_centered as r2c,
                          centered_to_raw as c2r, unit_vec)

def run_variant(S, obs, mode, weights=(1.0,), boost=1.0):
    """mode: weights | cavity | boost | pred. Based on audit2.run_skf2."""
    N_osc, n, C = S['N_osc'], S['n'], S['C']
    indices, idx_map = S['indices'], S['idx_map']
    degs = np.array([sum(a) for a in indices], float)
    m_raw = S['m_raw0']
    mu = np.array([m_raw[idx_map[unit_vec(n, d)]] for d in range(n)])
    m_z = r2c(m_raw, indices, idx_map, n, mu)
    lam, *_ = score_match_precomp(m_z, S['score_pre'])
    R_inv = np.eye(len(S['obs_idx'])) / A.R_TRUE_VAR
    mus_p, Ps_p, mus, Ps, accepted, wsum = [], [], [], [], [], []
    for step in range(A.N_MEAS):
        y = obs[step]
        L = build_linear_matrix(N_osc, A.GAMMA, A.ALPHA, A.BETA, A.KAPPA,
                                A.SIGMA, mu, indices, idx_map, n)
        if S['kq']:
            L = L + sparse.csr_matrix(
                ([c for _, _, c in S['kq']],
                 ([a for a, _, _ in S['kq']], [b for _, b, _ in S['kq']])),
                shape=(len(indices), len(indices)))
        fact = build_stein_factorization(S['stein_pre'], lam, dense_threshold=1500)
        for _ in range(int(A.DT_PRED / A.DT_ODE)):
            sol = stein_closure_precomp(m_z, S['stein_pre'], fact)
            dm = L.dot(m_z)
            np.add.at(dm, S['unc_rhs'], S['unc_cf'] * sol[S['unc_unk']])
            m_z = m_z + A.DT_ODE * dm
            mu = mu + A.DT_ODE * A.drift(mu, N_osc)
        lam, *_ = score_match_precomp(m_z, S['score_pre'])
        m1p, Pp, _ = A.cov_from_moments(m_z, S)
        mus_p.append(mu.copy()); Ps_p.append(Pp)
        if mode == 'pred':
            mus.append(mu.copy()); Ps.append(Pp)
            accepted.append(0); wsum.append(0.0)
            continue
        y_z = y - C @ mu
        Q_z = C.T @ R_inv @ C; eta = C.T @ R_inv @ y_z
        lam_lik = np.zeros(len(S['sm_basis'])); bm = S['basis_map']
        for i in range(n):
            ei = unit_vec(n, i)
            if ei in bm: lam_lik[bm[ei]] = -eta[i]
            eii = unit_vec(n, i, 2)
            if eii in bm: lam_lik[bm[eii]] = Q_z[i, i] / 2
            for j2 in range(i + 1, n):
                eij = [0] * n; eij[i] = 1; eij[j2] = 1; eij = tuple(eij)
                if eij in bm: lam_lik[bm[eij]] = Q_z[i, j2]
        w0 = weights[0]
        lam_post = lam + w0 * lam_lik
        gauss = _gaussian_recovery(lam_post, S['score_pre']["basis"],
                                   S['rec_pre']["indices"], n)
        acc = 0; wtot = w0
        if gauss is not None:
            m_post, resid = gauss
        else:
            m_post, _, _, _, resid = stein_recovery_precomp(
                lam_post, S['rec_pre'], dense_threshold=1000, atol=1e-8, btol=1e-8)
            passes = weights[1:] if mode == 'weights' else (1.0, 1.0, 1.0)
            for w in passes:
                m_in = m_post
                if mode == 'boost':
                    shift0 = np.array([m_post[idx_map[unit_vec(n, d)]]
                                       for d in range(n)])
                    m_c = r2c(m_post, indices, idx_map, n, shift0)
                    m_c = m_c * (boost ** (degs / 2.0))
                    m_c[idx_map[tuple([0] * n)]] = 1.0
                    m_in = c2r(m_c, indices, idx_map, n, shift0)
                lam_refit, *_ = score_match_precomp(m_in, S['score_pre'])
                if not np.all(np.isfinite(lam_refit)):
                    break
                if mode == 'cavity':
                    lam_new = lam_refit - lam_lik + lam_lik
                    w_add = 0.0
                elif mode == 'boost':
                    lam_new = lam_refit + lam_lik
                    w_add = 1.0
                else:
                    lam_new = lam_refit + w * lam_lik
                    w_add = w
                m_new, _, _, _, resid_new = stein_recovery_precomp(
                    lam_new, S['rec_pre'], dense_threshold=1000,
                    atol=1e-8, btol=1e-8)
                if resid_new < resid and np.all(np.isfinite(m_new)):
                    m_post, resid, acc, wtot = m_new, resid_new, acc + 1, wtot + w_add
                else:
                    break
        accepted.append(acc); wsum.append(wtot)
        shift = np.array([m_post[idx_map[unit_vec(n, d)]] for d in range(n)])
        mu = mu + shift
        m_z = recenter_posterior(m_post, indices, idx_map, shift, S['r'])
        _, Ppost, _ = A.cov_from_moments(m_post, S)
        mus.append(mu.copy()); Ps.append(Ppost)
        lam, *_ = score_match_precomp(m_z, S['score_pre'])
        if not np.all(np.isfinite(m_z)):
            raise RuntimeError(f"SKF blowup step {step}")
    return dict(mu=np.array(mus), P=np.array(Ps),
                mu_pred=np.array(mus_p), P_pred=np.array(Ps_p),
                accepted=np.array(accepted), weight=np.array(wsum))

ARMS = {
    'single': ('weights', (1.0,), 1.0),
    'reuse': ('weights', (1.0, 1.0, 1.0, 1.0), 1.0),
    'tempered': ('weights', (0.25, 0.25, 0.25, 0.25), 1.0),
    'tau025': ('weights', (0.25,), 1.0),
    'cavity': ('cavity', (1.0,), 1.0),
    'pred': ('pred', (0.0,), 1.0),
}
BOOST_GRID = [1.25, 1.5, 2.0, 3.0, 5.0, 8.0]

def arm_spec(name):
    if name in ARMS:
        return ARMS[name]
    if name.startswith('boost'):
        return ('boost', (1.0,), float(name[5:]))
    raise ValueError(name)

_S = None
def run_one(task):
    seed, arm = task
    global _S
    A.BETA = 0.6
    if _S is None:
        _S = A2.get_setup(False)
    S = _S
    truth, obs = A.gen_truth_obs(S, seed, 'C0', stochastic=True)
    mode, weights, boost = arm_spec(arm)
    t0 = time.time()
    try:
        out = run_variant(S, obs, mode, weights, boost)
        return dict(seed=seed, arm=arm, ok=True, wall_s=time.time() - t0,
                    truth=truth[1:], mu=out['mu'], P=out['P'],
                    mu_pred=out['mu_pred'], P_pred=out['P_pred'],
                    accepted=out['accepted'], weight=out['weight'])
    except Exception as e:
        return dict(seed=seed, arm=arm, ok=False, wall_s=time.time() - t0,
                    error=f"{type(e).__name__}: {e}", truth=truth[1:])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', required=True, choices=['tuning', 'eval'])
    ap.add_argument('--arms', required=True)
    ap.add_argument('--procs', type=int, default=2)
    args = ap.parse_args()
    assert args.procs <= 2
    seeds = list(range(4000, 4100)) if args.block == 'tuning' else list(range(3000, 3200))
    arms = args.arms.split(',')
    outdir = os.path.join(ROOT, 'results')
    os.makedirs(outdir, exist_ok=True)
    for arm in arms:
        path = os.path.join(outdir, f"tier1_{args.block}_{arm}.npz")
        if os.path.exists(path):
            print(f"skip existing {path}", flush=True); continue
        tasks = [(s, arm) for s in seeds]
        t0 = time.time(); res = []
        from multiprocessing import Pool
        with Pool(args.procs) as pool:
            for r in pool.imap_unordered(run_one, tasks):
                res.append(r)
        res.sort(key=lambda r: r['seed'])
        ok = [r for r in res if r['ok']]
        fail = [dict(seed=r['seed'], error=r['error']) for r in res if not r['ok']]
        np.savez_compressed(
            path, seeds=np.array([r['seed'] for r in ok]),
            truth=np.array([r['truth'] for r in ok]),
            mu=np.array([r['mu'] for r in ok]), P=np.array([r['P'] for r in ok]),
            mu_pred=np.array([r['mu_pred'] for r in ok]),
            P_pred=np.array([r['P_pred'] for r in ok]),
            accepted=np.array([r['accepted'] for r in ok]),
            weight=np.array([r['weight'] for r in ok]),
            failures=json.dumps(fail),
            wall_s=np.array([r['wall_s'] for r in ok]))
        print(f"{args.block} {arm}: ok={len(ok)}/{len(seeds)} fail={len(fail)} "
              f"wall={time.time()-t0:.0f}s mean_arm_s={np.mean([r['wall_s'] for r in ok]):.2f}",
              flush=True)

if __name__ == '__main__':
    main()
