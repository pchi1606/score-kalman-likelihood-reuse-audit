#!/usr/bin/env python3
"""Validation gates per Tier-2 generator, run BEFORE filter arms.
Gate (pre-stated): one dt_pred predict step from (a) prior and (b) shifted
mean, same cov: |mean err| <= 0.05*sd_MC + 3*MC-SE per coord AND cov
relative Frobenius err <= 0.10 AND diag var rel err <= 0.15, vs 1e6-particle
Euler-Maruyama MC (dt=0.001). LG additionally vs exact Riccati discretisation
(cov relF <= 0.02). Full-horizon predict-only vs 5e4 MC (dt=0.002) is informational
only (closure error accumulates; not a gate). A failing cell is reported
not run; no silent tuning."""
import json, os
import numpy as np
from scipy.linalg import expm
import tier2 as T
from skf.numerics import score_match_precomp, raw_to_centered, \
    gaussian_raw_moments_diag

SHIFTS = {'duffing': np.array([-1.6, 0.5]), 'lorenz': np.array([2., -2., 3.]),
          'lv': np.array([-1.0, 0.8]), 'lg6': np.full(6, 0.5)}

def drift_vec(fam, sysd, X):
    if fam == 'duffing':
        return np.column_stack([X[:, 1],
                                X[:, 0] - X[:, 0]**3 - 0.3 * X[:, 1]])
    if fam == 'lorenz':
        return np.column_stack([10 * (X[:, 1] - X[:, 0]),
                                X[:, 0] * (28 - X[:, 2]) - X[:, 1],
                                X[:, 0] * X[:, 1] - 8/3 * X[:, 2]])
    if fam == 'lv':
        return np.column_stack([X[:, 0] - 0.5 * X[:, 0] * X[:, 1],
                                0.3 * X[:, 0] * X[:, 1] - 0.8 * X[:, 1]])
    return X @ sysd['A'].T  # lg6

def mc(fam, sysd, mean, cov, horizon, npart, seed, dt=0.001):
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(mean, cov, npart)
    sub = int(round(horizon / dt))
    for _ in range(sub):
        X = X + dt * drift_vec(fam, sysd, X) + \
            sysd['sigma'] * np.sqrt(dt) * rng.standard_normal(X.shape)
    return X.mean(0), np.cov(X.T), X.std(0) / np.sqrt(npart)

def gen_predict(S, mean, cov):
    mu = mean.copy()
    m_raw = gaussian_raw_moments_diag(S['indices'], S['idx_map'], mean,
                                      np.diag(cov))
    m_z = raw_to_centered(m_raw, S['indices'], S['idx_map'], S['n'], mu)
    lam, *_ = score_match_precomp(m_z, S['score_pre'])
    mu, m_z = T.predict_step(S, mu, m_z, lam)
    m1, P = T.cov_from_moments(S, m_z)
    return mu + m1, P

def main():
    ckpt = os.path.join(T.ROOT, 'results', 'validation.json')
    out = json.load(open(ckpt)) if os.path.exists(ckpt) else {}
    for cell in T.CELLS:
        if cell in out and 'gate_pass' in out[cell]:
            print(cell, 'cached GATE', out[cell]['gate_pass'], flush=True)
            continue
        S = T.setup(cell); sysd = S['sysd']
        fam = cell.split('_')[0]
        res = {'n': S['n'], 'r': S['r'], 'K': S['K'],
               'basis': len(S['sm_basis']), 'moments': len(S['indices']),
               'unclosed_unknowns': S['stein_pre']['n_unk'],
               'unclosed_degrees': sorted({sum(a) for a in
                                           S['stein_pre']['unclosed_list']}),
               'closure_rows': S['stein_pre']['n_rows']}
        gate = True
        for lab, mean in [('prior', sysd['x0_mean']),
                          ('shifted', sysd['x0_mean'] + SHIFTS[fam])]:
            gm, gP = gen_predict(S, mean, sysd['x0_cov'])
            mm, mP, se = mc(fam, sysd, mean, sysd['x0_cov'], sysd['dt_pred'],
                            1_000_000, seed=777)
            mean_err = np.abs(gm - mm)
            mean_tol = 0.05 * np.sqrt(np.diag(mP)) + 3 * se
            relF = float(np.linalg.norm(gP - mP) / np.linalg.norm(mP))
            diag_rel = float(np.max(np.abs(np.diag(gP) - np.diag(mP)) /
                                    np.diag(mP)))
            ok = bool(np.all(mean_err <= mean_tol) and relF <= 0.10
                      and diag_rel <= 0.15)
            gate &= ok
            res[lab] = dict(gen_mean=gm.tolist(), mc_mean=mm.tolist(),
                            mean_err=mean_err.tolist(),
                            mean_tol=mean_tol.tolist(),
                            cov_relF=relF, diag_var_rel=diag_rel, ok=ok)
            print(cell, lab, 'mean_err', np.round(mean_err, 4),
                  'tol', np.round(mean_tol, 4), f'relF={relF:.4f}',
                  f'diag={diag_rel:.4f}', 'OK' if ok else 'FAIL')
        if cell == 'lg6':
            A, dt = sysd['A'], sysd['dt_pred']
            Ad = expm(A * dt); Qc = np.diag(sysd['sigma']**2)
            M = expm(np.block([[-A, Qc], [np.zeros_like(A), A.T]]) * dt)
            Qd = M[:6, 6:] @ Ad.T
            exact_m = Ad @ sysd['x0_mean']
            exact_P = Ad @ sysd['x0_cov'] @ Ad.T + (Qd + Qd.T) / 2
            gm, gP = gen_predict(S, sysd['x0_mean'], sysd['x0_cov'])
            relF = float(np.linalg.norm(gP - exact_P) / np.linalg.norm(exact_P))
            merr = float(np.max(np.abs(gm - exact_m)))
            ok = bool(relF <= 0.02 and merr <= 0.01)
            gate &= ok
            res['riccati'] = dict(cov_relF=relF, mean_max_err=merr, ok=ok,
                                  eig_A_real=np.linalg.eigvals(A).real.tolist())
            print(cell, 'riccati relF', round(relF, 5), 'mean_err',
                  round(merr, 5), 'OK' if ok else 'FAIL')
        # informational full-horizon predict-only (closure accumulation)
        try:
            mu = sysd['x0_mean'].copy()
            m_z = raw_to_centered(S['m_raw0'], S['indices'], S['idx_map'],
                                  S['n'], mu)
            lam, *_ = score_match_precomp(m_z, S['score_pre'])
            for _ in range(sysd['steps']):
                mu, m_z = T.predict_step(S, mu, m_z, lam)
                lam, *_ = score_match_precomp(m_z, S['score_pre'])
            m1, P = T.cov_from_moments(S, m_z)
            mm, mP, _ = mc(fam, sysd, sysd['x0_mean'], sysd['x0_cov'],
                           sysd['dt_pred'] * sysd['steps'], 50_000, seed=778, dt=0.002)
            res['full_horizon_info'] = dict(
                gen_mean=(mu + m1).tolist(), mc_mean=mm.tolist(),
                cov_relF=float(np.linalg.norm(P - mP) / np.linalg.norm(mP)),
                gen_trace=float(np.trace(P)), mc_trace=float(np.trace(mP)))
            print(cell, 'full-horizon info cov_relF',
                  round(res['full_horizon_info']['cov_relF'], 3),
                  'trace gen/mc', round(np.trace(P), 2), round(np.trace(mP), 2))
        except Exception as e:
            res['full_horizon_info'] = dict(error=f'{type(e).__name__}: {e}')
            print(cell, 'full-horizon info ERROR', e)
        res['gate_pass'] = bool(gate)
        out[cell] = res
        json.dump(out, open(ckpt, 'w'), indent=1)
        print(cell, 'GATE', 'PASS' if gate else 'FAIL')
    json.dump(out, open(os.path.join(T.ROOT, 'results', 'validation.json'), 'w'),
              indent=1)
    print('saved results/validation.json')

if __name__ == '__main__':
    main()
