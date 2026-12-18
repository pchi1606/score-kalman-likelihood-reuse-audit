"""Shared metrics: CovA/CovB/PSDonly/clipped/nonPSD/RMSE, pooled over steps.
CovA: raw NEES<=thr90 (negative NEES counts covered).
CovB: 0<=raw NEES<=thr90. PSDonly: per-seed mean of raw-NEES<=thr among
steps with min eig>=0 (seeds with >=1 such step), pooled also stored.
Clipped: eig clip at 0, pseudoinverse NEES on retained subspace <=thr.
RMSE pooled sqrt(mean err^2). n=4, thr=chi2.ppf(.90,4)."""
import numpy as np
from scipy.stats import chi2
THR90 = float(chi2.ppf(0.90, 4))

def nees_all(err, P):
    """err (S,T,n), P (S,T,n,n) -> raw nees, clip nees, min_eig (S,T)."""
    S, T, n = err.shape
    nees = np.full((S, T), np.nan); clip = np.full((S, T), np.nan)
    mineig = np.full((S, T), np.nan)
    for s in range(S):
        for t in range(T):
            p = (P[s, t] + P[s, t].T) / 2
            w, V = np.linalg.eigh(p)
            mineig[s, t] = w[0]
            comp = V.T @ err[s, t]
            # singular P (e.g. nearest-PSD): NEES by pseudoinverse,
            # eigenvalues at rounding scale relative to w_max dropped;
            # otherwise reconstruction rounding (~1e-14) dominates NEES
            tol = 1e-12 * max(w[-1], 0.0)
            keep = w > tol
            clip[s, t] = np.sum(comp[keep] ** 2 / w[keep]) if keep.any() else np.inf
            nz = np.abs(w) > tol
            nees[s, t] = np.sum(comp[nz] ** 2 / w[nz])
    return nees, clip, mineig

def summarize(err, P, accepted=None, weight=None):
    nees, clip, mineig = nees_all(err, P)
    # PSD mask at relative rounding tolerance (strict zero-tol counts
    # reconstruction rounding on singular transformed P as non-PSD);
    # strict version stored separately for v17 comparability
    psd = mineig >= -1e-10*np.maximum(np.trace(P,axis1=2,axis2=3),1.0)
    psd_strict = mineig >= 0
    covA = float(np.mean(nees <= THR90))
    covB = float(np.mean((nees >= 0) & (nees <= THR90)))
    per_seed = []
    for s in range(err.shape[0]):
        if psd[s].any():
            per_seed.append(np.mean(nees[s][psd[s]] <= THR90))
    out = dict(
        n_seeds=int(err.shape[0]), n_steps=int(err.shape[0] * err.shape[1]),
        CovA=covA, CovB=covB,
        PSDonly=float(np.mean(per_seed)) if per_seed else None,
        PSDonly_seeds=len(per_seed),
        PSDonly_pooled=float(np.mean(nees[psd] <= THR90)) if psd.any() else None,
        PSDonly_strict_pooled=float(np.mean(nees[psd_strict] <= THR90)) if psd_strict.any() else None,
        clipped=float(np.mean(clip <= THR90)),
        nonPSD=float(np.mean(mineig < 0)),
        nonPSD_rel=float(np.mean(mineig < -1e-10*np.maximum(np.trace(P,axis1=2,axis2=3),1.0))),
        negNEES=float(np.mean(nees < 0)),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        trace_P=float(np.mean(np.trace(P, axis1=2, axis2=3))),
        min_eig_median=float(np.median(mineig)),
        nees_median=float(np.nanmedian(nees)),
    )
    if accepted is not None:
        out['accepted_mean'] = float(np.mean(accepted))
    if weight is not None:
        out['weight_mean'] = float(np.mean(weight))
    return out

def transform_P(P, kind, param=1.0):
    """Post-hoc covariance transforms, mean kept. kind: inflate cP;
    floor eig at eps; psd_inflate clip eig at 0 then cP."""
    S, T, n, _ = P.shape
    out = np.empty_like(P)
    for s in range(S):
        for t in range(T):
            p = (P[s, t] + P[s, t].T) / 2
            if kind == 'inflate':
                out[s, t] = param * p
            elif kind in ('floor', 'psd_inflate'):
                w, V = np.linalg.eigh(p)
                if kind == 'floor':
                    w2 = np.maximum(w, param)
                else:
                    w2 = param * np.maximum(w, 0.0)
                out[s, t] = (V * w2) @ V.T
            else:
                raise ValueError(kind)
    return out
