#!/usr/bin/env python3
"""Tier 3 bounded independent reimplementation, from equations.
No companion imports. Solver choices differing from Tier 1 shipped code:
 - score fit: dense np.linalg.lstsq on A lam = b, rcond=1e-6
   (Tier 1: Jacobi-scaled Cholesky + iterative refinement, rcond=1e-10)
 - Stein recovery: dense lstsq assembled directly from the Stein
   identity rows, rcond=1e-8 (Tier 1 dense lstsq rcond=1e-10 via
   precomputed structure)
 - Stein closure (predict): dense lstsq via pinv(rcond=1e-8) of the
   closure matrix, assembled once per predict interval (lam fixed)
   (Tier 1: QR of active rows, triangular solve / lstsq fallback 1e-8)
 - predict: coupled RK4 on (centred moments, mu), dt=0.005, drift
   linearisation rebuilt at current mu each stage (Tier 1: Euler,
   linear matrix built at interval-start mu)
 - exact Gaussian initial centred moments (Wick) (Tier 1: 2M-sample MC)
 - corrected coupling: self term -kappa*n_neighbours multiplies the
   own-position shift alpha-e_{N+j}+e_j (Tier 1 shipped: diagonal)
Retained conventions (stated, for agreement comparison): r=3, K=4;
likelihood lambda construction; reuse accept-if-residual-falls, up to
3 extra passes; r>2 recentring zeroes first moments and keeps higher
moments (shipped convention); r=2 proper recentring; covariance
E[zz^T]-shift shift^T; mu follows drift(mu) in predict.
Equations:
 score matching A_{a,b}=sum_i a_i b_i m_{a+b-2e_i},
   b_a=sum_i a_i(a_i-1) m_{a-2e_i}, solve A lam=b (constant removed).
 Stein identity rows (beta,i): sum_a lam_a a_i m_{a+beta-e_i}
   = beta_i m_{beta-e_i}; terms of degree>K dropped in recovery,
   degree K+1 terms are closure unknowns in predict.
 Moment ODE: d/dt E[z^alpha]=sum_i alpha_i E[z^{alpha-e_i} drift_i(z)]
   + (sigma^2/2) sum_{velocity i} alpha_i(alpha_i-1)E[z^{alpha-2e_i}],
   drift_i(z)=f_i(mu+z)-f_i(mu) as a polynomial in z.
"""
import itertools
import numpy as np
from math import comb

GAMMA, ALPHA, KAPPA, SIGMA = 0.3, 1.0, 0.3, 0.4
DT_PRED, DT_ODE, N_MEAS, R_VAR = 0.15, 0.005, 25, 0.3 ** 2
INIT_Q = [0.3, -0.2]
SCORE_RCOND = 1e-6
STEIN_RCOND = 1e-8

def enum_indices(n, max_deg):
    out = []
    for deg in range(max_deg + 1):
        for combo in itertools.combinations_with_replacement(range(n), deg):
            a = [0] * n
            for d in combo:
                a[d] += 1
            out.append(tuple(a))
    return out

def unit(n, i, p=1):
    e = [0] * n; e[i] = p; return tuple(e)

def drift(x, beta, N_osc=2):
    d = np.zeros_like(x); q, p = x[:N_osc], x[N_osc:]
    d[:N_osc] = p
    for j in range(N_osc):
        d[N_osc + j] = -GAMMA * p[j] - ALPHA * q[j] - beta * q[j] ** 2
        if j > 0: d[N_osc + j] += KAPPA * (q[j - 1] - q[j])
        if j < N_osc - 1: d[N_osc + j] += KAPPA * (q[j + 1] - q[j])
    return d

class Tier3:
    def __init__(self, r=3, beta=0.6, N_osc=2):
        self.r, self.beta, self.N_osc = r, beta, N_osc
        self.n = 2 * N_osc
        self.K = 2 * r - 2
        self.basis = enum_indices(self.n, r)
        self.indices = enum_indices(self.n, self.K)
        self.idx = {a: i for i, a in enumerate(self.indices)}
        self.bmap = {a: i for i, a in enumerate(self.basis)}
        self.x0_mean = np.zeros(self.n); self.x0_mean[:N_osc] = INIT_Q[:N_osc]
        self.x0_cov = 0.15 ** 2 * np.eye(self.n)
        self.C = np.zeros((1, self.n)); self.C[0, 0] = 1.0
        # closure unknowns: degree K+1 indices reachable from quadratic term
        targets = set()
        for al in self.indices:
            for j in range(N_osc):
                i = N_osc + j
                if al[i] == 0: continue
                g = list(al); g[i] -= 1; g[j] += 2; g = tuple(g)
                if sum(g) == self.K + 1:
                    targets.add(g)
        self.unc = sorted(targets)
        self.unc_map = {g: i for i, g in enumerate(self.unc)}
        self._closure_structure()
        self._recovery_structure()
        self._vector_structures()

    def _vector_structures(self):
        """Structural index arrays for vectorised assembly of the same
        equations (solver choices unchanged)."""
        n, N = self.n, self.N_osc
        # score fit entries
        a_r,a_c,a_m,a_cf,b_r,b_m,b_cf=[],[],[],[],[],[],[]
        for ii,al in enumerate(self.basis):
            for i in range(n):
                if al[i]>=2:
                    g=list(al); g[i]-=2; g=tuple(g)
                    if g in self.idx:
                        b_r.append(ii); b_m.append(self.idx[g]); b_cf.append(al[i]*(al[i]-1))
                if al[i]<1: continue
                for jj,be in enumerate(self.basis):
                    if be[i]<1: continue
                    g=tuple(al[k]+be[k]-(2 if k==i else 0) for k in range(n))
                    if g in self.idx:
                        a_r.append(ii); a_c.append(jj); a_m.append(self.idx[g]); a_cf.append(al[i]*be[i])
        self.sf=(np.array(a_r),np.array(a_c),np.array(a_m),np.array(a_cf,float),
                 np.array(b_r),np.array(b_m),np.array(b_cf,float))
        self.sf_keep=np.array([i for i,a in enumerate(self.basis) if sum(a)>0])
        # recovery entries
        r_r,r_c,r_aa,r_cf,rhs_lam_r,rhs_lam_aa,rhs_lam_cf=[],[],[],[],[],[],[]
        base_r,base_c,base_cf,rhs_base=np.zeros(len(self.rec_rows)),np.zeros(len(self.rec_rows),int),np.zeros(len(self.rec_rows)),np.zeros(len(self.rec_rows))
        for ri,(bc,bcf,entries,rb,rhs_lam) in enumerate(self.rec_rows):
            base_r[ri]=ri; base_c[ri]=max(bc,0); base_cf[ri]=bcf if bc>=0 else 0.0; rhs_base[ri]=rb
            for col,aa,cf in entries:
                r_r.append(ri); r_c.append(col); r_aa.append(aa); r_cf.append(cf)
            for aa,cf in rhs_lam:
                rhs_lam_r.append(ri); rhs_lam_aa.append(aa); rhs_lam_cf.append(cf)
        self.rec=(np.array(r_r),np.array(r_c),np.array(r_aa),np.array(r_cf),
                  np.array(rhs_lam_r),np.array(rhs_lam_aa),np.array(rhs_lam_cf),
                  base_c,base_cf,rhs_base)
        # closure entries
        c_r,c_c,c_aa,c_cf,corr_r,corr_aa,corr_m,corr_cf,cc_r,cc_aa,cc_cf=[],[],[],[],[],[],[],[],[],[],[]
        clo_base_idx=np.zeros(len(self.clo_rows),int); clo_base_cf=np.zeros(len(self.clo_rows))
        for ri,(entries,bm_idx,bm_cf,corr,const_corr) in enumerate(self.clo_rows):
            clo_base_idx[ri]=max(bm_idx,0); clo_base_cf[ri]=bm_cf
            self._clo_bm_missing = getattr(self,'_clo_bm_missing',[])
            if bm_idx<0: self._clo_bm_missing.append(ri)
            for col,aa,cf in entries:
                c_r.append(ri); c_c.append(col); c_aa.append(aa); c_cf.append(cf)
            for aa,midx,cf in corr:
                corr_r.append(ri); corr_aa.append(aa); corr_m.append(midx); corr_cf.append(cf)
            for aa,cf in const_corr:
                cc_r.append(ri); cc_aa.append(aa); cc_cf.append(cf)
        self.clo=(np.array(c_r),np.array(c_c),np.array(c_aa),np.array(c_cf),
                  np.array(corr_r),np.array(corr_aa),np.array(corr_m),np.array(corr_cf),
                  np.array(cc_r),np.array(cc_aa),np.array(cc_cf),clo_base_idx,clo_base_cf)
        # moment RHS entries: dm[row] += coeff * (mu_factor) * m_ext[col]
        # m_ext = [m (len indices), unc]; coeff kinds: const, or const*mu_j
        # stored as coeff and mu_j index (-1 = none); the -(alpha+2 beta mu_j)
        # term splits into const part and mu part.
        e_r,e_c,e_cf,e_mu=[],[],[],[]
        n_mom=len(self.indices)
        def col_of(g):
            if g in self.idx: return self.idx[g]
            if g in self.unc_map: return n_mom+self.unc_map[g]
            return -1
        for ii,al in enumerate(self.indices):
            for i in range(n):
                ai=al[i]
                if ai==0: continue
                base=list(al); base[i]-=1
                if i<N:
                    terms=[(1.0,unit(n,N+i),-1)]
                else:
                    j=i-N; nn=(1 if j>0 else 0)+(1 if j<N-1 else 0)
                    terms=[(-GAMMA,unit(n,i),-1),(-ALPHA,unit(n,j),-1),
                           (-2*self.beta,unit(n,j),j),(-self.beta,unit(n,j,2),-1),
                           (-KAPPA*nn,unit(n,j),-1)]
                    if j>0: terms.append((KAPPA,unit(n,j-1),-1))
                    if j<N-1: terms.append((KAPPA,unit(n,j+1),-1))
                for cf,exp,mu_j in terms:
                    if cf==0.0: continue
                    g=tuple(base[k]+exp[k] for k in range(n))
                    col=col_of(g)
                    if col>=0:
                        e_r.append(ii); e_c.append(col); e_cf.append(ai*cf); e_mu.append(mu_j)
                if i>=N and ai>=2:
                    g=list(al); g[i]-=2; col=col_of(tuple(g))
                    if col>=0:
                        e_r.append(ii); e_c.append(col)
                        e_cf.append((SIGMA**2/2)*ai*(ai-1)); e_mu.append(-1)
        self.rhs_e=(np.array(e_r),np.array(e_c),np.array(e_cf),np.array(e_mu))

    # ---------- exact Gaussian centred moments (Wick) ----------
    def gauss_centered_moments(self, P):
        m = np.zeros(len(self.indices))
        for ii, al in enumerate(self.indices):
            axes = [d for d in range(self.n) for _ in range(al[d])]
            if len(axes) == 0:
                m[ii] = 1.0; continue
            if len(axes) % 2 == 1:
                m[ii] = 0.0; continue
            def pairings(lst):
                if not lst:
                    yield []; return
                a = lst[0]
                for k in range(1, len(lst)):
                    rest = lst[1:k] + lst[k + 1:]
                    for rp in pairings(rest):
                        yield [(a, lst[k])] + rp
            m[ii] = sum(np.prod([P[a, b] for a, b in pr])
                        for pr in pairings(axes))
        return m

    # ---------- score fit: dense lstsq, rcond 1e-6 ----------
    def score_fit(self, m):
        a_r,a_c,a_m,a_cf,b_r,b_m,b_cf=self.sf
        M=len(self.basis)
        A=np.zeros((M,M)); b=np.zeros(M)
        np.add.at(A,(a_r,a_c),a_cf*m[a_m])
        np.add.at(b,b_r,b_cf*m[b_m])
        keep=self.sf_keep
        lam_nc,*_=np.linalg.lstsq(A[np.ix_(keep,keep)],b[keep],rcond=SCORE_RCOND)
        lam=np.zeros(M); lam[keep]=lam_nc
        return lam

    def _recovery_structure(self):
        # rows (beta,i); unknowns moments deg>=1; entries lam-dependent
        self.unk = [g for g in self.indices if sum(g) >= 1]
        self.unk_map = {g: i for i, g in enumerate(self.unk)}
        rows = []  # (base_col, base_coeff, [(col,basis_aa,coeff)], rhs_base, [(aa,coeff)] rhs_lam)
        for beta in self.indices:
            if sum(beta) < 1: continue
            for i in range(self.n):
                if beta[i] < 1: continue
                bm = list(beta); bm[i] -= 1; bm = tuple(bm)
                base_col, base_coeff, rhs_base = -1, 0.0, 0.0
                if sum(bm) > 0:
                    base_col, base_coeff = self.unk_map[bm], -float(beta[i])
                else:
                    rhs_base = float(beta[i])
                entries, rhs_lam = [], []
                for aa, al in enumerate(self.basis):
                    if al[i] == 0: continue
                    g = tuple(al[k] + beta[k] - (1 if k == i else 0)
                              for k in range(self.n))
                    if sum(g) == 0:
                        rhs_lam.append((aa, float(al[i])))
                    elif g in self.unk_map:
                        entries.append((self.unk_map[g], aa, float(al[i])))
                rows.append((base_col, base_coeff, entries, rhs_base, rhs_lam))
        self.rec_rows = rows

    def gaussian_recovery(self, lam):
        if self.r != 2:
            return None
        n = self.n
        eta = np.array([-lam[self.bmap[unit(n, i)]] for i in range(n)])
        Q = np.zeros((n, n))
        for i in range(n):
            Q[i, i] = 2.0 * lam[self.bmap[unit(n, i, 2)]]
            for j in range(i):
                a = tuple(int(k == i or k == j) for k in range(n))
                Q[i, j] = Q[j, i] = lam[self.bmap[a]]
        try:
            np.linalg.cholesky(Q)
        except np.linalg.LinAlgError:
            return None
        sol = np.linalg.solve(Q, np.column_stack([eta, np.eye(n)]))
        mean, cov = sol[:, 0], sol[:, 1:]
        second = cov + np.outer(mean, mean)
        m = np.ones(len(self.indices))
        for k, al in enumerate(self.indices):
            axes = [d for d in range(n) for _ in range(al[d])]
            if len(axes) == 1: m[k] = mean[axes[0]]
            elif len(axes) == 2: m[k] = second[axes[0], axes[1]]
        return m, float(np.linalg.norm(Q @ sol - np.column_stack([eta, np.eye(n)])))

    def stein_recovery(self, lam):
        g=self.gaussian_recovery(lam)
        if g is not None:
            return g
        r_r,r_c,r_aa,r_cf,rl_r,rl_aa,rl_cf,base_c,base_cf,rhs_base=self.rec
        A=np.zeros((len(self.rec_rows),len(self.unk)))
        np.add.at(A,(np.arange(len(self.rec_rows)),base_c),base_cf)
        np.add.at(A,(r_r,r_c),lam[r_aa]*r_cf)
        rhs=rhs_base.copy()
        if len(rl_r): np.add.at(rhs,rl_r,-lam[rl_aa]*rl_cf)
        sol,*_=np.linalg.lstsq(A,rhs,rcond=STEIN_RCOND)
        resid=float(np.linalg.norm(A@sol-rhs))
        m=np.zeros(len(self.indices))
        m[self.idx[tuple([0]*self.n)]]=1.0
        for gg,j in self.unk_map.items():
            m[self.idx[gg]]=sol[j]
        return m,resid

    def _closure_structure(self):
        rows = []  # (entries [(col,aa,coeff)], rhs_base_midx, rhs_base_coeff, corr [(aa,midx,coeff)], const_corr [(aa,coeff)])
        for beta in self.indices:
            if sum(beta) < 1: continue
            for i in range(self.n):
                if beta[i] < 1: continue
                bm = list(beta); bm[i] -= 1; bm = tuple(bm)
                entries, corr, const_corr = [], [], []
                for aa, al in enumerate(self.basis):
                    if al[i] == 0: continue
                    g = tuple(al[k] + beta[k] - (1 if k == i else 0)
                              for k in range(self.n))
                    if sum(g) == self.K + 1 and g in self.unc_map:
                        entries.append((self.unc_map[g], aa, float(al[i])))
                    elif sum(g) <= self.K and g in self.idx:
                        corr.append((aa, self.idx[g], float(al[i])))
                    elif sum(g) == 0:
                        const_corr.append((aa, float(al[i])))
                if not entries:
                    continue
                rows.append((entries, self.idx.get(bm, -1), float(beta[i]),
                             corr, const_corr))
        self.clo_rows = rows

    def closure_pinv(self, lam):
        if not self.unc:
            return None
        c_r,c_c,c_aa,c_cf=self.clo[:4]
        A=np.zeros((len(self.clo_rows),len(self.unc)))
        np.add.at(A,(c_r,c_c),lam[c_aa]*c_cf)
        return np.linalg.pinv(A,rcond=STEIN_RCOND)

    def closure_solve(self, m, lam, pinv):
        if pinv is None:
            return np.zeros(0)
        (_r,_c,_aa,_cf,corr_r,corr_aa,corr_m,corr_cf,
         cc_r,cc_aa,cc_cf,base_idx,base_cf)=self.clo
        rhs=base_cf*m[base_idx]
        for ri in getattr(self,'_clo_bm_missing',[]):
            rhs[ri]=base_cf[ri]*1.0
        if len(corr_r): np.add.at(rhs,corr_r,-lam[corr_aa]*corr_cf*m[corr_m])
        if len(cc_r): np.add.at(rhs,cc_r,-lam[cc_aa]*cc_cf)
        return pinv@rhs

    def moment_rhs(self, m, mu, lam, pinv):
        unc_vals=self.closure_solve(m,lam,pinv)
        m_ext=np.concatenate([m,unc_vals]) if len(unc_vals) else m
        e_r,e_c,e_cf,e_mu=self.rhs_e
        vals=e_cf*m_ext[e_c]
        mask=e_mu>=0
        if mask.any():
            vals=vals.copy(); vals[mask]*=mu[e_mu[mask]]
        dm=np.zeros(len(self.indices))
        np.add.at(dm,e_r,vals)
        return dm

    def predict(self, m, mu, lam):
        pinv = self.closure_pinv(lam)
        steps = int(round(DT_PRED / DT_ODE))
        for _ in range(steps):
            def f(m_, mu_):
                return self.moment_rhs(m_, mu_, lam, pinv), drift(mu_, self.beta, self.N_osc)
            k1m, k1u = f(m, mu)
            k2m, k2u = f(m + DT_ODE / 2 * k1m, mu + DT_ODE / 2 * k1u)
            k3m, k3u = f(m + DT_ODE / 2 * k2m, mu + DT_ODE / 2 * k2u)
            k4m, k4u = f(m + DT_ODE * k3m, mu + DT_ODE * k3u)
            m = m + DT_ODE / 6 * (k1m + 2 * k2m + 2 * k3m + k4m)
            mu = mu + DT_ODE / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        return m, mu

    def cov_from(self, m):
        n = self.n
        m1 = np.array([m[self.idx[unit(n, d)]] for d in range(n)])
        P = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                a = [0] * n; a[i] += 1; a[j] += 1
                P[i, j] = m[self.idx[tuple(a)]]
        return m1, P - np.outer(m1, m1)

    def recenter(self, m_post, shift):
        if self.r == 2:
            # proper: E[(z-shift)^alpha] from E[z^beta]
            out = np.zeros(len(self.indices))
            for ii, al in enumerate(self.indices):
                val = 0.0
                for ks in itertools.product(*[range(a + 1) for a in al]):
                    cf = 1.0
                    for d in range(self.n):
                        cf *= comb(al[d], ks[d]) * (-shift[d]) ** (al[d] - ks[d])
                    if ks in self.idx:
                        val += cf * m_post[self.idx[ks]]
                out[ii] = val
            return out
        out = m_post.copy()
        for d in range(self.n):
            out[self.idx[unit(self.n, d)]] = 0.0
        return out

    def run(self, obs, n_refine=0, pred_only=False):
        n, C = self.n, self.C
        mu = self.x0_mean.copy()
        m_z = self.gauss_centered_moments(self.x0_cov)
        lam = self.score_fit(m_z)
        mus_p, Ps_p, mus, Ps, accepted, weights = [], [], [], [], [], []
        for step in range(N_MEAS):
            m_z, mu = self.predict(m_z, mu, lam)
            lam = self.score_fit(m_z)
            _m1, Pp = self.cov_from(m_z)
            mus_p.append(mu.copy()); Ps_p.append(Pp)
            if pred_only:
                mus.append(mu.copy()); Ps.append(Pp)
                accepted.append(0); weights.append(0.0)
                continue
            y = obs[step]
            eta = C.T @ ((y - C @ mu) / R_VAR)
            Qz = C.T @ C / R_VAR
            lam_lik = np.zeros(len(self.basis))
            for i in range(n):
                lam_lik[self.bmap[unit(n, i)]] = -eta[i]
                lam_lik[self.bmap[unit(n, i, 2)]] = Qz[i, i] / 2
                for j in range(i + 1, n):
                    a = [0] * n; a[i] = 1; a[j] = 1
                    lam_lik[self.bmap[tuple(a)]] = Qz[i, j]
            m_post, resid = self.stein_recovery(lam + lam_lik)
            acc = 0; wtot = 1.0
            # Gaussian branch (r=2): no extra pass, as Tier 1
            if self.gaussian_recovery(lam + lam_lik) is None:
                for _ in range(n_refine):
                    lam_refit = self.score_fit(m_post)
                    if not np.all(np.isfinite(lam_refit)): break
                    m_new, resid_new = self.stein_recovery(lam_refit + lam_lik)
                    if resid_new < resid and np.all(np.isfinite(m_new)):
                        m_post, resid, acc, wtot = m_new, resid_new, acc + 1, wtot + 1.0
                    else:
                        break
            accepted.append(acc); weights.append(wtot)
            shift, Ppost = self.cov_from(m_post)
            mu = mu + shift
            m_z = self.recenter(m_post, shift)
            mus.append(mu.copy()); Ps.append(Ppost)
            lam = self.score_fit(m_z)
            if not np.all(np.isfinite(m_z)):
                raise RuntimeError(f"Tier3 blowup step {step}")
        return dict(mu=np.array(mus), P=np.array(Ps), mu_pred=np.array(mus_p),
                    P_pred=np.array(Ps_p), accepted=np.array(accepted),
                    weight=np.array(weights))
