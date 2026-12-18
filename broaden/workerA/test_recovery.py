import time, numpy as np, broaden as B
from scipy.linalg import lstsq as slstsq, qr
S = B.setup(B.CELLS['n8_q1q3']); truth, obs = B.gen_truth_obs(S, 3000)
caps = []
orig = B.recovery_fast
def cap(S_, lam):
    caps.append(lam.copy()); return orig(S_, lam)
B.recovery_fast = cap
out = B.run_skf(S, obs, weights=(1.0,))
B.recovery_fast = orig
print('captured', len(caps))

def qr_svd(A, rhs):
    Q, R = qr(A, mode='economic')
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    coef = (U.T @ (Q.T @ rhs)) / np.where(s > 1e-10 * s[0], s, np.inf)
    return Vt.T @ coef

def ata_eigh(A, rhs):
    ATA = A.T @ A; ATA = (ATA + ATA.T) / 2
    w, V = np.linalg.eigh(ATA)
    thr = (1e-10 * np.sqrt(w.max())) ** 2
    coef = (V.T @ (A.T @ rhs)) / np.where(w > thr, w, np.inf)
    return V @ coef

for step in [0, 5, 12, 24]:
    lam = caps[step]; pre = S['rec_pre']
    rhs = np.zeros(pre['n_rows']); rhs[pre['rhs_base_row']] += pre['rhs_base']
    np.add.at(rhs, pre['rhs_lam_row'], -(lam[pre['rhs_lam_aa']] * pre['rhs_lam_coeff']))
    rows = np.concatenate([pre['base_row'], pre['lam_row']])
    cols = np.concatenate([pre['base_col'], pre['lam_col']])
    data = np.concatenate([pre['base_coeff'], lam[pre['lam_aa']] * pre['lam_coeff']])
    A = np.zeros((pre['n_rows'], pre['n_unk'])); np.add.at(A, (rows, cols), data)
    sv = np.linalg.svd(A, compute_uv=False)
    print(f"step{step} svmax {sv[0]:.3g} svmin {sv[-1]:.3g} rank1e-10 {(sv>1e-10*sv[0]).sum()}/{len(sv)} sv400 {sv[400]:.3g} sv450 {sv[450]:.3g} sv490 {sv[490]:.3g}")
    t0 = time.time(); ref, _, rank, _ = slstsq(A, rhs, cond=1e-10, lapack_driver='gelsd')
    print(' gelsd', round(time.time()-t0, 2), 'rank', rank, 'resid', np.linalg.norm(A@ref-rhs))
    for name, fn in [('gelsy', lambda: slstsq(A, rhs, cond=1e-10, lapack_driver='gelsy')[0]),
                     ('qr+svdR', lambda: qr_svd(A, rhs)),
                     ('ata_eigh', lambda: ata_eigh(A, rhs))]:
        t0 = time.time(); sol = fn()
        print(' ', name, round(time.time()-t0, 2), 'diffmax', np.abs(sol-ref).max(),
              'resid', np.linalg.norm(A@sol-rhs))

print("--- equilibration ---")
for step in [5,12,24]:
    lam=caps[step]; pre=S['rec_pre']
    rhs=np.zeros(pre['n_rows']); rhs[pre['rhs_base_row']]+=pre['rhs_base']
    np.add.at(rhs,pre['rhs_lam_row'],-(lam[pre['rhs_lam_aa']]*pre['rhs_lam_coeff']))
    rows=np.concatenate([pre['base_row'],pre['lam_row']]);cols=np.concatenate([pre['base_col'],pre['lam_col']])
    data=np.concatenate([pre['base_coeff'],lam[pre['lam_aa']]*pre['lam_coeff']])
    A=np.zeros((pre['n_rows'],pre['n_unk'])); np.add.at(A,(rows,cols),data)
    ref=slstsq(A,rhs,cond=1e-10,lapack_driver='gelsd')[0]
    def colnorm(A,rhs):
        d=1/np.linalg.norm(A,axis=0); As=A*d
        ATA=As.T@As; ATA=(ATA+ATA.T)/2
        from scipy.linalg import cho_factor,cho_solve
        y=cho_solve(cho_factor(ATA),As.T@rhs); return d*y
    def rowcol(A,rhs):
        r=1/np.linalg.norm(A,axis=1); A1=A*r[:,None]; b1=rhs*r
        d=1/np.linalg.norm(A1,axis=0); As=A1*d
        ATA=As.T@As; ATA=(ATA+ATA.T)/2
        from scipy.linalg import cho_factor,cho_solve
        y=cho_solve(cho_factor(ATA),As.T@b1); return d*y
    def colqr(A,rhs):
        d=1/np.linalg.norm(A,axis=0); As=A*d
        return d*slstsq(As,rhs,cond=1e-10,lapack_driver='gelsy')[0]
    for name,fn in [('colnorm_NE',colnorm),('rowcol_NE',rowcol),('col_gelsy',colqr)]:
        t0=time.time(); sol=fn(A,rhs); print(step,name,round(time.time()-t0,2),'diffmax',np.abs(sol-ref).max(),'resid',np.linalg.norm(A@sol-rhs))
    d=1/np.linalg.norm(A,axis=0); sv=np.linalg.svd(A*d,compute_uv=False); print(step,'colscaled cond',sv[0]/sv[-1])
