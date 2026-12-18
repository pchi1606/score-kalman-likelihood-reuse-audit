import sys, json, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np
from audit import *
from multiprocessing import Pool
def task(arg):
    seed, ref = arg
    S = setup(2)
    S['m_raw0'] = gaussian_raw_moments_diag(S['indices'], S['idx_map'],
                                            S['x0_mean'], np.diag(S['x0_cov']))
    truth, obs = gen_truth_obs(S, seed, 'C0', True)
    out = run_skf(S, obs, R_TRUE_VAR, n_refine=ref)
    m = metrics(S, truth, obs, out, R_TRUE_VAR)
    m.update(seed=seed, cond='C0exact', arm=f'skf{ref}', n=4, wall_s=0)
    return m
if __name__ == '__main__':
    tasks = [(s, r) for r in (0, 3) for s in range(1000, 1040)]
    with Pool(4) as p: rows = list(p.imap_unordered(task, tasks))
    json.dump(rows, open(__import__('pathlib').Path(__file__).resolve().parent / 'results' / 'exact_init.json','w'))
    print('done', len(rows))
