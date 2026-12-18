import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Head-to-head on ONE resource unit: every call to the energy+gradient oracle is counted.
Arms: (1) vanilla VQE  (2) PALQO (their released code, unmodified logic)
      (3) naive extrapolation proposers under PALQO's own accept/reject protocol.
Metric follows the paper: iterations to reach dE = |E_hat - E_target| <= 1e-3."""
import sys, os, time, numpy as np
sys.path.insert(0, f'{_ROOT}/third_party/PALQO')
sys.path.insert(0, f'{_ROOT}/harness')
import quimb.tensor as qtn
from vqa import simulate_pqc_and_get_gradient
from counter import OracleCounter
from baselines import PROPOSERS

def exact_gs(nq, J, BX):
    H = qtn.MPO_ham_ising(nq, J, BX)
    dmrg = qtn.DMRG2(H, bond_dims=[16, 32, 64, 128])
    dmrg.solve(tol=1e-10, verbosity=0)
    return float(dmrg.energy)

def make(nq, depth, jc=-1, bcoef=2, seed=2025):
    J, BX = jc*4, -1*jc/bcoef*2
    fn, npar = simulate_pqc_and_get_gradient(nq, depth, J, BX)
    fn(np.zeros(npar))                       # trigger jit
    np.random.seed(seed)
    return fn, npar, np.random.uniform(0, 1, npar), exact_gs(nq, J, BX)

def vqe(oracle, p0, lr, iters):
    p = p0.copy(); hist = [p.copy()]
    for _ in range(iters):
        e, g = oracle(p); p = p - lr*g; hist.append(p.copy())
    return p, hist

def extrapolate_arm(oracle, p0, lr, kind, K, budget, warm=2):
    """PALQO's protocol with the PINN replaced by a closed-form extrapolator.
       Same accept/reject: propose a jump, evaluate ONCE, accept iff it improves."""
    prop = PROPOSERS[kind]
    p = p0.copy(); hist = [p.copy()]
    e_cur, g = oracle(p); hist_e = [e_cur]
    for _ in range(warm):
        p = p - lr*g; e_cur, g = oracle(p); hist.append(p.copy()); hist_e.append(e_cur)
    while oracle.n < budget:
        cand = prop(hist, K)
        if cand is not None:
            e_new, g_new = oracle(cand)                 # the one evaluation of the jump
            if e_new < e_cur:                           # accept
                p, e_cur, g = cand, e_new, g_new
                hist.append(p.copy()); hist_e.append(e_cur)
                continue
        if oracle.n >= budget: break
        p = p - lr*g; e_cur, g = oracle(p)              # fall back to a real VQE step
        hist.append(p.copy()); hist_e.append(e_cur)
    return hist_e

def calls_to_reach(curve, target, tol=1e-3):
    """First #oracle-calls at which the running-best energy is at least as accurate as
       the target: E <= target + tol.  One-sided on purpose -- overshooting to a LOWER
       (better) energy counts as success; a two-sided |E-target|<=tol window is skipped
       entirely by fast optimisers that jump past it in a single step."""
    for n, e in curve:
        if e <= target + tol: return n
    return None
