import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""QuACK (Koopman/sliding-window DMD surrogate) under the SAME oracle counter.
We import the authors' own dmd_sw.sliding_window_dmd_nonsq and wrap it in their protocol:
run the base optimizer for a few steps, fit SW-DMD to the parameter trajectory, predict
forward, evaluate the predicted point, accept it if it improves."""
import sys, numpy as np, json
sys.path.insert(0,f'{_ROOT}/third_party/QuACK')
sys.path.insert(0,f'{_ROOT}/harness')
from dmd_sw import sliding_window_dmd_nonsq
from harness import make, calls_to_reach
from counter import OracleCounter

def quack(oracle, p0, lr, budget, n_sim=4, n_dmd=1000, window=1, pieces=5):
    """n_sim base steps between predictions, predict n_dmd ahead (their defaults)."""
    p = p0.copy(); traj=[p.copy()]
    e,g = oracle(p); best=e
    while oracle.n < budget:
        for _ in range(n_sim):                        # collect trajectory on the device
            if oracle.n >= budget: break
            p = p - lr*g; e,g = oracle(p); traj.append(p.copy()); best=min(best,e)
        if oracle.n >= budget or len(traj) < window+3: break
        P = np.array(traj)
        try:
            pred = sliding_window_dmd_nonsq(params=P, window_size=window, start_time=0,
                                            end_time=len(P)-1, pred_time_len=n_dmd)
            cand = np.real(np.asarray(pred)[:, -1])
        except Exception:
            break
        if not np.all(np.isfinite(cand)): break
        e_new, g_new = oracle(cand)                   # the single evaluation of the jump
        if e_new < e:                                 # accept/reject, as in the protocol
            p, e, g = cand, e_new, g_new; traj.append(p.copy())
        best = min(best, e_new)
    return oracle

if __name__ == "__main__":
    NQ=int(sys.argv[1]); out={}
    for seed in (2025,7,42,11,99):
        fn,npar,p0,_=make(NQ,3,seed=seed)
        o0=OracleCounter(fn); pp=p0.copy()
        for _ in range(6000):
            e,g=o0(pp); pp=pp-0.01*g
        Estar=o0.best_curve()[-1][1]
        oc=OracleCounter(fn); quack(oc,p0,0.01,400)
        c=oc.best_curve(); n=calls_to_reach(c,Estar,1e-3)
        out[seed]=dict(Estar=Estar,calls=oc.n,reach=n,best=c[-1][1],gap=c[-1][1]-Estar)
        print(f"  seed {seed}: QuACK used {oc.n} calls, best={c[-1][1]:.6f}, "
              f"gap={c[-1][1]-Estar:+.4f}, reached 1e-3 at {n}", flush=True)
    json.dump(out, open(f"quack_nq{NQ}.json","w"), indent=1)
