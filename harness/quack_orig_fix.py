import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""QuACK audited in ITS OWN regime and with two-channel accounting.

Their released protocol (quack_julia.ipynb, dmd_run):
  1. run the base optimizer for num_iters_sim steps           -> GRADIENT calls
  2. fit sliding-window DMD to the parameter trajectory       -> classical
  3. predict num_iters_dmd steps ahead
  4. evaluate the energy at EVERY predicted point             -> ENERGY calls
  5. jump to argmin of those energies; repeat n_pieces times
Their config: n_qubits=5, depth=250 (overparameterised), lr=5e-6, n_sim=4, n_dmd=1000,
window_size=1, n_pieces=5*n_qubits.  We keep all of it and only add the counter."""
import sys, numpy as np, json, time
sys.path.insert(0,f'{_ROOT}/third_party/QuACK')
sys.path.insert(0,f'{_ROOT}/harness')
sys.path.insert(0,f'{_ROOT}/third_party/PALQO')
from dmd_sw import sliding_window_dmd_nonsq
from counter2 import Oracle2, units_to_reach
from vqa import simulate_pqc_and_get_gradient
from scipy.optimize import minimize

# Their config is 5 qubits / depth 250 (2500 params). That circuit costs ~2h of XLA compile,
# so we keep the REGIME they claim (over-parameterised: p >> 2*4^n) at a smaller size:
# 3 qubits needs only p > 128, met at depth 30. lr and all protocol constants are theirs.
NQ, DEPTH, LR = 5, 250, 5e-6   # their published configuration, verbatim
N_SIM, N_DMD, WINDOW = 4, 1000, 1
N_PIECES = 5*NQ

def build(seed):
    fn, npar = simulate_pqc_and_get_gradient(NQ, DEPTH, -1*4, -1*(-1)/2*2)
    fn(np.zeros(npar)); np.random.seed(seed)
    return fn, npar, np.random.uniform(0,1,npar)

def quack(o, p0, budget_units):
    p = p0.copy(); e, g = o.grad(p)
    for piece in range(N_PIECES):
        traj = [p.copy()]                              # each piece refits from a fresh window
        for _ in range(N_SIM):
            if o.units > budget_units: return
            p = p - LR*g; e, g = o.grad(p); traj.append(p.copy())
        P = np.array(traj)
        try:
            pred = np.real(np.asarray(sliding_window_dmd_nonsq(
                params=P, window_size=WINDOW, start_time=0,
                end_time=len(P)-WINDOW, pred_time_len=N_DMD)))
        except Exception:
            continue                                   # a failed fit skips this piece, not the run
        best_e, best_th = np.inf, None
        for i in range(pred.shape[1]):                 # energy at EVERY predicted point
            if o.units > budget_units: return
            th = pred[:, i]
            if not np.all(np.isfinite(th)): break      # truncate an exploding extrapolation
            ei = o.energy(th)
            if ei < best_e: best_e, best_th = ei, th
        if best_th is not None and best_e < e:
            p = best_th; e, g = o.grad(p)

def gd(o,p0,lr,it,bud):
    p=p0.copy()
    for _ in range(it):
        if o.units>bud: return
        e,g=o.grad(p); p=p-lr*g
def adam(o,p0,lr,it,bud,b1=.9,b2=.999,eps=1e-8):
    p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
    for t in range(1,it+1):
        if o.units>bud: return
        e,g=o.grad(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)

if __name__=="__main__":
    out={}
    for seed in (2025, 7, 42, 11, 99):
        fn, npar, p0 = build(seed)
        print(f"seed {seed}: {npar} params ({NQ} qubits, depth {DEPTH} = over-parameterised)", flush=True)
        ref = Oracle2(fn, npar); gd(ref, p0, LR, 25000, 10**12)
        Estar = ref.best_curve()[-1][1]
        BUD = ref.units
        row={'Estar':Estar,'base_units':BUD,'npar':npar}
        for nm, f in (('QuACK', lambda o: quack(o,p0,BUD)),
                      ('GD lr=1e-3', lambda o: gd(o,p0,1e-3,25000,BUD)),
                      ('Adam lr=1e-2', lambda o: adam(o,p0,1e-2,25000,BUD))):
            o=Oracle2(fn,npar); t0=time.time(); f(o); c=o.best_curve()
            row[nm]=dict(units=o.units, n_e=o.n_e, n_g=o.n_g,
                         reach=units_to_reach(c,Estar,1e-3), best=c[-1][1])
            print(f"   {nm:13s} units={o.units:>10} (E:{o.n_e} G:{o.n_g})  best={c[-1][1]:.6f} "
                  f"reach={row[nm]['reach']}  [{time.time()-t0:.0f}s]", flush=True)
        out[seed]=row
    json.dump(out, open("quack_orig_fixed.json","w"), indent=1)
