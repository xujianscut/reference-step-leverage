"""Kill-test arms for the scenario sweep (same problems, seeds, budget and counter as qscen.py):
  --arm lbfgs:M          scipy L-BFGS-B (maxcor M); every fun+grad call charged as one gradient
  --arm gdls:K           steepest descent with an energy-only line search: per iteration one gradient,
                         then K energies at steps logspace(-3, 2, K) along -g, move to the argmin
                         (stay if none improves, then halve the grid)
  --arm lin:gd:LR:N      the released QuACK piece protocol (4 base steps, N energy-scanned candidates,
                         unconditional jump to the argmin, 5n pieces, then the base continues), but the
                         candidates are the straight line x4 + k (x4 - x3), k = 1..N, instead of DMD.
Output format identical to qscen.py (curve of best energy vs units)."""
import argparse, os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from qfaith import RealAmpFn
from scipy.optimize import minimize
ap = argparse.ArgumentParser()
ap.add_argument('--nq', type=int, default=5); ap.add_argument('--depth', type=int, default=250)
ap.add_argument('--h', type=float, default=0.5); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--arm', required=True); ap.add_argument('--nsim', type=int, default=4)
ap.add_argument('--budget', type=int, default=1000)
ap.add_argument('--out', default=os.path.join(HERE, 'res_scen2'))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); np.seterr(all='ignore')
fn = f"{a.out}/sc_n{a.nq}_d{a.depth}_h{a.h:g}_s{a.seed}_{a.arm.replace(':', '')}.json"
if os.path.exists(fn): sys.exit(0)
f = RealAmpFn(a.nq, a.depth, h=a.h); P = f.p; G = 2; GU = 2*P*G; CAP = a.budget*GU
Egs = float(np.linalg.eigvalsh(f.H)[0])
p0 = np.random.default_rng(a.seed).uniform(0, 1, P)

class Cap(Exception): pass
class Orc:
    def __init__(s): s.n_e = s.n_g = 0; s.best = np.inf; s.curve = []
    @property
    def units(s): return s.n_e*G + s.n_g*GU
    def _rec(s, e):
        if np.isfinite(e) and e < s.best: s.best = e; s.curve.append((s.units, e))
    def energy(s, th):
        if s.units + G > CAP: raise Cap
        e = f.energy(th); s.n_e += 1; s._rec(e); return e
    def grad(s, th):
        if s.units + GU > CAP: raise Cap
        e, g = f(th); s.n_g += 1; s._rec(e); return e, g

o = Orc(); t0 = time.time(); info = {}
kind = a.arm.split(':')[0]
try:
    if kind == 'lbfgs':
        M = int(a.arm.split(':')[1]); x = p0.copy(); restarts = 0
        while True:   # restart from the best point if scipy stops early (abnormal line search etc.)
            r = minimize(lambda t: o.grad(t), x, jac=True, method='L-BFGS-B',
                         options=dict(maxcor=M, maxiter=10**7, maxfun=10**7, ftol=0, gtol=0))
            x = r.x; restarts += 1
            if restarts > 200: break
        info['restarts'] = restarts
    elif kind == 'gdls':
        K = int(a.arm.split(':')[1]); x = p0.copy(); steps = np.logspace(-3, 2, K); moves = 0
        e, g = o.grad(x)
        while True:
            best, bs = e, None
            for s in steps:
                es = o.energy(x - s*g)
                if es < best: best, bs = es, s
            if bs is None: steps = steps/2; continue
            x = x - bs*g; moves += 1; e, g = o.grad(x)
    elif kind == 'lin':
        _, bk, lr, N = a.arm.split(':'); lr = float(lr); N = int(N); assert bk == 'gd'
        x = p0.copy(); jumps = 0
        def steps(x, k):
            H = []
            for _ in range(k):
                e, g = o.grad(x); x = x - lr*g; H.append(x.copy())
            return H, x
        for piece in range(5*a.nq):
            H, x = steps(x, a.nsim); d = H[-1] - H[-2]
            be, bi = np.inf, None
            for i in range(N):
                ei = o.energy(H[-1] + (i+1)*d)
                if ei < be: be, bi = ei, i
            x = H[-1] + (bi+1)*d; jumps += 1
        info['jumps'] = jumps
        while True: _, x = steps(x, 10**6)
except Cap:
    pass
json.dump(dict(args=vars(a), Egs=Egs, p=P, GU=GU, curve=o.curve, n_e=o.n_e, n_g=o.n_g,
               wall=time.time()-t0, **info), open(fn, 'w'))
print(fn, f"gap {o.best-Egs:.2e} {time.time()-t0:.0f}s", flush=True)
