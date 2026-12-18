"""Shared pieces for the experiments: one two-channel counter for every arm,
optimizers that stop at a target or a unit cap, and multi-threshold read-outs."""
import os, sys, time, json, numpy as np
ROOT = os.environ.get('RSL_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (f'{ROOT}/third_party/PALQO', f'{ROOT}/harness', f'{ROOT}/third_party/QuACK', HERE):
    if p not in sys.path: sys.path.insert(0, p)
RES = os.environ.get('RES_DIR', f'{HERE}/results'); os.makedirs(RES, exist_ok=True)
TOLS = (1e-1, 1e-2, 1e-3)

class Orc:
    """units = G*n_energy + 2pG*n_grad. Logs the TRUE energy of every evaluation (success is
    judged on where the optimizer is, not on what a noisy estimate says)."""
    def __init__(self, fn, p, G=2, noise=None, seed=0):
        self.fn, self.p, self.G = fn, p, G
        self.noise = noise                     # None or sigma_E (Gaussian model)
        self.rng = np.random.default_rng(seed)
        self.n_e = self.n_g = 0; self.trace = []; self.t_q = 0.0
    @property
    def units(self): return self.n_e*self.G + self.n_g*2*self.p*self.G
    def _call(self, th):
        t = time.time(); e, g = self.fn(np.asarray(th, float)); self.t_q += time.time()-t
        return float(e), np.asarray(g, float)
    def energy(self, th):
        e, _ = self._call(th); self.n_e += 1; self.trace.append((self.units, e))
        return e if self.noise is None else e + self.rng.normal(0, self.noise)
    def grad(self, th):
        e, g = self._call(th); self.n_g += 1; self.trace.append((self.units, e))
        if self.noise is None: return e, g
        s = self.noise/np.sqrt(2)              # parameter-shift difference of two estimates, /2
        return e + self.rng.normal(0, self.noise), g + self.rng.normal(0, s, size=g.shape)

def best_curve(trace, start=0, offset=0, init=np.inf):
    b = init; out = []
    for u, e in trace[start:]:
        if e < b: b = e; out.append((u - offset, b))
    return out                                 # compact: only points where the best improves
def reach(curve, target):
    for u, e in curve:
        if e <= target: return u
    return None
def gap_at(curve, budget, init=None):
    v = [e for u, e in curve if u <= budget]
    return v[-1] if v else init
def reach_tols(curve, Estar, tols=TOLS):
    return {f'{t:g}': reach(curve, Estar + t) for t in tols}

def gd(o, p, lr, cap, stop=-np.inf):
    p = np.array(p, float)
    while o.units < cap:
        e, g = o.grad(p)
        if o.trace[-1][1] <= stop: break
        p = p - lr*g
    return p
def adam(o, p, lr, cap, stop=-np.inf, b1=.9, b2=.999, eps=1e-8, state=None):
    p = np.array(p, float)
    m, v, t = state if state is not None else (np.zeros_like(p), np.zeros_like(p), 0)
    while o.units < cap:
        e, g = o.grad(p); t += 1
        if o.trace[-1][1] <= stop: break
        m = b1*m+(1-b1)*g; v = b2*v+(1-b2)*g*g
        p = p - lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
    return p
def lbfgs(o, p, cap, stop=-np.inf):
    from scipy.optimize import minimize
    class Done(Exception): pass
    def f(x):
        if o.units >= cap or (o.trace and o.trace[-1][1] <= stop): raise Done
        return o.grad(x)
    try:
        minimize(f, np.array(p, float), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=10**6, maxfun=10**6))
    except Done: pass

def dump(name, obj):
    json.dump(obj, open(f'{RES}/{name}.json', 'w'), indent=1, default=float)
