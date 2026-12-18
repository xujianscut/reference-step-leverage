"""Kill test 2: the scenario-sweep problems under finite sampling (Gaussian model of common.py:
energy + N(0, s), s = ||c||_2/sqrt(S); gradient entries + N(0, s/sqrt2)).  The optimizer sees only
noisy values; we record the TRUE energy of the iterate it commits to (not the min over scanned
points), as (units, E_true) after every commit.
  --arm gd:LR | adam:LR | lbfgs:M | dmd:gd:LR:N  (DMD = released QuACK piece protocol, 5n pieces,
  jump to the argmin of the NOISY scanned energies, then the base continues)."""
import argparse, os, sys, io, contextlib, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('QUACK_DIR', os.path.join(HERE, '..', 'third_party', 'QuACK')))
from qfaith import RealAmpFn
from scipy.optimize import minimize
ap = argparse.ArgumentParser()
ap.add_argument('--nq', type=int, default=5); ap.add_argument('--depth', type=int, default=50)
ap.add_argument('--h', type=float, default=1.0); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--arm', required=True); ap.add_argument('--S', type=float, default=1e4)
ap.add_argument('--nsim', type=int, default=4); ap.add_argument('--budget', type=int, default=1000)
ap.add_argument('--out', default=os.path.join(HERE, 'res_noisy'))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); np.seterr(all='ignore')
fn = f"{a.out}/nz_d{a.depth}_h{a.h:g}_S{a.S:g}_s{a.seed}_{a.arm.replace(':', '')}.json"
if os.path.exists(fn): sys.exit(0)
f = RealAmpFn(a.nq, a.depth, h=a.h); P = f.p; G = 2; GU = 2*P*G; CAP = a.budget*GU
Egs = float(np.linalg.eigvalsh(f.H)[0]); sig = np.sqrt(a.nq*(1 + a.h**2))/np.sqrt(a.S)
p0 = np.random.default_rng(a.seed).uniform(0, 1, P); rng = np.random.default_rng(1000 + a.seed)

class Cap(Exception): pass
class Orc:
    def __init__(s): s.n_e = s.n_g = 0; s.trace = []
    @property
    def units(s): return s.n_e*G + s.n_g*GU
    def energy(s, th):
        if s.units + G > CAP: raise Cap
        s.n_e += 1; return f.energy(th) + rng.normal(0, sig)
    def grad(s, th):
        if s.units + GU > CAP: raise Cap
        e, g = f(th); s.n_g += 1
        return e + rng.normal(0, sig), g + rng.normal(0, sig/np.sqrt(2), size=g.shape)
    def commit(s, x): s.trace.append((s.units, f.energy(x)))   # bookkeeping only, not charged

o = Orc(); t0 = time.time(); parts = a.arm.split(':'); kind = parts[0]; o.commit(p0)
def base(x, lr, adam, k, st):
    for _ in range(k):
        e, g = o.grad(x); st['t'] += 1
        if adam:
            st['m'] = .9*st['m'] + .1*g; st['v'] = .999*st['v'] + .001*g*g; t = st['t']
            x = x - lr*(st['m']/(1-.9**t))/(np.sqrt(st['v']/(1-.999**t)) + 1e-8)
        else: x = x - lr*g
        o.commit(x); yield x
try:
    if kind in ('gd', 'adam'):
        st = dict(m=0, v=0, t=0)
        for x in base(p0.copy(), float(parts[1]), kind == 'adam', 10**9, st): pass
    elif kind == 'lbfgs':
        x = p0.copy()
        for _ in range(200):
            r = minimize(lambda t: o.grad(t), x, jac=True, method='L-BFGS-B', callback=o.commit,
                         options=dict(maxcor=int(parts[1]), maxiter=10**7, maxfun=10**7, ftol=0, gtol=0))
            x = r.x; o.commit(x)
    elif kind == 'dmd':
        from dmd_sw import sliding_window_dmd_nonsq
        lr, N = float(parts[2]), int(parts[3]); x = p0.copy()
        for piece in range(5*a.nq):
            st = dict(m=0, v=0, t=0); H = list(base(x, lr, False, a.nsim, st)); x = H[-1]
            with contextlib.redirect_stdout(io.StringIO()):
                pred = np.real(np.asarray(sliding_window_dmd_nonsq(params=np.array(H), window_size=1,
                               start_time=0, end_time=a.nsim-1, pred_time_len=N)))
            be, bi = np.inf, None
            for i in range(pred.shape[1]):
                th = pred[:, i]
                if not np.all(np.isfinite(th)): continue
                ei = o.energy(th)
                if ei < be: be, bi = ei, i
            if bi is not None: x = pred[:, bi].copy(); o.commit(x)
        st = dict(m=0, v=0, t=0)
        for x in base(x, lr, False, 10**9, st): pass
except Cap:
    pass
json.dump(dict(args=vars(a), Egs=Egs, p=P, GU=GU, sigma=sig, trace=o.trace, wall=time.time()-t0),
          open(fn, 'w'))
print(fn, f"final gap {o.trace[-1][1]-Egs:.2e} {time.time()-t0:.0f}s", flush=True)
