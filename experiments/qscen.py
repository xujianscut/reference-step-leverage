"""Solution quality at a matched budget, QuACK (released DMD protocol) on a base optimizer against
that base alone, across circuit depth and transverse field, on the released circuit family
(qfaith.RealAmpFn: RealAmplitudes with circular CX, periodic TFIM -sum ZZ - h sum X).

Protocol as quack_faith_base.py (fresh base optimizer per piece, N_SIM = 4 post-step iterates,
DMD over them, N_DMD predicted points each evaluated once, unconditional jump to their argmin,
non-finite points skipped, 5n pieces, then the base continues), but with NO early stop: every arm
runs to the same budget of B gradient-equivalents (units = G*n_energy + 2pG*n_grad, G = 2), and
we record the best energy seen as a function of units.
--ndmd 0 runs the base alone."""
import argparse, os, sys, io, contextlib, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('QUACK_DIR', os.path.join(HERE, '..', 'third_party', 'QuACK')))
from qfaith import RealAmpFn
from dmd_sw import sliding_window_dmd_nonsq
ap = argparse.ArgumentParser()
ap.add_argument('--nq', type=int, default=5); ap.add_argument('--depth', type=int, default=250)
ap.add_argument('--h', type=float, default=0.5); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--base', default='gd:1e-2'); ap.add_argument('--ndmd', type=int, default=0)
ap.add_argument('--nsim', type=int, default=4); ap.add_argument('--budget', type=int, default=1000)
ap.add_argument('--out', default=os.path.join(HERE, 'res_scen'))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); np.seterr(all='ignore')
fn = f"{a.out}/sc_n{a.nq}_d{a.depth}_h{a.h:g}_s{a.seed}_{a.base.replace(':', '')}_N{a.ndmd}.json"
if os.path.exists(fn): sys.exit(0)
f = RealAmpFn(a.nq, a.depth, h=a.h); P = f.p; G = 2; GU = 2*P*G; CAP = a.budget*GU
Egs = float(np.linalg.eigvalsh(f.H)[0])
p0 = np.random.default_rng(a.seed).uniform(0, 1, P)
kind, lr = a.base.split(':'); lr = float(lr)

class Orc:
    def __init__(s): s.n_e = s.n_g = 0; s.best = np.inf; s.curve = []
    @property
    def units(s): return s.n_e*G + s.n_g*GU
    def _rec(s, e):
        if np.isfinite(e) and e < s.best: s.best = e; s.curve.append((s.units, e))
    def energy(s, th): e = f.energy(th); s.n_e += 1; s._rec(e); return e
    def grad(s, th): e, g = f(th); s.n_g += 1; s._rec(e); return e, g

def base_steps(o, x, k):
    x = np.array(x, float); m = np.zeros_like(x); v = np.zeros_like(x); H = []
    for t in range(1, k+1):
        if o.units + GU > CAP: break
        e, g = o.grad(x)
        if not np.all(np.isfinite(g)): break
        if kind == 'gd': x = x - lr*g
        else:
            m = .9*m + .1*g; v = .999*v + .001*g*g
            x = x - lr*(m/(1 - .9**t))/(np.sqrt(v/(1 - .999**t)) + 1e-8)
        H.append(x.copy())
    return H, x

o = Orc(); t0 = time.time(); jumps = 0; x = p0.copy()
if a.ndmd > 0:
    for piece in range(5*a.nq):
        H, x = base_steps(o, x, a.nsim)
        if len(H) < a.nsim: break
        with contextlib.redirect_stdout(io.StringIO()):
            pred = np.real(np.asarray(sliding_window_dmd_nonsq(params=np.array(H), window_size=1,
                           start_time=0, end_time=a.nsim-1, pred_time_len=a.ndmd)))
        be, bi = np.inf, None
        for i in range(pred.shape[1]):
            if o.units + G > CAP: break
            th = pred[:, i]
            if not np.all(np.isfinite(th)): continue
            ei = o.energy(th)
            if ei < be: be, bi = ei, i
        if bi is not None: x = pred[:, bi].copy(); jumps += 1
        if o.units + GU > CAP: break
base_steps(o, x, 10**9)
json.dump(dict(args=vars(a), Egs=Egs, p=P, GU=GU, curve=o.curve, n_e=o.n_e, n_g=o.n_g,
               jumps=jumps, wall=time.time()-t0), open(fn, 'w'))
print(fn, f"gap {o.best-Egs:.2e} jumps {jumps} {time.time()-t0:.0f}s", flush=True)
