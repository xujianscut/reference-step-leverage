"""QuACK on its released 5-qubit problem (qfaith.RealAmpFn: RealAmplitudes, depth 250, p = 1250,
periodic TFIM h = 0.5, float64) driven by a base optimizer, against that base alone, on the
two-channel counter (2pG per gradient, G per energy, G = 2).

Protocol per piece, as released (quack_ising / vqe_run / dmd_run):
  a fresh base optimizer runs N_SIM steps from the current point (Optimisers.setup per vqe_run call);
  DMD is fitted to the N_SIM post-step parameter vectors (end_time = N_SIM - 1);
  N_DMD predicted points are each evaluated once; the next piece starts at their argmin,
  unconditionally.
One released artefact is removed here: the released code takes each piece's first gradient at
the last predicted point instead of the argmin point (see quack_faith.py, which keeps it).
Non-finite predicted points are skipped (the released argmin would select a NaN).
After 5n pieces the base optimizer continues from the last argmin point, so every arm has a cost.

Targets: E* + 1e-3 (E* = best energy of the released reference, GD 5e-6 for 25000 steps),
the paper's own criterion (1% of the reference's total loss drop), and Egs + 1e-2."""
import argparse, os, sys, time, json, io, contextlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('QUACK_DIR', os.path.join(HERE, '..', 'third_party', 'QuACK')))
from qfaith import RealAmpFn
from dmd_sw import sliding_window_dmd_nonsq
ap = argparse.ArgumentParser()
ap.add_argument('--nq', type=int, default=5); ap.add_argument('--depth', type=int, default=250)
ap.add_argument('--seed', default='julia0'); ap.add_argument('--base', default='gd:5e-6')
ap.add_argument('--ndmd', type=int, default=1000); ap.add_argument('--nsim', type=int, default=4)
ap.add_argument('--alone', type=int, default=1); ap.add_argument('--quack', type=int, default=1)
ap.add_argument('--capsteps', type=int, default=3000)
ap.add_argument('--out', default=os.environ.get('RES_DIR', os.path.join(HERE, 'res_faith')))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); np.seterr(all='ignore')
f = RealAmpFn(a.nq, a.depth); P = f.p; G = 2; GU = 2*P*G; CAP = a.capsteps*GU
if a.seed == 'julia0': p0 = np.load(os.path.join(HERE, 'julia_seed0_p1250.npy'))
else: p0 = np.random.default_rng(int(a.seed)).uniform(0, 1, P)
Egs = float(np.linalg.eigvalsh(f.H)[0])

class Orc:
    def __init__(s): s.n_e = s.n_g = 0; s.trace = []
    @property
    def units(s): return s.n_e*G + s.n_g*GU
    def energy(s, th): e = f.energy(th); s.n_e += 1; s.trace.append((s.units, e)); return e
    def grad(s, th): e, g = f(th); s.n_g += 1; s.trace.append((s.units, e)); return e, g
def best_curve(tr):
    b = np.inf; out = []
    for u, e in tr:
        if e < b: b = e; out.append((u, b))
    return out
def reach(c, t): return next((u for u, e in c if e <= t), None)

ref_f = f"{a.out}/fref_n{a.nq}_d{a.depth}_s{a.seed}.json"
def _lock():
    try: os.close(os.open(ref_f+'.lock', os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError: return False
if not os.path.exists(ref_f) and not _lock():
    while not os.path.exists(ref_f): time.sleep(20)
if not os.path.exists(ref_f):
    x = p0.copy(); es = []
    for _ in range(25000): e, g = f(x); es.append(e); x = x - 5e-6*g
    es.append(f.energy(x)); E0, Emin = es[0], min(es)
    json.dump(dict(Estar=Emin, E0=E0, native=Emin + 0.01*(E0 - Emin), units=25000*GU,
                   native_iter=int(np.argmax(np.array(es) <= Emin + 0.01*(E0 - Emin))),
                   curve=es[::50]), open(ref_f, 'w'))
ref = json.load(open(ref_f))
targets = {'ref+1e-3': ref['Estar']+1e-3, 'native1%': ref['native'], 'gs+0.01': Egs+0.01}
STOP = min(targets.values())
kind, lr = a.base.split(':'); lr = float(lr)

def base_steps(o, x, k):
    """fresh optimizer (as vqe_run), k steps from x; returns the post-step parameter vectors"""
    x = np.array(x, float); m = np.zeros_like(x); v = np.zeros_like(x); H = []
    for t in range(1, k+1):
        if o.units >= CAP: break
        e, g = o.grad(x)
        if e <= STOP: break
        if kind == 'gd': x = x - lr*g
        else:
            m = .9*m + .1*g; v = .999*v + .001*g*g
            x = x - lr*(m/(1 - .9**t))/(np.sqrt(v/(1 - .999**t)) + 1e-8)
        H.append(x.copy())
    return H, x

def run_quack(o):
    x = p0.copy(); acc = 0
    for piece in range(5*a.nq):
        H, x = base_steps(o, x, a.nsim)
        if o.units >= CAP or o.trace[-1][1] <= STOP or len(H) < a.nsim: return acc
        with contextlib.redirect_stdout(io.StringIO()):
            pred = np.real(np.asarray(sliding_window_dmd_nonsq(params=np.array(H), window_size=1,
                           start_time=0, end_time=a.nsim-1, pred_time_len=a.ndmd)))
        best_e, best_i = np.inf, None
        for i in range(pred.shape[1]):
            if o.units >= CAP: return acc
            th = pred[:, i]
            if not np.all(np.isfinite(th)): continue
            ei = o.energy(th)
            if ei < best_e: best_e, best_i = ei, i
            if ei <= STOP: return acc
        if best_i is not None: x = pred[:, best_i].copy(); acc += 1
    base_steps(o, x, 10**9)
    return acc

out = dict(args=vars(a), Egs=Egs, targets=targets, npar=P, ref_units=ref['units'],
           ref_native_units=(ref['native_iter'])*GU)
tag = f"[faith s{a.seed} {a.base} ndmd={a.ndmd}]"
if a.quack:
    o = Orc(); t0 = time.time(); acc = run_quack(o); c = best_curve(o.trace)
    out['quack'] = dict(curve=c, reach={k: reach(c, v) for k, v in targets.items()}, n_e=o.n_e,
                        n_g=o.n_g, units=o.units, jumps=acc, wall=time.time()-t0)
    print(tag, 'QuACK', out['quack']['reach'], f"E:{o.n_e} G:{o.n_g}", flush=True)
if a.alone:
    o = Orc(); t0 = time.time(); base_steps(o, p0, 10**9); c = best_curve(o.trace)
    out['alone'] = dict(curve=c, reach={k: reach(c, v) for k, v in targets.items()}, n_g=o.n_g,
                        wall=time.time()-t0)
    print(tag, 'alone', out['alone']['reach'], flush=True)
json.dump(out, open(f"{a.out}/fq_s{a.seed}_{a.base.replace(':', '')}_ndmd{a.ndmd}.json", 'w'))
