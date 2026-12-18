"""QuACK (authors' sliding-window DMD, their protocol constants) driven by a TUNED base optimizer,
against that same base optimizer alone, on one two-channel counter.

Protocol per piece, as released: N_SIM base steps (gradient calls) -> fit DMD on the window ->
predict N_DMD steps -> one energy evaluation per predicted point -> jump to the argmin if it
improves. After the released N_PIECES pieces the base optimizer continues from where QuACK
left it, so every arm has a cost to reach every target.

Targets: their audited reference (GD 5e-6, 25000 steps) + 1e-3, the QuACK paper's own
criterion (1% of the reference's total loss drop), and ground-state accuracies Egs+0.1, Egs+0.01."""
import argparse, os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ap = argparse.ArgumentParser()
ap.add_argument('--nq', type=int, default=3); ap.add_argument('--depth', type=int, default=30)
ap.add_argument('--seed', type=int, default=2025)
ap.add_argument('--base', default='adam:0.01', help='gd:<lr> or adam:<lr>')
ap.add_argument('--ndmd', type=int, default=1000); ap.add_argument('--nsim', type=int, default=4)
ap.add_argument('--alone', type=int, default=1, help='also run the base optimizer alone')
ap.add_argument('--capsteps', type=int, default=3000, help='unit cap in base-gradient equivalents')
ap.add_argument('--sim', default='auto', choices=['auto', 'quimb', 'adjoint'],
                help='adjoint: exact float64 statevector (sv.AdjointFn, matches quimb to 1e-6); auto = adjoint for depth>60')
a = ap.parse_args()
import jax
jax.config.update('jax_compilation_cache_dir', os.environ.get('JAX_CACHE', f'{RES}/jaxcache'))
jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)
from dmd_sw import sliding_window_dmd_nonsq
from vqa import simulate_pqc_and_get_gradient
import quimb.tensor as qtn
NQ, DEPTH = a.nq, a.depth
SIM = a.sim if a.sim != 'auto' else ('adjoint' if DEPTH > 60 else 'quimb')
if SIM == 'adjoint':                       # the depth-250 circuit does not finish XLA compilation
    from sv import AdjointFn; fn = AdjointFn(NQ, DEPTH); npar = fn.p
else:
    fn, npar = simulate_pqc_and_get_gradient(NQ, DEPTH, -4, 1)
t0 = time.time(); fn(np.zeros(npar)); t_compile = time.time()-t0
np.random.seed(a.seed); p0 = np.random.uniform(0, 1, npar)
G = 2; GU = 2*npar*G; CAP = a.capsteps*GU
Egs = float(np.linalg.eigvalsh(qtn.MPO_ham_ising(NQ, -4, 1).to_dense())[0])

ref_f = f"{RES}/qref_n{NQ}_d{DEPTH}_s{a.seed}.json"
def _lock():
    try: os.close(os.open(ref_f+'.lock', os.O_CREAT|os.O_EXCL)); return True
    except FileExistsError: return False
if not os.path.exists(ref_f) and not _lock():       # another job is computing this seed's reference
    while not os.path.exists(ref_f): time.sleep(20)
if not os.path.exists(ref_f):                      # the audited reference, computed once per seed
    o = Orc(fn, npar); p = p0.copy(); es = []
    for _ in range(25000): e, g = o.grad(p); es.append(e); p = p - 5e-6*g
    c = best_curve(o.trace); E0, Emin = es[0], min(es)
    dump(os.path.basename(ref_f)[:-5], dict(Estar=c[-1][1], E0=E0, Emin=Emin, units=o.units,
         native=Emin + 0.01*(E0-Emin), curve=c[::max(1, len(c)//400)] + [c[-1]]))
ref = json.load(open(ref_f))
targets = {'ref+1e-3': ref['Estar']+1e-3, 'native1%': ref['native'], 'gs+0.1': Egs+0.1, 'gs+0.01': Egs+0.01}
STOP = min(targets.values())
kind, lr = a.base.split(':'); lr = float(lr)

class Base:
    """base optimizer with persistent state, stepped N times at a time"""
    def __init__(s, o, p): s.o, s.p = o, np.array(p, float); s.m = np.zeros_like(s.p); s.v = np.zeros_like(s.p); s.t = 0
    def steps(s, k, cap):
        traj = [s.p.copy()]
        for _ in range(k):
            if s.o.units >= cap: break
            e, g = s.o.grad(s.p)
            if kind == 'gd': s.p = s.p - lr*g
            else:
                s.t += 1; s.m = .9*s.m+.1*g; s.v = .999*s.v+.001*g*g
                s.p = s.p - lr*(s.m/(1-.9**s.t))/(np.sqrt(s.v/(1-.999**s.t))+1e-8)
            traj.append(s.p.copy())
            if s.o.trace[-1][1] <= STOP: break
        return traj

def run_quack(o):
    b = Base(o, p0); n_pieces = 5*NQ; acc = 0
    for piece in range(n_pieces):
        traj = b.steps(a.nsim, CAP)
        if o.units >= CAP or o.trace[-1][1] <= STOP: return acc
        P = np.array(traj)
        try:
            pred = np.real(np.asarray(sliding_window_dmd_nonsq(params=P, window_size=1, start_time=0,
                           end_time=len(P)-1, pred_time_len=a.ndmd)))
        except Exception:
            continue
        e_cur = o.trace[-1][1]; best_e, best_th = np.inf, None
        for i in range(pred.shape[1]):
            if o.units >= CAP: return acc
            th = pred[:, i]
            if not np.all(np.isfinite(th)): break
            ei = o.energy(th)
            if ei < best_e: best_e, best_th = ei, th
        if best_th is not None and best_e < e_cur:
            b.p = np.array(best_th, float); acc += 1   # optimizer state carried over the jump
    b.steps(10**9, CAP)                                 # released pieces done: base continues
    return acc

out = dict(args=vars(a), sim=SIM, Egs=Egs, targets=targets, npar=npar, t_compile=t_compile)
o = Orc(fn, npar); t0 = time.time(); acc = run_quack(o); c = best_curve(o.trace)
out['quack'] = dict(curve=c, reach={k: reach(c, v) for k, v in targets.items()}, n_e=o.n_e, n_g=o.n_g,
                    units=o.units, accepted=acc, wall=time.time()-t0)
print(f"[n{NQ} d{DEPTH} s{a.seed} {a.base} ndmd={a.ndmd}] QuACK: {out['quack']['reach']}  E:{o.n_e} G:{o.n_g} acc={acc}", flush=True)
if a.alone:
    o = Orc(fn, npar); t0 = time.time(); Base(o, p0).steps(10**9, CAP); c = best_curve(o.trace)
    out['alone'] = dict(curve=c, reach={k: reach(c, v) for k, v in targets.items()}, n_g=o.n_g, wall=time.time()-t0)
    print(f"[n{NQ} d{DEPTH} s{a.seed} {a.base}] alone: {out['alone']['reach']}", flush=True)
dump(f"quack_n{NQ}_d{DEPTH}_s{a.seed}_{a.base.replace(':','')}_ndmd{a.ndmd}_nsim{a.nsim}", out)
