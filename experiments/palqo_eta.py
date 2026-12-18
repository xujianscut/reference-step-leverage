"""PALQO (released code, unmodified training/prediction logic) driven by a base gradient-descent
step eta, compared with that same base optimizer alone, on one two-channel counter.

Answers: (i) does the surrogate still help once its base optimizer is tuned (all reviewers);
(ii) does the surrogate's own cost depend on eta (R1 Q1); (iii) PALQO hyperparameter
sensitivity (R2/R3); (iv) finite sampling with the corrected noise model and with true shot
sampling (R1); (v) classical wall-clock (R1 Q3); (vi) multiple accuracy thresholds (R3).

Composite arm: after PALQO's fixed outer loop, hand its final iterate back to the base
optimizer and continue until the target, so 'cost to reach' is defined for the surrogate too."""
import argparse, os, sys, time, inspect, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ap = argparse.ArgumentParser()
ap.add_argument('--nq', type=int, default=8); ap.add_argument('--seed', type=int, default=2025)
ap.add_argument('--eta', type=float, default=0.01)
ap.add_argument('--pre', type=int, default=2000); ap.add_argument('--epoch', type=int, default=3000)
ap.add_argument('--outer', type=int, default=20); ap.add_argument('--hid', type=float, default=1.0)
ap.add_argument('--tscale', type=int, default=0, help='1: rescale the hard-coded 0.01 time stamps to eta')
ap.add_argument('--noise', default='none', choices=['none', 'gauss', 'shot'])
ap.add_argument('--S', type=float, default=0)
ap.add_argument('--arms', default='', help='comma list of extra baselines: adam,gd0.3,lbfgs')
ap.add_argument('--tag', default='')
a = ap.parse_args()
tag = a.tag or (f"pal_n{a.nq}_e{a.eta:g}_s{a.seed}_pre{a.pre}_ep{a.epoch}_o{a.outer}_h{a.hid:g}"
                f"_t{a.tscale}_{a.noise}{int(a.S) if a.S else ''}")
wd = f"{RES}/wd/{tag}"; os.makedirs(wd, exist_ok=True); os.chdir(wd)   # released code writes Ising_data.npy to CWD
import torch
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '2')))
import vqa, palqo
from vqa import simulate_pqc_and_get_gradient, optimize_pqc_gradient
from palqo import ParameterPredictorNet

if a.tscale:   # the released code stamps iteration k with time 0.01*k regardless of the step size
    for mod, fname in ((vqa, 'gradient_descent_optimizer'), (palqo, 'get_predicted_and_evaluate')):
        src = inspect.getsource(getattr(mod, fname)).replace('0.01', repr(a.eta))
        exec(src, mod.__dict__)

NQ, DEPTH = a.nq, 3
fn, npar = simulate_pqc_and_get_gradient(NQ, DEPTH, -4, 1)      # quimb spin ops: H = -sum ZZ - 1/2 sum X
fn(np.zeros(npar)); np.random.seed(a.seed); p0 = np.random.uniform(0, 1, npar)
G = 2; GU = 2*npar*G
est = json.load(open(f"{RES}/estar_n{NQ}_s{a.seed}.json")); Estar = est['Estar']; CAP = est['ref_units']
c2 = np.sqrt((NQ-1)*1.0 + NQ*0.25)                               # ||c||_2 of the Pauli coefficients

def oracle(seed_off):
    if a.noise == 'shot':
        from sv import ShotOracle
        return ShotOracle(NQ, DEPTH, S=a.S, seed=a.seed*100+seed_off)
    return Orc(fn, npar, G, noise=(c2/np.sqrt(a.S) if a.noise == 'gauss' else None), seed=a.seed*100+seed_off)

out = dict(args=vars(a), Estar=Estar, Egs=est['Egs'], ref_units=CAP, npar=npar,
           sigma=(c2/np.sqrt(a.S) if a.noise != 'none' else 0.0))
# ---------- base optimizer alone ----------
t0 = time.time(); o = oracle(1); gd(o, p0, a.eta, CAP, stop=Estar + 1e-3)
cb = best_curve(o.trace); out['base'] = dict(curve=cb, reach=reach_tols(cb, Estar), units=o.units,
                                              wall=time.time()-t0)
print(f"[{tag}] base GD eta={a.eta}: reach={out['base']['reach']} units={o.units}", flush=True)

# ---------- PALQO on that base ----------
o = oracle(2)
efun = lambda th: (o.energy(th), None)
vqa.perform_real_experiment = lambda params, f: efun(params)
palqo.perform_real_experiment = vqa.perform_real_experiment
gradf = lambda th: o.grad(th)
_, vh = optimize_pqc_gradient(p0, a.eta, a.outer, gradf)          # their warm-up / comparison arm
i_warm = len(o.trace); u_warm = o.units
# PALQO consumes the first PALQO_SAMPLE=2 points of the warm-up: charge those two gradients
off = u_warm - 2*GU
e_start = min(e for _, e in o.trace[:2])
dev = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
hid = int(50*2*NQ*DEPTH*a.hid)
net = ParameterPredictorNet(npar+1, hid, npar+1).to(dev)
optn = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-5)
nparams_net = sum(p.numel() for p in net.parameters())
t_train = [0.0]; _orig_train = palqo.train_neural_network
def timed_train(*args, **kw):
    t = time.time(); tq = getattr(o, 't_q', 0.0); r = _orig_train(*args, **kw)
    t_train[0] += (time.time()-t) - (getattr(o, 't_q', 0.0)-tq); return r
init = p0.copy(); theta_tmp = p0.copy(); iter_pinn = 0; ntd = 2; repeat = False; f_tmp = vh[:2].copy()
th_last = p0.copy(); t0 = time.time()
for it in range(a.outer - 2):
    th_op, tmin = timed_train(net, optn, ntd, iter_pinn, a.eta, a.epoch, 5e-6, 2, efun, a.pre)
    if tmin < f_tmp[-1]:
        init = th_op; iter_pinn += 1; ntd = 2; theta_tmp = np.array(th_op).copy(); repeat = False
    else:
        init = theta_tmp; ntd += 1; repeat = True
    if not repeat and (iter_pinn+1) == 2: ntd = 2
    th_last, f_tmp = optimize_pqc_gradient(np.array(init, float), a.eta, ntd+1, gradf)
wall_pal = time.time()-t0
U_pal = o.units - off
cp = best_curve(o.trace, start=i_warm, offset=off, init=e_start)
cp = [(2*GU, e_start)] + cp
out['palqo'] = dict(units=U_pal, n_e=o.n_e, n_g=o.n_g, curve=cp, best=cp[-1][1], gap=cp[-1][1]-Estar,
                    reach=reach_tols(cp, Estar), wall=wall_pal, wall_train=t_train[0],
                    net_params=nparams_net, accepted=iter_pinn)
print(f"[{tag}] PALQO units={U_pal} gap={cp[-1][1]-Estar:+.4f} accepted={iter_pinn} "
      f"wall={wall_pal:.0f}s train={t_train[0]:.0f}s", flush=True)
# ---------- composite: PALQO, then the base optimizer from PALQO's final iterate ----------
i0 = len(o.trace)
gd(o, th_last, a.eta, CAP + off, stop=Estar + 1e-3)
cc = cp + [(u-off, e) for u, e in best_curve(o.trace, start=i0, init=cp[-1][1])]
out['composite'] = dict(curve=cc, reach=reach_tols(cc, Estar), units=o.units-off)
out['base']['gap_at_palqo_budget'] = gap_at(cb, U_pal) - Estar
print(f"[{tag}] composite reach={out['composite']['reach']}  base gap@PALQO budget="
      f"{out['base']['gap_at_palqo_budget']:+.4f}", flush=True)
# ---------- optional extra baselines ----------
for k, arm in enumerate(filter(None, a.arms.split(','))):
    o = oracle(10 + k); t0 = time.time()
    if arm == 'adam': adam(o, p0, 0.1, CAP, stop=Estar + 1e-3)
    elif arm == 'gd0.3': gd(o, p0, 0.3, CAP, stop=Estar + 1e-3)
    elif arm == 'lbfgs': lbfgs(o, p0, CAP, stop=Estar + 1e-3)
    c = best_curve(o.trace)
    out[arm] = dict(curve=c, reach=reach_tols(c, Estar), gap_at_palqo_budget=gap_at(c, U_pal) - Estar,
                    wall=time.time()-t0, t_q=getattr(o, 't_q', None), n_g=o.n_g)
    print(f"[{tag}] {arm}: reach={out[arm]['reach']} gap@B={out[arm]['gap_at_palqo_budget']:+.4f}", flush=True)
dump(tag, out); print('DONE', tag, flush=True)
