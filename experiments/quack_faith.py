"""QuACK's released 5-qubit run, verbatim (quack_julia.ipynb cell 3 calling quack_ising), on the
float64 simulator qfaith.RealAmpFn that reproduces the notebook's printed energies to 1e-14.

Reproduced as released, including two artefacts of the Julia code:
  * the full-VQE reference takes its first gradient at theta = 0 (the circuit is dispatched to
    ini_params only after the reference run);
  * every piece after the first takes its first gradient at the LAST DMD-predicted point (the last
    point dispatched in dmd_run), applied to the argmin point.
The jump to the argmin of the 1000 predicted energies is unconditional, as released.

Accounting printed both ways: the notebook's (2p+1 per base step, 1 per predicted point) and ours
(two channels: 2pG per gradient, G per energy, G = 2).
--init julia0 uses the initial parameters printed in the notebook (Julia seed 0);
--init <int> uses numpy uniform(0,1) with that seed."""
import argparse, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, './QuACK')
from qfaith import RealAmpFn
import io, contextlib
from dmd_sw import sliding_window_dmd_nonsq
ap = argparse.ArgumentParser()
ap.add_argument('--init', default='julia0'); ap.add_argument('--out', default='res_faith')
ap.add_argument('--nq', type=int, default=5); ap.add_argument('--depth', type=int, default=250)
ap.add_argument('--lr', type=float, default=5e-6); ap.add_argument('--ntot', type=int, default=25000)
ap.add_argument('--nsim', type=int, default=4); ap.add_argument('--ndmd', type=int, default=1000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
np.seterr(all='ignore')
f = RealAmpFn(a.nq, a.depth); p = f.p; G = 2
if a.init == 'julia0': p0 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'julia_seed0_p1250.npy'))
else: p0 = np.random.default_rng(int(a.init)).uniform(0, 1, p)
Egs = float(np.linalg.eigvalsh(f.H)[0])
def dmd(P):
    with contextlib.redirect_stdout(io.StringIO()):
        return np.real(np.asarray(sliding_window_dmd_nonsq(params=P, window_size=1, start_time=0,
                                  end_time=a.nsim-1, pred_time_len=a.ndmd)))
t0 = time.time()
# ---- full VQE reference, as released (first gradient at theta = 0)
x = p0.copy(); cur = np.zeros(p); Etot = np.empty(a.ntot); traj_keep = {}
for k in range(a.ntot):
    _, g = f(cur); x = x - a.lr*g; cur = x
    Etot[k] = f.energy(x)
Emin = Etot.min(); target = Emin + 0.01*(Etot[0] - Emin)
ind_tot = int(np.argmax(Etot <= target)) + 1
tot_meas = ind_tot*(2*p+1)
print(f'[{a.init}] full VQE: Emin {Emin:.6f} target {target:.12f} reached at iteration {ind_tot}  '
      f'({time.time()-t0:.0f}s)', flush=True)
# ---- QuACK pieces, as released
n_pieces = 5*a.nq; state = p0.copy(); params = p0.copy()
Esim_all, Edmd_min, opt = [], [], []
ind_q = None; q_meas = None; units = 0; q_units = None; trace = []   # trace: (our units, energy)
for piece in range(1, n_pieces+1):
    H = []
    for i in range(1, a.nsim+1):
        _, g = f(state); units += 2*p*G
        params = params - a.lr*g; state = params.copy()
        e = f.energy(params); H.append(params.copy()); Esim_all.append(e); trace.append((units, e))
        if q_meas is None and e <= target:
            q_meas = (piece-1)*(a.nsim*(2*p+1)+a.ndmd) + i*(2*p+1); q_units = units; ind_q = ('sim', piece, i)
    pred = dmd(np.array(H))
    Ed = np.empty(a.ndmd)
    for i in range(a.ndmd):
        th = pred[:, i]
        Ed[i] = f.energy(th) if np.all(np.isfinite(th)) else np.nan
        units += G; trace.append((units, Ed[i]))
        if q_meas is None and Ed[i] <= target:
            q_meas = (piece-1)*(a.nsim*(2*p+1)+a.ndmd) + a.nsim*(2*p+1) + (i+1); q_units = units; ind_q = ('dmd', piece, i+1)
    # Julia argmin treats NaN as smallest; dispatch! leaves the circuit at the last predicted point
    j = int(np.argmax(np.isnan(Ed))) if np.isnan(Ed).any() else int(np.argmin(Ed))
    opt.append(j+1); Edmd_min.append(float(Ed[j]))
    params = pred[:, j].copy(); state = pred[:, -1].copy()
    print(f'  piece {piece:2d}: sim end {H and Esim_all[-1]:.4f}  dmd argmin {j+1:4d} E {Ed[j]:.4f}', flush=True)
speedup = tot_meas/q_meas if q_meas else None
print(f'[{a.init}] QuACK target reached: {ind_q}  measurements {q_meas}  speedup {speedup}', flush=True)
json.dump(dict(init=a.init, Egs=Egs, Emin=float(Emin), E_first=float(Etot[0]), target=float(target),
               ind_tot=ind_tot, tot_meas=tot_meas, q_meas=q_meas, speedup=speedup, ind_q=ind_q,
               q_units=q_units, tot_units=ind_tot*2*p*G, opt=opt, Edmd_min=Edmd_min, Esim=Esim_all,
               Etot_sub=Etot[::25].tolist(), final_E=float(f.energy(params)), units_end=units,
               wall=time.time()-t0),
          open(f'{a.out}/faith_{a.init}_ndmd{a.ndmd}.json', 'w'))
