import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Run PALQO's OWN released protocol (notebook logic, unmodified) with every call to the
energy+gradient oracle routed through one counter, so its cost is on the same axis as
the classical optimisers."""
import sys, os, numpy as np, torch, time, json
sys.path.insert(0,f'{_ROOT}/third_party/PALQO')
sys.path.insert(0,f'{_ROOT}/harness')
# Their code reads/writes Ising_data.npy in the CWD, so每个 run 必须有独立工作目录,
# 否则并行进程会互相覆盖轨迹文件(实测:不同 seed 会给出逐位相同的结果)。
_wd = f'{_ROOT}/runs/nq{sys.argv[1]}_s{sys.argv[2] if len(sys.argv)>2 else 2025}'
os.makedirs(_wd, exist_ok=True); os.chdir(_wd)
import vqa
from vqa import simulate_pqc_and_get_gradient, optimize_pqc_gradient
from palqo import ParameterPredictorNet, train_neural_network
from counter import OracleCounter
from harness import calls_to_reach

NQ    = int(sys.argv[1]); DEPTH = 3
SEED  = int(sys.argv[2]) if len(sys.argv)>2 else 2025
HID_SCALE = float(sys.argv[3]) if len(sys.argv)>3 else 1.0   # 1.0 = their exact config
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

ISING_J, ISING_BX = -1*4, -1*(-1)/2*2
LR, VQE_MAX_ITER  = 0.01, 20
PALQO_SAMPLE, PRE_NUM, NET_EPOCH = 2, 2000, 3000

raw, npar = simulate_pqc_and_get_gradient(NQ, DEPTH, ISING_J, ISING_BX)
oc = OracleCounter(raw)
vqa.perform_real_experiment = lambda params, fun: oc(params)   # route their oracle through counter
np.random.seed(SEED); p0 = np.random.uniform(0,1,npar)

# ---- their VQE baseline (also the source of the first PALQO_SAMPLE points) ----
_, vqe_hist = optimize_pqc_gradient(p0, LR, VQE_MAX_ITER, oc)
n_after_vqe = oc.n
print(f"[nq={NQ} seed={SEED}] VQE baseline: {VQE_MAX_ITER} iters -> {n_after_vqe} oracle calls, E={vqe_hist[-1]:.6f}", flush=True)

hid = int(50*2*NQ*DEPTH*HID_SCALE)
net = ParameterPredictorNet(npar+1, hid, npar+1).to(dev)
optn = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-5)
print(f"  PINN hidden={hid}  params={sum(p.numel() for p in net.parameters())/1e6:.1f}M  dev={dev}", flush=True)

init = p0.copy(); theta_tmp = p0.tolist().copy(); iter_pinn=0
PAL=[]; PAL.extend(vqe_hist[:PALQO_SAMPLE]); ntd=PALQO_SAMPLE; repeat=False
f_tmp=vqe_hist[:PALQO_SAMPLE].copy()
oc_start = oc.n     # PALQO's own budget starts here (it reuses the first 2 VQE points)
t0=time.time()
for it in range(VQE_MAX_ITER-PALQO_SAMPLE):
    th_op, tmin = train_neural_network(net, optn, ntd, iter_pinn, LR, NET_EPOCH, 5e-6,
                                       PALQO_SAMPLE, oc, PRE_NUM)
    if tmin < f_tmp[-1]:
        init=th_op; iter_pinn+=1
        if it>=1: PAL.extend(f_tmp[:ntd])
        ntd=PALQO_SAMPLE; theta_tmp=th_op.copy(); repeat=False
    else:
        init=theta_tmp; ntd+=1; repeat=True
    if not repeat and (iter_pinn+1)==2: ntd=PALQO_SAMPLE
    _, f_tmp = optimize_pqc_gradient(init, LR, ntd+1, oc)
    print(f"   outer {it:2d}: oracle_total={oc.n} (PALQO used {oc.n-oc_start})  bestE={min(e for _,e in oc.trace):.6f}  [{time.time()-t0:.0f}s]", flush=True)
if repeat: PAL.extend(f_tmp[:ntd])

json.dump(dict(nq=NQ, seed=SEED, n_total=oc.n, n_vqe_baseline=n_after_vqe,
               n_palqo=oc.n-oc_start, plotted_points=len(PAL),
               curve=oc.best_curve(), palqo_list=[float(x) for x in PAL]),
          open(f"{_ROOT}/harness/palqo_nq{NQ}_s{SEED}.json","w"))
print(f"\nRESULT nq={NQ} seed={SEED}: PALQO consumed {oc.n-oc_start} oracle calls "
      f"but PALQO_energy_list has only {len(PAL)} plotted points", flush=True)
