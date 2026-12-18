import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""The missing experiment: run the SURROGATE ITSELF under finite sampling, head to head with
the optimizers, on one resource axis. Without this we can only speak about near-exact
gradients, which is not the regime a VQA actually runs in."""
import sys, os, numpy as np, torch, json, time
sys.path.insert(0,f'{_ROOT}/third_party/PALQO'); sys.path.insert(0,f'{_ROOT}/harness')
NQ=int(sys.argv[1]); S=float(sys.argv[2]); SEED=int(sys.argv[3])
_wd=f'{_ROOT}/runs/noisy_nq{NQ}_S{int(S)}_s{SEED}'; os.makedirs(_wd,exist_ok=True); os.chdir(_wd)
import vqa
from vqa import simulate_pqc_and_get_gradient, optimize_pqc_gradient
from palqo import ParameterPredictorNet, train_neural_network
from counter2 import Oracle2, units_to_reach
from spsa import spsa
from harness import make

class NoisyOracle2(Oracle2):
    def __init__(self, fn, p, c2, S, G=2, seed=0):
        super().__init__(fn, p, G); self.c2=c2; self.S=S; self.rng=np.random.default_rng(seed)
    def _noise(self): return self.rng.normal(0, self.c2/np.sqrt(self.S))
    def energy(self, th):
        e,_=self.fn(th); self.n_e+=1; self._log(e); return float(e)+self._noise()
    def grad(self, th):
        e,g=self.fn(th); self.n_g+=1; self._log(e)
        sig=self.c2/np.sqrt(self.S)/np.sqrt(2)
        return float(e)+self._noise(), np.asarray(g,float)+self.rng.normal(0,sig,size=np.asarray(g).shape)

fn, npar, p0, _ = make(NQ, 3, seed=SEED)
c2 = np.sqrt(16.0*(NQ-1)+1.0*NQ)
ref = Oracle2(fn, npar); pp=p0.copy()
for _ in range(6000): e,g=ref.grad(pp); pp=pp-0.01*g
Estar = ref.best_curve()[-1][1]
print(f"nq={NQ} S={S:g} seed={SEED}  sigma_E={c2/np.sqrt(S):.4f}  E*={Estar:.6f}", flush=True)

res={'Estar':Estar,'sigma':c2/np.sqrt(S)}
# --- surrogate under the same noise ---
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
oc = NoisyOracle2(fn, npar, c2, S, seed=SEED)
vqa.perform_real_experiment = lambda params, f: (oc.energy(params), None)
net = ParameterPredictorNet(npar+1, 50*2*NQ*3, npar+1).to(dev)
optn = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-5)
_, vh = optimize_pqc_gradient(p0, 0.01, 20, lambda th: oc.grad(th))
init=p0.copy(); tmp=p0.tolist().copy(); ip=0; ntd=2; rep=False; ft=vh[:2].copy()
t0=time.time()
for it in range(18):
    th_op, tmin = train_neural_network(net, optn, ntd, ip, 0.01, 3000, 5e-6, 2,
                                       lambda th: (oc.energy(th), None), 2000)
    if tmin < ft[-1]: init=th_op; ip+=1; ntd=2; tmp=th_op.copy(); rep=False
    else: init=tmp; ntd+=1; rep=True
    if not rep and (ip+1)==2: ntd=2
    _, ft = optimize_pqc_gradient(init, 0.01, ntd+1, lambda th: oc.grad(th))
c=oc.best_curve(); res['surrogate']=dict(units=oc.units, best=c[-1][1], gap=c[-1][1]-Estar,
                                         reach=units_to_reach(c,Estar,1e-3))
B=oc.units
print(f"  surrogate  units={oc.units:>9} gap={c[-1][1]-Estar:+.4f}  [{time.time()-t0:.0f}s]", flush=True)

def run(name, f):
    o=NoisyOracle2(fn,npar,c2,S,seed=SEED); f(o); c=o.best_curve()
    at=[e for u,e in c if u<=B]
    res[name]=dict(units=o.units, gap_at_B=(at[-1]-Estar) if at else None,
                   reach=units_to_reach(c,Estar,1e-3), best=c[-1][1])
    print(f"  {name:10s} units={o.units:>9} gap@B={res[name]['gap_at_B']:+.4f} "
          f"reach={res[name]['reach']}", flush=True)
def gd(o,lr,it):
    p=p0.copy()
    for _ in range(it):
        if o.units>B*3: return
        e,g=o.grad(p); p=p-lr*g
def adam(o,lr,it,b1=.9,b2=.999,eps=1e-8):
    p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
    for t in range(1,it+1):
        if o.units>B*3: return
        e,g=o.grad(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
run('GD0.3',  lambda o: gd(o,0.3,4000))
run('Adam',   lambda o: adam(o,0.1,4000))
run('SPSA',   lambda o: spsa(o,p0,200000,seed=SEED,budget=B*3))
json.dump(res, open(f"{_ROOT}/harness/noisy_nq{NQ}_S{int(S)}_s{SEED}.json","w"), indent=1)
