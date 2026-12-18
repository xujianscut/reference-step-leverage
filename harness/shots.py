import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Finite-shot regime. Under real sampling the oracle returns noisy estimates:
   E-hat  = E + N(0, (||c||_1/sqrt(S))^2)
   grad-i = parameter-shift difference of two such noisy energies.
This is the setting most likely to move the comparison against our conclusion, because
quasi-Newton methods rely on accurate gradients. We therefore report it explicitly."""
import sys, numpy as np, json
sys.path.insert(0,f'{_ROOT}/harness')
from harness import make, calls_to_reach
from counter import OracleCounter
from scipy.optimize import minimize

class ShotOracle:
    """One 'call' = one energy+gradient estimate at S shots per expectation value."""
    def __init__(self, fn, S, c1, seed=0):
        self.fn, self.S, self.c1 = fn, S, c1
        self.rng = np.random.default_rng(seed); self.n=0; self.trace=[]
    def __call__(self, p):
        e, g = self.fn(p)
        # Var[E-hat] = sum_j c_j^2 Var[P_j]/S <= ||c||_2^2/S  (each Pauli group measured with S shots)
        sig = self.c1/np.sqrt(self.S)
        e_hat = float(e) + self.rng.normal(0, sig)
        g_hat = np.asarray(g, float) + self.rng.normal(0, sig/np.sqrt(2), size=np.asarray(g).shape)
        self.n += 1; self.trace.append((self.n, float(e)))     # trace TRUE energy, not the estimate
        return e_hat, g_hat
    def best_curve(self):
        b=float('inf'); out=[]
        for n,e in self.trace: b=min(b,e); out.append((n,b))
        return out

def gd(o,p0,lr,it):
    p=p0.copy()
    for _ in range(it): e,g=o(p); p=p-lr*g
def adam(o,p0,lr,it,b1=.9,b2=.999,eps=1e-8):
    p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
    for t in range(1,it+1):
        e,g=o(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
def lbfgs(o,p0,it):
    minimize(lambda x: float(o(x)[0]), p0, jac=lambda x: o(x)[1],
             method='L-BFGS-B', options=dict(maxiter=it,maxfun=it))

if __name__=="__main__":
    NQ=int(sys.argv[1]); res={}
    fn,npar,p0,_=make(NQ,3,seed=2025)
    c1 = np.sqrt(16.0*(NQ-1) + 1.0*NQ)         # ||c||_2 of the TFIM used by their code
    o0=OracleCounter(fn); gd(o0,p0,0.01,6000); Estar=o0.best_curve()[-1][1]
    print(f"nq={NQ} ||c||_1={c1} E*={Estar:.6f}")
    TOLS=(1e-1, 1e-2, 1e-3)
    for S in (10**4, 10**5, 10**6, 10**8):
        floor = c1/np.sqrt(S)
        row={}
        for nm,f,lr in (('GD 0.01',gd,0.01),('GD 0.3',gd,0.3),('Adam 0.1',adam,0.1),('L-BFGS',None,0)):
            curves=[]
            for sd in range(3):
                o=ShotOracle(fn,S,c1,seed=sd)
                if f is None: lbfgs(o,p0,600)
                else: f(o,p0,lr,600)
                curves.append(o.best_curve())
            row[nm]={f"{t:g}": (lambda v: (float(np.mean(v)) if v else None, len(v)))
                     ([c for c in (calls_to_reach(cu,Estar,t) for cu in curves) if c])
                     for t in TOLS}
        res[S]=dict(noise_floor=floor, **{k:{t:list(v) for t,v in r.items()} for k,r in row.items()})
        print(f"  S={S:>9} (sigma_E={floor:.4f}): " + " | ".join(
            f"{k}: " + ",".join(f"{t}:{'--' if v[0] is None else int(v[0])}" for t,v in r.items())
            for k,r in row.items()), flush=True)
    json.dump(res, open(f"shots_nq{NQ}.json","w"), indent=1)
