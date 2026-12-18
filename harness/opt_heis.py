import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, json
sys.path.insert(0,f'{_ROOT}/harness')
from heis import make_heis
from counter import OracleCounter
from harness import calls_to_reach, vqe
from scipy.optimize import minimize
NQ=int(sys.argv[1]); D=3
def momentum(oc,p0,lr,b,it):
    p=p0.copy(); v=np.zeros_like(p)
    for _ in range(it): e,g=oc(p); v=b*v+g; p=p-lr*v
def adam(oc,p0,lr,it,b1=.9,b2=.999,eps=1e-8):
    p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
    for t in range(1,it+1):
        e,g=oc(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
def lbfgs(oc,p0,it):
    minimize(lambda x: float(oc(x)[0]), p0, jac=lambda x: np.asarray(oc.fn(x)[1],dtype=float),
             method='L-BFGS-B', options=dict(maxiter=it,maxfun=it))
out={}
for seed in [2025,7,42,11,99]:
    fn,npar,p0,Egs = make_heis(NQ,D,seed=seed)
    oc0=OracleCounter(fn); vqe(oc0,p0,0.01,6000); Estar=oc0.best_curve()[-1][1]
    base=calls_to_reach(oc0.best_curve(),Estar,1e-3); row={'base':base,'Estar':Estar,'Egs':Egs}
    for nm,f in [('GD lr=0.3',lambda oc: vqe(oc,p0,0.3,6000)),
                 ('momentum .03/.9',lambda oc: momentum(oc,p0,0.03,0.9,6000)),
                 ('Adam lr=0.1',lambda oc: adam(oc,p0,0.1,6000)),
                 ('L-BFGS-B',lambda oc: lbfgs(oc,p0,6000))]:
        oc=OracleCounter(fn); f(oc); n=calls_to_reach(oc.best_curve(),Estar,1e-3)
        row[nm]={'calls':n,'speedup':(base/n if n else None)}
    out[seed]=row
    print(f"seed {seed}: Egs={Egs:.4f} E*={Estar:.6f} baseGD={base} | " +
          " ".join(f"{k}={row[k]['calls']}({row[k]['speedup']:.0f}x)" if row[k]['speedup'] else f"{k}=n/a"
                   for k in ['GD lr=0.3','momentum .03/.9','Adam lr=0.1','L-BFGS-B']), flush=True)
json.dump(out, open(f"heis_nq{NQ}.json","w"), indent=1)
