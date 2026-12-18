import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, time, json
sys.path.insert(0,f'{_ROOT}/harness')
from harness import *
from scipy.optimize import minimize

NQ, DEPTH = int(sys.argv[1]), 3
SEEDS = [2025, 7, 42, 11, 99]
def momentum(oc,p0,lr,beta,it):
    p=p0.copy(); v=np.zeros_like(p)
    for _ in range(it):
        e,g=oc(p); v=beta*v+g; p=p-lr*v
def adam(oc,p0,lr,it,b1=0.9,b2=0.999,eps=1e-8):
    p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
    for t in range(1,it+1):
        e,g=oc(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
def lbfgs(oc,p0,it):
    minimize(lambda x: float(oc(x)[0]), p0, jac=lambda x: np.asarray(oc.fn(x)[1],dtype=float),
             method='L-BFGS-B', options=dict(maxiter=it,maxfun=it))

out={}
for seed in SEEDS:
    fn,npar,p0,Egs = make(NQ,DEPTH,seed=seed)
    oc0=OracleCounter(fn); vqe(oc0,p0,0.01,6000); Estar=oc0.best_curve()[-1][1]
    base=calls_to_reach(oc0.best_curve(),Estar,1e-3)
    row={'Estar':Estar,'Egs':Egs,'base':base,'npar':npar}
    for nm,f in [('GD lr=0.1',lambda oc: vqe(oc,p0,0.1,6000)),
                 ('GD lr=0.3',lambda oc: vqe(oc,p0,0.3,6000)),
                 ('momentum .03/.9',lambda oc: momentum(oc,p0,0.03,0.9,6000)),
                 ('Adam lr=0.1',lambda oc: adam(oc,p0,0.1,6000)),
                 ('L-BFGS-B',lambda oc: lbfgs(oc,p0,6000))]:
        oc=OracleCounter(fn); f(oc)
        n=calls_to_reach(oc.best_curve(),Estar,1e-3)
        row[nm]={'calls':n,'speedup':(base/n if n else None),'bestE':oc.best_curve()[-1][1]}
    out[seed]=row
    print(f"seed {seed}: npar={npar} Egs={Egs:.4f} E*={Estar:.6f} baseGD(lr.01)={base}", flush=True)
    for nm in ['GD lr=0.1','GD lr=0.3','momentum .03/.9','Adam lr=0.1','L-BFGS-B']:
        d=row[nm]; sp=f"{d['speedup']:.1f}x" if d['speedup'] else "n/a"
        print(f"    {nm:18s} calls={str(d['calls']):>6}  {sp:>8}  bestE={d['bestE']:.6f}", flush=True)
json.dump(out, open(f"opt_nq{NQ}.json","w"), indent=1)
