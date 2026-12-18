import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Baseline-fairness check: is OUR conclusion sensitive to the optimizer hyperparameters?
The paper argues prior speedups depend on the baseline's step size. It would be incoherent
not to show how our own conclusion moves across that same axis. We sweep eta far wider than
the three-point grid used to pick the reported settings."""
import sys, numpy as np, json
sys.path.insert(0,f'{_ROOT}/harness')
from harness import make
from counter2 import Oracle2, units_to_reach

def gd(o,p0,lr,it,bud):
    p=p0.copy()
    for _ in range(it):
        if o.units>bud: return
        e,g=o.grad(p); p=p-lr*g
def adam(o,p0,lr,it,bud,b1=.9,b2=.999,eps=1e-8):
    p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
    for t in range(1,it+1):
        if o.units>bud: return
        e,g=o.grad(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)

NQ=int(sys.argv[1]); out={}
GRID_GD   = [0.01,0.03,0.05,0.1,0.2,0.3,0.5,0.7,1.0]
GRID_ADAM = [0.003,0.01,0.02,0.05,0.1,0.2,0.3,0.5]
for seed in (2025,7,42):
    fn,npar,p0,_=make(NQ,3,seed=seed)
    ref=Oracle2(fn,npar); pp=p0.copy()
    for _ in range(6000): e,g=ref.grad(pp); pp=pp-0.01*g
    Estar=ref.best_curve()[-1][1]; BUD=ref.units
    for nm,grid,f in (("GD",GRID_GD,gd),("Adam",GRID_ADAM,adam)):
        for lr in grid:
            o=Oracle2(fn,npar); f(o,p0,lr,4000,BUD)
            r=units_to_reach(o.best_curve(),Estar,1e-3)
            out.setdefault(nm,{}).setdefault(str(lr),[]).append(r)
    print(f"  seed {seed} done", flush=True)
json.dump(dict(res=out, nq=NQ), open(f"lrsens_nq{NQ}.json","w"), indent=1, default=str)
for nm in out:
    print(f"{nm}:")
    for lr,v in out[nm].items():
        ok=[x for x in v if x]
        print(f"   eta={lr:>6}: {'--' if not ok else f'{np.mean(ok)/1000:.1f}k'}  ({len(ok)}/{len(v)})")
