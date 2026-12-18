import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Does SPSA's advantage grow with p, as its 2-evaluations-per-step cost implies?
A parameter-shift gradient costs 2p circuit evaluations; SPSA costs 2 regardless of p.
Testing it only at n=8 (p=48) would judge it at the size least favourable to it."""
import sys, numpy as np, json
sys.path.insert(0,f'{_ROOT}/harness')
from harness import make
from counter2 import Oracle2, units_to_reach
from spsa import spsa
out={}
for NQ in (8, 20, 40):
    row={}
    for seed in (2025, 7, 42):
        fn, npar, p0, _ = make(NQ, 3, seed=seed)
        ref = Oracle2(fn, npar); pp=p0.copy()
        for _ in range(6000): e,g=ref.grad(pp); pp=pp-0.01*g
        Estar = ref.best_curve()[-1][1]
        o = Oracle2(fn, npar); spsa(o, p0, 60000, seed=seed, budget=ref.units)
        c = o.best_curve()
        oa = Oracle2(fn, npar); p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
        for t in range(1, 4000):
            e,g = oa.grad(p); m=.9*m+.1*g; v=.999*v+.001*g*g
            p = p-0.1*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        row.setdefault('spsa',[]).append(units_to_reach(c,Estar,1e-3))
        row.setdefault('adam',[]).append(units_to_reach(oa.best_curve(),Estar,1e-3))
        row.setdefault('p',[]).append(npar)
    f=lambda v:[x for x in v if x]
    print(f"  n={NQ:2d} p={row['p'][0]:3d}: SPSA {np.mean(f(row['spsa'])) if f(row['spsa']) else None} "
          f"({len(f(row['spsa']))}/3)   Adam {np.mean(f(row['adam'])):.0f} ({len(f(row['adam']))}/3)", flush=True)
    out[NQ]=row
json.dump(out, open("spsa_scale.json","w"), indent=1, default=str)
