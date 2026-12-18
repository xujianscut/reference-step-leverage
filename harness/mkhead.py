import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Head-to-head table: per-seed queries to target for classical optimizers vs the released
surrogate implementation, plus the plotted-vs-actual query-count ratio."""
import sys, json, glob, os, numpy as np
sys.path.insert(0,f'{_ROOT}/harness')
from harness import make, vqe, calls_to_reach
from counter import OracleCounter
from scipy.optimize import minimize
OUT=f"{_ROOT}/paper"
def adam(oc,p0,lr,it,b1=.9,b2=.999,eps=1e-8):
    p=p0.copy(); m=np.zeros_like(p); v=np.zeros_like(p)
    for t in range(1,it+1):
        e,g=oc(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
def lbfgs(oc,p0,it):
    minimize(lambda x: float(oc(x)[0]), p0, jac=lambda x: np.asarray(oc.fn(x)[1],dtype=float),
             method='L-BFGS-B', options=dict(maxiter=it,maxfun=it))

per_p={8:48,20:120,40:240}
rows=[]; ratios=[]
for NQ in (8,20,40):
    per={k:[] for k in ('base','gd3','adam','lbfgs','pal_calls','pal_gap','ratio',
                        'g_gd3','g_adam','g_lbfgs')}
    for f in sorted(glob.glob(f"{_ROOT}/harness/palqo_nq{NQ}_s*.json")):
        d=json.load(open(f)); seed=d['seed']
        fn,npar,p0,_=make(NQ,3,seed=seed)
        oc=OracleCounter(fn); vqe(oc,p0,0.01,6000); Estar=oc.best_curve()[-1][1]
        per['base'].append(calls_to_reach(oc.best_curve(),Estar,1e-3))
        # PALQO's own cost: the PALQO_SAMPLE trajectory points it consumes from the warm-up,
        # its 18 acceptance evaluations (energy only), and the gradient calls of its inner loop.
        # The remaining warm-up steps belong to the comparison arm, not to PALQO.
        PS=2; n_grad=d['n_palqo']-18+PS; n_energy=18
        B=n_grad                       # matched budget for the classical arms, in gradient calls
        for key,f_ in (('gd3',lambda o: vqe(o,p0,0.3,3000)),
                       ('adam',lambda o: adam(o,p0,0.1,3000)),
                       ('lbfgs',lambda o: lbfgs(o,p0,3000))):
            o=OracleCounter(fn); f_(o); c=o.best_curve()
            per[key].append(calls_to_reach(c,Estar,1e-3))
            per['g_'+key].append([e for k,e in c if k<=B][-1]-Estar)   # gap at the surrogate's own budget
        pal=d['curve']; palbest=min(e for _,e in pal)
        per['pal_calls'].append((n_grad,n_energy)); per['pal_gap'].append(palbest-Estar)
        per['ratio'].append((n_grad+n_energy)/max(d['plotted_points'],1))
    G=2; P=per_p[NQ]
    def to_units_grad(c):   return None if c is None else c*2*P*G
    for key in ('base','gd3','adam','lbfgs'):
        per[key]=[to_units_grad(x) for x in per[key]]
    per['pal_calls']=[ ne*G + ng*2*P*G for ng,ne in per['pal_calls'] ]
    def m(k, fmt="{:.0f}", scale=1.0):
        v=[x/scale for x in per[k] if x is not None]
        return (fmt.format(np.mean(v))+("$\\pm$"+fmt.format(np.std(v,ddof=1)) if len(v)>1 else "")) if v else "--"
    K=1000.0
    rows.append(f"${NQ}$ & {m('base','{:.0f}',K)} & {m('gd3','{:.0f}',K)} & {m('adam','{:.0f}',K)} & "
                f"{m('lbfgs','{:.0f}',K)} & {m('pal_calls','{:.0f}',K)} & {m('g_gd3','{:.3f}')} & "
                f"{m('g_adam','{:.3f}')} & {m('g_lbfgs','{:.3f}')} & {m('pal_gap','{:.3f}')} & "
                f"{m('ratio','{:.1f}')}")
    ratios += per['ratio']
hdr=(r"& \multicolumn{4}{c}{circuit evaluations to reach $E^\star$ ($\times10^3$)} & & \multicolumn{4}{c}{gap at the surrogate's own budget} & \\"
     "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){7-10}" "\n"
     r"$n$ & GD $\eta{=}0.01$ & GD $\eta{=}0.3$ & Adam & L-BFGS & surrogate"
     r" & GD $\eta{=}0.3$ & Adam & L-BFGS & surrogate & ratio")
tab=[r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule", hdr+r" \\", r"\midrule"] + \
    [r+r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/tab_head.tex","w").write("\n".join(tab)+"\n")
print("\n".join(tab)); print(f"\nmean plotted ratio = {np.mean(ratios):.1f}x over {len(ratios)} runs")
