"""Kill test 2 summary: true gap of the committed iterate at fixed budgets (gradient-equivalents),
best arm per family chosen by mean gap at that budget; and cost to first reach E0+tol.
usage: python3 sumnoisy.py res_noisy"""
import json, glob, sys, numpy as np
from scipy.stats import wilcoxon
R = {}
for fn in glob.glob(f'{sys.argv[1]}/nz_*.json'):
    r = json.load(open(fn)); a = r['args']; R[(a['h'], a['S'], a['seed'], a['arm'])] = r
fam = lambda a: a.split(':')[0]
FAMS = ['gd', 'adam', 'lbfgs', 'dmd']
def gap_at(r, B):
    u = B*r['GU']; g = None
    for uu, e in r['trace']:
        if uu <= u: g = e - r['Egs']
    return g
def reach(r, tol):
    return next((u/r['GU'] for u, e in r['trace'] if e - r['Egs'] <= tol), np.inf)
for h in sorted({k[0] for k in R}):
    for S in sorted({k[1] for k in R}):
        arms = sorted({k[3] for k in R if k[0] == h and k[1] == S})
        seeds = sorted({k[2] for k in R if k[0] == h and k[1] == S})
        arms = [a for a in arms if all((h, S, s, a) in R for s in seeds)]
        print(f'\n--- h={h:g} S={S:g} ({len(seeds)} seeds, {len(arms)} arms, sigma={R[(h,S,seeds[0],arms[0])]["sigma"]:.3f})')
        for B in (50, 200, 1000):
            V = {a: np.array([gap_at(R[(h, S, s, a)], B) for s in seeds]) for a in arms}
            best = {fm: min([a for a in arms if fam(a) == fm], key=lambda a: V[a].mean())
                    for fm in FAMS if any(fam(a) == fm for a in arms)}
            o = min([best[f] for f in best if f != 'dmd'], key=lambda a: V[a].mean())
            line = '  '.join(f'{f}={V[best[f]].mean():.2e}({best[f].split(":",1)[1]})' for f in best)
            w = int(np.sum(V[best['dmd']] < V[o])) if 'dmd' in best else -1
            print(f'  B={B:4d} gap: {line} | dmd better than {o}: {w}/{len(seeds)}')
        for tol in (1e-2, 1e-3):
            C = {a: np.array([reach(R[(h, S, s, a)], tol) for s in seeds]) for a in arms}
            med = {a: np.median(C[a]) for a in arms}
            best = {fm: min([a for a in arms if fam(a) == fm], key=lambda a: med[a])
                    for fm in FAMS if any(fam(a) == fm for a in arms)}
            line = '  '.join(f'{f}={med[best[f]]:.0f}g[{int(np.isfinite(C[best[f]]).sum())}]' for f in best)
            print(f'  to E0+{tol:.0e}, median grads [n reached]: {line}')

# total-shot view: each family picks its best (arm, S); cost = circuit evaluations x S to reach E0+tol
print('\n=== total shots to E0+tol, each family free to pick arm and S (median over seeds; [n reached]) ===')
for h in sorted({k[0] for k in R}):
    Ss = sorted({k[1] for k in R if k[0] == h}); seeds = sorted({k[2] for k in R if k[0] == h})
    for tol in (1e-2, 1e-3):
        out = []
        for fm in FAMS:
            best = None
            for S in Ss:
                for a in {k[3] for k in R if k[0] == h and k[1] == S and fam(k[3]) == fm}:
                    if not all((h, S, s, a) in R for s in seeds): continue
                    c = np.array([reach(R[(h, S, s, a)], tol)*R[(h, S, s, a)]['GU']*S for s in seeds])
                    m = np.median(c)
                    if best is None or m < best[0]: best = (m, a, S, int(np.isfinite(c).sum()))
            if best: out.append(f'{fm}={best[0]:.2e}({best[1].split(":",1)[1]},S={best[2]:g})[{best[3]}]')
        print(f'h={h:g} tol={tol:.0e}: ' + '  '.join(out))
