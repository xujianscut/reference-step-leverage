"""Kill test 1: does the Koopman (DMD) scan still win once L-BFGS, an energy-only line search and a
straight-line scan are in the comparison?  Per (depth, h): best arm of each family by mean cost to
E0+tol over seeds 1-7 (failures count at the 1000-gradient cap), plus held-out (choose on 1-3,
report 4-7) and the per-seed paired comparison of chosen DMD vs chosen best non-DMD.
usage: python3 reachscen2.py res_scen res_scen2"""
import json, glob, sys, numpy as np
from scipy.stats import wilcoxon
OLD, NEW = sys.argv[1], sys.argv[2]
SEEDS = list(range(1, 8)); TOLS = [1e-2, 1e-3]
R = {}
for f in glob.glob(f'{OLD}/sc_*.json'):
    r = json.load(open(f)); a = r['args']
    o, lr = a['base'].split(':')
    arm = (f'{o}:{lr}' if a['ndmd'] == 0 else f'dmd:{o}:{lr}:{a["ndmd"]}')
    R[(a['depth'], a['h'], a['seed'], arm)] = r
for f in glob.glob(f'{NEW}/sc_*.json'):
    r = json.load(open(f)); a = r['args']; R[(a['depth'], a['h'], a['seed'], a['arm'])] = r
ARMS = sorted({k[3] for k in R})
def fam(arm):
    if arm.startswith('dmd:'): return 'dmd'
    if arm.startswith('lin:'): return 'lin'
    if arm.startswith('lbfgs'): return 'lbfgs'
    if arm.startswith('gdls'): return 'gdls'
    return 'gdadam'
FAMS = ['gdadam', 'lbfgs', 'gdls', 'lin', 'dmd']
def cost(r, tol):
    t = r['Egs'] + tol
    return next((u/1e3 for u, e in r['curve'] if e <= t), None)
for tol in TOLS:
    print(f'\n=== to E0+{tol:.0e} (k evals; mean over 7 seeds, fails at cap) ===')
    print(f'{"p":>5} {"h":>4} | ' + ' | '.join(f'{f:>14}' for f in FAMS) + ' | dmd vs best-other  wins  wilcoxon  held-out')
    for d in (10, 50, 250):
        for h in (0.5, 1.0, 2.0):
            arms = [a for a in ARMS if all((d, h, s, a) in R for s in SEEDS)]
            missing = [a for a in ARMS if a not in arms]
            cap = 1000*R[(d, h, 1, 'gd:1e-2')]['GU']/1e3
            C = {a: np.array([cost(R[(d, h, s, a)], tol) or cap for s in SEEDS]) for a in arms}
            best = {}; hbest = {}
            for fm in FAMS:
                cand = [a for a in arms if fam(a) == fm]
                if cand:
                    best[fm] = min(cand, key=lambda a: C[a].mean())
                    hbest[fm] = min(cand, key=lambda a: C[a][:3].mean())
            others = [best[f] for f in best if f != 'dmd']
            ko = min(others, key=lambda a: C[a].mean()); kd = best['dmd']
            ho = min([hbest[f] for f in hbest if f != 'dmd'], key=lambda a: C[a][:3].mean())
            hr = C[ho][3:].mean()/C[hbest['dmd']][3:].mean()
            try: pv = wilcoxon(C[ko], C[kd]).pvalue
            except ValueError: pv = 1.0
            cells = ' | '.join(f'{C[best[f]].mean():7.1f} {"":6}' if f in best else f'{"-":>14}' for f in FAMS)
            print(f'{5*d:5d} {h:4g} | {cells} | x{C[ko].mean()/C[kd].mean():5.2f} vs {ko:<16} '
                  f'{int(np.sum(C[kd] < C[ko]))}/7  p={pv:.3f}  x{hr:5.2f}'
                  + (f'  [incomplete: {len(missing)} arms]' if missing else ''))
            print(f'{"":11}' + ' | '.join(f'{best[f][-14:]:>14}' if f in best else f'{"":>14}' for f in FAMS))
