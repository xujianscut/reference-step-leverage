"""Tables for the revised Appendix H.1.
tab_scen:  per (p, h), cost to E0+1e-3 (thousands of circuit evaluations, mean over 7 seeds): best GD/Adam
           alone, best L-BFGS, best Koopman combination; ratio best-other/surrogate, seeds in which the
           surrogate is cheaper, exact two-sided Wilcoxon signed-rank p on the paired per-seed costs.
tab_scen_noisy: p=250, Gaussian shot model, total shots (circuit evaluations x S) to E0+tol, median over
           7 seeds, each family free to choose its arm and S in {1e3, 1e4, 1e5}.
usage: python3 mkscen2tab.py res_scen res_scen2 res_noisy OUTDIR"""
import json, glob, sys, numpy as np
from scipy.stats import wilcoxon
OLD, NEW, NZ, OUT = sys.argv[1:5]
SEEDS = list(range(1, 8))
R = {}
for f in glob.glob(f'{OLD}/sc_*.json'):
    r = json.load(open(f)); a = r['args']; o, lr = a['base'].split(':')
    R[(a['depth'], a['h'], a['seed'], f'{o}:{lr}' if a['ndmd'] == 0 else f'dmd:{o}:{lr}:{a["ndmd"]}')] = r
for f in glob.glob(f'{NEW}/sc_*lbfgs*.json'):
    r = json.load(open(f)); a = r['args']; R[(a['depth'], a['h'], a['seed'], a['arm'])] = r
assert sum(1 for k in R if k[3].startswith('lbfgs')) == 9*7*2, 'L-BFGS runs incomplete'
assert sum(1 for k in R if k[3].startswith('dmd')) == 9*7*8*3
def fam(a): return 'dmd' if a.startswith('dmd') else 'lbfgs' if a.startswith('lbfgs') else 'fo'
def cost(r, tol, cap):
    t = r['Egs'] + tol
    return next((u/1e3 for u, e in r['curve'] if e <= t), cap)
rows = []; summ = []
for d in (10, 50, 250):
    for h in (0.5, 1.0, 2.0):
        arms = sorted({k[3] for k in R if k[0] == d and k[1] == h})
        cap = 1000*R[(d, h, 1, 'gd:1e-2')]['GU']/1e3
        c = [f'${5*d}$', f'${h:g}$']
        for tol in (1e-2, 1e-3):
            C = {a: np.array([cost(R[(d, h, s, a)], tol, cap) for s in SEEDS]) for a in arms}
            best = {f: min([a for a in arms if fam(a) == f], key=lambda a: C[a].mean()) for f in ('fo', 'lbfgs', 'dmd')}
            ko = min((best['fo'], best['lbfgs']), key=lambda a: C[a].mean()); kd = best['dmd']
            diff = C[ko] - C[kd]
            p = 1.0 if np.all(diff == 0) else wilcoxon(C[ko], C[kd], method='exact').pvalue
            ratio = C[ko].mean()/C[kd].mean()
            c += [f'{C[best["fo"]].mean():.0f}', f'{C[best["lbfgs"]].mean():.0f}', f'{C[kd].mean():.0f}',
                  f'{ratio:.2f}', f'{int(np.sum(C[kd] < C[ko]))}/7', f'{p:.3f}']
            summ.append((5*d, h, tol, ratio, int(np.sum(C[kd] < C[ko])), p, best['lbfgs'],
                          C[best['fo']].mean()/C[kd].mean()))
        rows.append(' & '.join(c) + r' \\')
for s in summ: print(s)
open(f'{OUT}/tab_scen.tex', 'w').write(r"""\begin{tabular}{rrrrrrrrrrrrrr}
\toprule
& & \multicolumn{6}{c}{to $E_0{+}10^{-2}$ ($\times10^3$)} & \multicolumn{6}{c}{to $E_0{+}10^{-3}$ ($\times10^3$)} \\
\cmidrule(lr){3-8}\cmidrule(lr){9-14}
$p$ & $h$ & GD/Adam & L-BFGS & surr. & ratio & cheaper & $p_{\mathrm{W}}$ & GD/Adam & L-BFGS & surr. & ratio & cheaper & $p_{\mathrm{W}}$ \\
\midrule
""" + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

# ---------------- finite sampling, total shots ----------------
N = {}
for f in glob.glob(f'{NZ}/nz_*.json'):
    r = json.load(open(f)); a = r['args']; N[(a['h'], a['S'], a['seed'], a['arm'])] = r
assert len(N) == 588, len(N)
def nfam(a): return {'gd': 'GD', 'adam': 'Adam', 'lbfgs': 'L-BFGS', 'dmd': 'surrogate'}[a.split(':')[0]]
def reach_shots(r, tol, S):
    u = next((u for u, e in r['trace'] if e - r['Egs'] <= tol), None)
    return np.inf if u is None else u*S
nrows = []
for h in (1.0, 2.0):
    for tol in (1e-2, 1e-3):
        best = {}
        for (hh, S, s, a) in N:
            if hh != h or s != 1: continue
            v = np.array([reach_shots(N[(h, S, ss, a)], tol, S) for ss in SEEDS])
            m = np.median(v); f = nfam(a)
            if f not in best or m < best[f][0]: best[f] = (m, a, S, int(np.isfinite(v).sum()))
        cells = [f'${h:g}$', f'$10^{{{int(np.log10(tol))}}}$']
        for f in ('GD', 'Adam', 'L-BFGS', 'surrogate'):
            m, a, S, n = best[f]
            cells.append(f'{m/1e6:.0f}' + (f'~({n}/7)' if n < 7 else '') + f' [$10^{{{int(np.log10(S))}}}$]')
        other = min(best[f][0] for f in ('GD', 'Adam', 'L-BFGS'))
        cells.append(f'{other/best["surrogate"][0]:.2f}')
        nrows.append(' & '.join(cells) + r' \\'); print(h, tol, {f: (round(best[f][0]/1e6), best[f][1], best[f][2]) for f in best})
open(f'{OUT}/tab_scen_noisy.tex', 'w').write(r"""\begin{tabular}{llrrrrr}
\toprule
$h$ & to $E_0{+}$ & GD & Adam & L-BFGS & surrogate & ratio \\
\midrule
""" + '\n'.join(nrows) + '\n\\bottomrule\n\\end{tabular}\n')
print('wrote tables')
