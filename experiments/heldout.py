"""Held-out selection on the 5-qubit scenario sweep (tab_scen).

For each problem (p, h) and tolerance, every split of the seven seeds into three for selection
and four for testing (35 splits) picks, within each family, the arm with the lowest mean cost on
the three selection seeds (ties broken by name), and reports its mean cost on the four test
seeds. A run that never reaches the target is charged the budget of 1000 gradients. Families:
GD/Adam alone, L-BFGS, the Koopman surrogate on any base, and, on the same GD grid and scan
lengths, the Koopman surrogate and a straight-line extrapolation x4 + k (x4 - x3).
The splits share seeds, so the 35 values describe sensitivity to the selection, not 35
independent trials.
usage: python3 heldout.py res_scen res_scen2 OUT_TEX [--post]"""
import json, glob, sys, statistics as st
from itertools import combinations
from rescore import rescore_run, reach
OLD, NEW, OUT = sys.argv[1:4]; POST = '--post' in sys.argv
SEEDS = tuple(range(1, 8)); SPLITS = list(combinations(SEEDS, 3)); TOLS = (1e-2, 1e-3)
R = {}
for folder in (OLD, NEW):
    files = sorted(glob.glob(f'{folder}/sc_*.json')); assert files, folder
    for f in files:
        d = json.load(open(f)); a = d['args']
        arm = a.get('arm') or (a['base'] if not a['ndmd'] else f"dmd:{a['base']}:{a['ndmd']}")
        if arm.startswith('gdls:'): continue          # incomplete grid, not reported
        assert a['budget'] == 1000 and a['nq'] == 5
        c = rescore_run(d, arm) if POST else d['curve']
        for tol in TOLS:
            g = R.setdefault((tol, d['p'], a['h']), {}).setdefault(arm, {})
            assert a['seed'] not in g; g[a['seed']] = reach(c, d['Egs'] + tol)
assert len(R) == 18
FAM = dict(fo=('gd:', 'adam:'), lb=('lbfgs:',), sur=('dmd:',), dgd=('dmd:gd:',), lin=('lin:gd:',))
rows = {}
for (tol, p, h), C in sorted(R.items()):
    cap = 1000*4*p
    grid = {k: sorted(x for x in C if x.startswith(v)) for k, v in FAM.items()}
    assert [len(grid[k]) for k in FAM] == [13, 2, 24, 12, 12], [len(grid[k]) for k in FAM]
    assert [x[4:] for x in grid['dgd']] == [x[4:] for x in grid['lin']]
    for x in C: assert sorted(C[x]) == list(SEEDS), (tol, p, h, x)
    m = lambda arm, S: st.mean(cap if C[arm][s] is None else C[arm][s] for s in S)
    lb, fo, ln = [], [], []
    for tr in SPLITS:
        te = [s for s in SEEDS if s not in tr]
        pick = {k: min(g, key=lambda x: (m(x, tr), x)) for k, g in grid.items()}
        c = {k: m(pick[k], te) for k in grid}
        lb.append(c['lb']/c['sur']); fo.append(c['fo']/c['sur']); ln.append(c['lin']/c['dgd'])
    rows[(tol, p, h)] = (sum(x < 1 for x in lb), st.median(lb), st.median(fo), st.median(ln),
                         sum(x > 1 for x in ln))
tab = [r'\begin{tabular}{rrrrrrrrrr}', r'\toprule',
       r'& & \multicolumn{4}{c}{to $E_0{+}10^{-2}$} & \multicolumn{4}{c}{to $E_0{+}10^{-3}$} \\',
       r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}',
       r'$p$ & $h$ & L-BFGS & $\frac{\text{L-BFGS}}{\text{surr.}}$ & $\frac{\text{GD/Adam}}{\text{surr.}}$ & $\frac{\text{line}}{\text{DMD}}$'
       r' & L-BFGS & $\frac{\text{L-BFGS}}{\text{surr.}}$ & $\frac{\text{GD/Adam}}{\text{surr.}}$ & $\frac{\text{line}}{\text{DMD}}$ \\',
       r'\midrule']
for p in (50, 250, 1250):
    for h in (0.5, 1.0, 2.0):
        cells = []
        for tol in TOLS:
            n, l, f, q, _ = rows[(tol, p, h)]
            cells += [f'{n}/35', f'{l:.2f}', f'{f:.2f}', f'{q:.2f}']
        tab.append(f'${p}$ & ${h:g}$ & ' + ' & '.join(cells) + r' \\')
tab += [r'\bottomrule', r'\end{tabular}']
open(OUT, 'w').write('\n'.join(tab) + '\n'); print('wrote', OUT, '(post-update)' if POST else '')
for k, v in sorted(rows.items()): print(k, v)
