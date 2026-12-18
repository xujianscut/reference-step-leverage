"""Scenario sweep, cost to target: per (depth, h), the best base alone against the best Koopman-surrogate-on-base
combination, cost to reach E0+tol in thousands of circuit evaluations (units of tab_qbase), mean +- s.d. over the
seven seeds. Best = lowest mean cost; a seed that never reaches the target within the 1000-gradient budget counts
at the budget, and such seeds are counted. Also: the same with the choice made on seeds 1-3 and reported on 4-7,
and the number of seeds in which the chosen surrogate combination is cheaper than the chosen base alone.
usage: python3 reachscen.py res_scen [OUT_TEX]"""
import json, glob, sys, numpy as np
RES = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else None
BASES = ['gd:1e-3', 'gd:3e-3', 'gd:1e-2', 'gd:3e-2', 'adam:3e-3', 'adam:1e-2', 'adam:3e-2', 'adam:1e-1']
WIDE = ['gd:1e-1', 'gd:3e-1', 'gd:1', 'adam:3e-1', 'adam:1']   # base-alone only: wider step grid
NS = [0, 20, 100, 1000]; SEEDS = list(range(1, 8)); TOLS = [1e-2, 1e-3, 1e-6]
R = {}
for f in glob.glob(f'{RES}/sc_*.json'):
    r = json.load(open(f)); a = r['args']; R[(a['depth'], a['h'], a['seed'], a['base'], a['ndmd'])] = r
assert len(R) == 9*7*(len(BASES)*len(NS) + len(WIDE)), len(R)
def cost(r, tol):   # thousands of circuit evaluations; None if never reached
    t = r['Egs'] + tol
    return next((u/1e3 for u, e in r['curve'] if e <= t), None)
def name(k):
    b, N = k; o, lr = b.split(':'); o = 'GD' if o == 'gd' else 'Adam'
    m, _, ex = f'{float(lr):.0e}'.partition('e'); ex = int(ex)
    s = f'${o}\\ 10^{{{ex}}}$' if m == '1' else f'${o}\\ {m}{{\\times}}10^{{{ex}}}$'
    return s if N == 0 else s[:-1] + f',\\ N{{=}}{N}$'
rows = []
for d in (10, 50, 250):
    for h in (0.5, 1.0, 2.0):
        keys = [(b, N) for b in BASES for N in NS] + [(b, 0) for b in WIDE]
        line = {}
        for tol in TOLS:
            cap = 1000*R[(d, h, 1, 'gd:1e-2', 0)]['GU']/1e3
            C = {k: np.array([cost(R[(d, h, s) + k], tol) or cap for s in SEEDS]) for k in keys}
            fail = {k: sum(cost(R[(d, h, s) + k], tol) is None for s in SEEDS) for k in keys}
            ka = min((k for k in keys if k[1] == 0), key=lambda k: C[k].mean())
            kq = min((k for k in keys if k[1] > 0), key=lambda k: C[k].mean())
            ha = min((k for k in keys if k[1] == 0), key=lambda k: C[k][:3].mean())
            hq = min((k for k in keys if k[1] > 0), key=lambda k: C[k][:3].mean())
            line[tol] = dict(ka=ka, kq=kq, a=C[ka], q=C[kq], fa=fail[ka], fq=fail[kq],
                             win=int(np.sum(C[kq] < C[ka])), hr=C[ha][3:].mean()/C[hq][3:].mean())
            L = line[tol]
            print(f'p={5*d:4d} h={h:g} tol {tol:.0e}: alone {L["a"].mean():7.1f}+-{L["a"].std(ddof=1):6.1f} {ka} f{L["fa"]}'
                  f' | quack {L["q"].mean():7.1f}+-{L["q"].std(ddof=1):6.1f} {kq} f{L["fq"]} | x{L["a"].mean()/L["q"].mean():5.2f}'
                  f' cheaper {L["win"]}/7 | held-out x{L["hr"]:5.2f}')
        rows.append((d, h, line))
if OUT:
    T = []
    for d, h, line in rows:
        c = [f'${5*d}$', f'${h:g}$']
        for tol in (1e-2, 1e-3):
            L = line[tol]
            c += [f'{L["a"].mean():.0f}', f'{L["q"].mean():.0f}', f'{L["a"].mean()/L["q"].mean():.2f}', f'{L["win"]}/7']
        T.append(' & '.join(c) + r' \\')
    open(OUT, 'w').write(r"""\begin{tabular}{rrrrrrrrrr}
\toprule
& & \multicolumn{4}{c}{to $E_0{+}10^{-2}$ ($\times10^3$)} & \multicolumn{4}{c}{to $E_0{+}10^{-3}$ ($\times10^3$)} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
$p$ & $h$ & best base & best surrogate & ratio & cheaper & best base & best surrogate & ratio & cheaper \\
\midrule
""" + '\n'.join(T) + '\n\\bottomrule\n\\end{tabular}\n')
    print('wrote', OUT)
