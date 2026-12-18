"""Summarise res_scen: per (depth, h), the best tuned base alone against the best QuACK-on-base
combination, at matched budgets of B gradient-equivalents. 'Best' = lowest mean log10 gap over the
seven seeds at that budget (chosen on the evaluated seeds, for both arms).
usage: python3 mkscen.py res_scen [OUT_TEX]"""
import json, glob, sys, collections, numpy as np
RES = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else None
BASES = ['gd:1e-3', 'gd:3e-3', 'gd:1e-2', 'gd:3e-2', 'adam:3e-3', 'adam:1e-2', 'adam:3e-2', 'adam:1e-1']
WIDE = ['gd:1e-1', 'gd:3e-1', 'gd:1', 'adam:3e-1', 'adam:1']   # base-alone only: a wider step grid for the tuned base
NS = [0, 20, 100, 1000]; SEEDS = range(1, 8); BUD = [100, 300, 1000]
R = {}
for f in glob.glob(f'{RES}/sc_*.json'):
    r = json.load(open(f)); a = r['args']
    R[(a['depth'], a['h'], a['seed'], a['base'], a['ndmd'])] = r
def gap_at(r, B):
    u = B*r['GU']; best = np.inf
    for uu, e in r['curve']:
        if uu > u: break
        best = e
    return max(best - r['Egs'], 1e-12)
def reach(r, tol):
    t = r['Egs'] + tol
    v = next((u for u, e in r['curve'] if e <= t), None)
    return None if v is None else v/r['GU']
rows = []
for d in (10, 50, 250):
    for h in (0.5, 1.0, 2.0):
        keys = [(b, N) for b in BASES for N in NS] + [(b, 0) for b in WIDE]
        miss = [(b, N, s) for b, N in keys for s in SEEDS if (d, h, s, b, N) not in R]
        assert not miss, (d, h, len(miss), miss[:3])
        res = {}; hold = {}
        for B in BUD:
            G = {k: np.array([gap_at(R[(d, h, s) + k], B) for s in SEEDS]) for k in keys}
            score = {k: np.mean(np.log10(v)) for k, v in G.items()}
            ka = min((k for k in keys if k[1] == 0), key=score.get)
            kq = min((k for k in keys if k[1] > 0), key=score.get)
            win = int(np.sum(G[kq] < G[ka]))
            res[B] = (ka, kq, 10**score[ka], 10**score[kq], win, G[ka], G[kq])
            # held-out: choose both arms on seeds 1-3, report seeds 4-7
            sc3 = {k: np.mean(np.log10(v[:3])) for k, v in G.items()}
            ha = min((k for k in keys if k[1] == 0), key=sc3.get)
            hq = min((k for k in keys if k[1] > 0), key=sc3.get)
            hold[B] = (ha, hq, 10**np.mean(np.log10(G[ha][3:])), 10**np.mean(np.log10(G[hq][3:])),
                       int(np.sum(G[hq][3:] < G[ha][3:])))
        rows.append((d, h, res, hold))
        print(f'd={d:3d} p={5*d:4d} h={h:g}')
        for B, (ka, kq, ga, gq, win, Ga, Gq) in res.items():
            print(f'   B={B:4d}  alone {ka[0]:9s} gap {ga:.2e} [{Ga.min():.1e},{Ga.max():.1e}]   '
                  f'quack {kq[0]:9s} N={kq[1]:4d} gap {gq:.2e} [{Gq.min():.1e},{Gq.max():.1e}]  '
                  f'ratio {ga/gq:5.2f}  quack lower in {win}/7')
            ha, hq, xa, xq, hw = hold[B]
            print(f'          held-out(4-7): alone {ha[0]} {xa:.2e}  quack {hq[0]} N={hq[1]} {xq:.2e}  lower {hw}/4')
if OUT:
    L = []
    TB = (100, 300)
    for d, h, res, hold in rows:
        cells = [f'${5*d}$', f'${h:g}$']
        for B in TB:
            ka, kq, ga, gq, win, _, _ = res[B]
            cells += [f'{ga:.1e}', f'{gq:.1e}', f'{win}/7']
        L.append(' & '.join(cells) + r' \\')
    open(OUT, 'w').write(r"""\begin{tabular}{rrrrrrrr}
\toprule
& & \multicolumn{3}{c}{budget $100$ gradients} & \multicolumn{3}{c}{budget $300$ gradients} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
$p$ & $h$ & best base & best surrogate & lower & best base & best surrogate & lower \\
\midrule
""" + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n')
    print('wrote', OUT)
