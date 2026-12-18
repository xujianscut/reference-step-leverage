"""Wall-clock model (AC point 1): T = R*ell + U*c + T_cl, R = device round trips (jobs), U = circuit
evaluations, c = seconds per circuit evaluation (S shots x time per shot), T_cl = classical surrogate
training.  Batching: one gradient = one job (all shifted circuits in one submission); an L-BFGS
function+gradient call = one job; each PALQO acceptance energy = one job (sequential, decided one at a
time); a Koopman scan of N predicted points = one job (all N known in advance).  T_cl: the fastest
training we measured for that size (favourable to the surrogate), and 0 as a bound.
Each ratio is (mean time of the comparator)/(mean time of the surrogate arm) over the same seeds.
usage: python3 wallclock.py RES_GPU RES_MPS RES_FAITH RES_SCEN RES_SCEN2 OUT_TEX"""
import json, glob, sys, numpy as np
GPU, MPS, FAITH, SC, SC2, OUT = sys.argv[1:7]
REG = [(1, 0.25), (10, 0.25), (60, 0.025)]          # (ell seconds per job, c seconds per circuit)
def T(R, U, tcl, ell, c): return R*ell + U*c + tcl
def L(p): F = sorted(glob.glob(p)); assert F, p; return [json.load(open(f)) for f in F]
rows = []
def row(label, arms_a, arms_b, tcl_b):
    """arms_*: list over seeds of (R, U); tcl_b: classical seconds per run of arm b (the surrogate)."""
    A = np.array(arms_a, float); B = np.array(arms_b, float)
    cells = [f'{A[:,1].mean()/B[:,1].mean():.2f}']
    for ell, c in REG:
        ta = np.mean([T(r, u, 0, ell, c) for r, u in A])
        tb = np.mean([T(r, u, tcl_b, ell, c) for r, u in B])
        tb0 = np.mean([T(r, u, 0, ell, c) for r, u in B])
        cells.append(f'{ta/tb:.2f}' + (f' ({ta/tb0:.2f})' if tcl_b else ''))
    rows.append(f'{label} & ' + ' & '.join(cells) + r' \\')
    print(label, cells)

# ---- physics-informed surrogate: surrogate-then-base vs base alone, and vs Adam ----
SUF = '_pre2000_ep3000_o20_h1_t0_none.json'
TCL = {}
for nq in (8, 20):
    W = [json.load(open(f))['palqo']['wall_train'] for d in (GPU, MPS) for f in glob.glob(f'{d}/pal_n{nq}_e*_s*{SUF}')]; assert W, nq
    TCL[nq] = min(W); print('fastest training', nq, TCL[nq], len(W))
rows.append(r'\multicolumn{5}{l}{\itshape physics-informed surrogate, then base, against \dots} \\')
for nq in (8, 20):
    for eta in (0.01, 0.1, 0.3):
        R = L(f'{GPU}/pal_n{nq}_e{eta:g}_s*{SUF}'); assert len(R) == 5
        GU = 2*R[0]['npar']*2
        R = [r for r in R if r['base']['reach']['0.001'] and r['composite']['reach']['0.001']]   # paired seeds
        base = [(r['base']['reach']['0.001']/GU, r['base']['reach']['0.001']) for r in R]
        comp = []
        for r in R:
            u = r['composite']['reach']['0.001']; pu = r['palqo']['units']
            comp.append((r['palqo']['n_g'] + r['palqo']['n_e'] + (u - pu)/GU, u))
        row(rf'\quad its base alone, $n={nq}$, $\eta={eta:g}$', base, comp, TCL[nq])
        if eta == 0.01:
            print('  paired seeds', len(R))
            ad = [(r['adam']['reach']['0.001']/GU, r['adam']['reach']['0.001']) for r in R]
            keep = (ad, comp)
    # Adam against the best composite of this size (by mean circuit cost)
    best = None
    for eta in (0.01, 0.03, 0.1, 0.3):
        R = L(f'{GPU}/pal_n{nq}_e{eta:g}_s*{SUF}'); GU = 2*R[0]['npar']*2
        R = [r for r in R if r['composite']['reach']['0.001'] and r['adam']['reach']['0.001']] if eta == 0.01 else R
        if any(r['composite']['reach']['0.001'] is None for r in R): continue
        comp = [(r['palqo']['n_g'] + r['palqo']['n_e'] + (r['composite']['reach']['0.001'] - r['palqo']['units'])/GU,
                 r['composite']['reach']['0.001']) for r in R]
        if all(c[1] for c in comp) and (best is None or np.mean([c[1] for c in comp]) < np.mean([c[1] for c in best])):
            best = comp
    row(rf'\quad Adam alone, $n={nq}$ (best $\eta$ for the surrogate)', keep[0], best, TCL[nq])

# ---- Koopman surrogate: round trips reconstructed from the deterministic protocol ----
def qk_R(u, GU, G, N, nsim=4, pieces=25):
    """round trips used by the time the counter reaches u units (scan = one job)."""
    units = R = 0
    for _ in range(pieces):
        for _ in range(nsim):
            if units >= u: return R
            units += GU; R += 1
        if units >= u: return R
        units += N*G; R += 1
    return R + max(0, int(np.ceil((u - units)/GU)))
rows.append(r'\multicolumn{5}{l}{\itshape Koopman surrogate on a base, against \dots} \\')
def faith(base, nd):
    F = {r['args']['seed']: r for r in L(f'{FAITH}/fq_s*_{base.replace(":", "")}_ndmd{nd}.json')}
    return F
for base, nd, tgt, lab in (('gd:3e-3', 20, 'ref+1e-3', r'its base alone, released problem, $E^\star{+}10^{-3}$'),
                           ('gd:1e-2', 1000, 'native1%', r'its base alone, released problem, their criterion')):
    Fq = faith(base, nd); Fa = faith(base, 1000)
    seeds = sorted(s for s in Fq if 'quack' in Fq[s] and s in Fa and 'alone' in Fa[s]); assert len(seeds) == 7, seeds
    GU = 2*1250*2
    a = [(Fa[s]['alone']['reach'][tgt]/GU, Fa[s]['alone']['reach'][tgt]) for s in seeds]
    q = [(qk_R(Fq[s]['quack']['reach'][tgt], GU, 2, nd), Fq[s]['quack']['reach'][tgt]) for s in seeds]
    row(rf'\quad {lab}', a, q, 0)
# scenario cells where the surrogate beat GD/Adam: against L-BFGS
def scen(d, h, arm, old=True):
    out = []
    for s in range(1, 8):
        if old:
            b, N = arm; o, lr = b.split(':')
            r = json.load(open(f'{SC}/sc_n5_d{d}_h{h:g}_s{s}_{o}{lr}_N{N}.json'))
        else:
            r = json.load(open(f'{SC2}/sc_n5_d{d}_h{h:g}_s{s}_{arm.replace(":", "")}.json'))
        u = next((u for u, e in r['curve'] if e <= r['Egs'] + 1e-3), None); assert u, (d, h, arm, s)
        out.append((r, u))
    return out
def best_scen(d, h):
    cand = [(b, N) for b in ('gd:1e-3', 'gd:3e-3', 'gd:1e-2', 'gd:3e-2') for N in (20, 100, 1000)]
    def mc(k):
        try: return np.mean([u for _, u in scen(d, h, k)])
        except AssertionError: return np.inf
    return min(cand, key=mc)
for d, h in ((50, 2.0), (250, 1.0), (250, 2.0)):
    k = best_scen(d, h); GU = 2*5*d*2
    q = [(qk_R(u, GU, 2, k[1]), u) for _, u in scen(d, h, k)]
    lb = min(('lbfgs:5', 'lbfgs:20'), key=lambda a: np.mean([u for _, u in scen(d, h, a, False)]))
    a = [(u/GU, u) for _, u in scen(d, h, lb, False)]
    row(rf'\quad L-BFGS alone, $p={5*d}$, $h={h:g}$, $E_0{{+}}10^{{-3}}$', a, q, 0)
open(OUT, 'w').write(r"""\begin{tabular}{lrrrr}
\toprule
& circuit & \multicolumn{3}{c}{wall-clock, $(\ell, c)$} \\
\cmidrule(lr){3-5}
comparator & evaluations & $(1\,\mathrm{s}, 0.25\,\mathrm{s})$ & $(10\,\mathrm{s}, 0.25\,\mathrm{s})$ & $(60\,\mathrm{s}, 0.025\,\mathrm{s})$ \\
\midrule
""" + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
print('wrote', OUT)
