"""LaTeX tables for the revision, generated from the result json files only.
usage: python3 mktables_main.py RES_GPU RES_MPS OUTDIR
Every table asserts the number of result files it expects so an empty or partial glob fails loudly."""
import json, glob, sys, numpy as np
from scipy.stats import wilcoxon
RES, MPS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
def L(pat, d=RES): return [json.load(open(f)) for f in sorted(glob.glob(f'{d}/{pat}'))]
def m(v, s=1e3, f='{:.0f}'):
    v = [x/s for x in v if x is not None]
    if not v: return '---'
    return f.format(np.mean(v)) + (r'$\pm$' + f.replace('+', '').format(np.std(v, ddof=1)) if len(v) > 1 else '')
def cnt(v): return f'{sum(x is not None for x in v)}/{len(v)}'
def g3(v): return m(v, 1, '{:.3f}')
def write(name, body):
    open(f'{OUT}/{name}.tex', 'w').write(body); print('wrote', name)
SUF = '_pre2000_ep3000_o20_h1_t0_none.json'

# ---------------- E1: the surrogate on a tuned base ----------------
rows = []
ETAS = {8: (0.003, 0.01, 0.03, 0.1, 0.3), 20: (0.01, 0.03, 0.1, 0.3)}
for nq in (8, 20):
    for eta in ETAS[nq]:
        R = L(f'pal_n{nq}_e{eta:g}_s*{SUF}')
        assert len(R) >= 3, (nq, eta, len(R))
        b = [r['base']['reach']['0.001'] for r in R]; c = [r['composite']['reach']['0.001'] for r in R]
        cap = R[0]['ref_units']
        gain = [bb/cc for bb, cc in zip(b, c) if bb and cc]
        if all(x is None for x in b):     # base never reaches inside the reference budget: lower bound
            lo = [cap/cc for cc in c if cc]
            gs = r'$>$' + m(lo, 1, '{:.1f}')
            bs = r'$>$' + f'{cap/1e3:.0f}'
        else:
            assert all(x is not None for x in b), (nq, eta)
            gs = m(gain, 1, '{:.2f}'); bs = m(b)
        pairs = [(bb if bb else cap, cc) for bb, cc in zip(b, c) if cc]     # unreached base counts at the cap
        bb_, cc_ = np.array([x for x, _ in pairs]), np.array([y for _, y in pairs])
        pw = wilcoxon(bb_, cc_, method='exact').pvalue
        fs = f"{int(np.sum(cc_ < bb_))}/{len(pairs)}, {pw:.3f}"
        rows.append(f"${nq}$ & ${eta:g}$ & {bs} & {m([r['palqo']['units'] for r in R])} & "
                    f"{g3([r['palqo']['gap'] for r in R])} & {m(c)}~({cnt(c)}) & {gs} & {fs} \\\\")
    R = [r for r in L(f'pal_n{nq}_e0.01_s*{SUF}') if 'adam' in r]
    assert len(R) >= 3
    best = '; '.join(f"{lab} {m([r[k]['reach']['0.001'] for r in R])}" for k, lab in
                     (('adam', 'Adam'), ('lbfgs', 'L-BFGS')))
    rows.append(rf"\multicolumn{{8}}{{l}}{{\quad\itshape no surrogate, $n={nq}$: {best}}} \\")
    if nq == 8: rows.append(r'\midrule')
write('tab_eta', r"""\begin{tabular}{llrrrrrr}
\toprule
& & base alone & \multicolumn{2}{c}{surrogate's fixed protocol} & surrogate, then base & gain over & faster, \\
\cmidrule(lr){4-5}
$n$ & base $\eta$ & to $E^\star{+}10^{-3}$ & spent & gap at end & to $E^\star{+}10^{-3}$ & its own base & $p_{\mathrm{W}}$ \\
\midrule
""" + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

# ---------------- Koopman, released configuration ----------------
# 5 qubits: the released problem itself (qfaith.RealAmpFn; results in FAITH, from quack_faith_base.py)
# 3 qubits: our reduced configuration (quack_base.py; results in RES)
FAITH = sys.argv[4] if len(sys.argv) > 4 else 'res_faith'
Q = L('quack_*.json')
F = L('fq_*.json', FAITH); assert len(F) >= 100, len(F)
def qsel(nq, d, base, nd=None):
    return [q for q in Q if q['args']['nq'] == nq and q['args']['depth'] == d and q['args']['base'] == base
            and (nd is None or q['args']['ndmd'] == nd)]
def fsel(base, nd=None):
    return [q for q in F if q['args']['base'] == base and (nd is None or q['args']['ndmd'] == nd)]
def reach_c(c, t): return next((u for u, e in c if e <= t), None)
lines = []
def block(lab, nseed, refnat, refc, arms):
    lines.append(rf"\multicolumn{{5}}{{l}}{{\itshape {lab}, {nseed} seeds}} \\")
    lines.append(rf"\quad GD $\eta{{=}}5\times10^{{-6}}$ (their reference) & {m(refnat)} & $1\times$ & {refc/1e3:.0f} & {nseed}/{nseed} \\")
    for nm, nat, tgt in arms:
        sp = [r/x for r, x in zip(refnat, nat) if x]
        lines.append(rf"\quad {nm} & {m(nat)} & ${np.mean(sp):.0f}\times$ & {m(tgt)} & {cnt(tgt)} \\")
# 5 qubits, released problem
rel = fsel('gd:5e-6', 1000); assert len(rel) == 7, len(rel)
seeds = sorted(q['args']['seed'] for q in rel)
def by_seed(R, part, T):
    d = {q['args']['seed']: q[part]['reach'][T] for q in R if part in q}
    assert sorted(d) == seeds, (part, T, sorted(d)); return [d[s] for s in seeds]
refnat = [q['ref_native_units'] for q in sorted(rel, key=lambda q: q['args']['seed'])]
arms = [('Koopman surrogate (released)', by_seed(rel, 'quack', 'native1%'), by_seed(rel, 'quack', 'ref+1e-3'))]
for base, nm in (('gd:1e-2', r'GD $\eta{=}10^{-2}$'), ('adam:1e-2', r'Adam $\eta{=}10^{-2}$')):
    A = fsel(base, 1000)
    arms.append((nm + ', no surrogate', by_seed(A, 'alone', 'native1%'), by_seed(A, 'alone', 'ref+1e-3')))
block(r'released problem ($5$q, depth $250$, $p{=}1250$)', 7, refnat, rel[0]['ref_units'], arms)
# 3 qubits, reduced configuration
rel = qsel(3, 30, 'gd:5e-6', 1000); assert len(rel) == 7, len(rel)
GU = 2*rel[0]['npar']*2; refc = 25000*GU
refs = {r['args']['seed']: json.load(open(f"{RES}/qref_n3_d30_s{r['args']['seed']}.json")) for r in rel}
s3 = sorted(refs)
refnat = [reach_c(refs[s]['curve'], refs[s]['native']) for s in s3]
def by3(R, part, T):
    d = {q['args']['seed']: q[part]['reach'][T] for q in R if part in q}
    assert sorted(d) == s3, (part, T); return [d[s] for s in s3]
arms = [('Koopman surrogate (released)', by3(rel, 'quack', 'native1%'), by3(rel, 'quack', 'ref+1e-3'))]
for base, nm in (('gd:1e-3', r'GD $\eta{=}10^{-3}$'), ('adam:1e-2', r'Adam $\eta{=}10^{-2}$')):
    A = [q for q in qsel(3, 30, base, 1000) if 'alone' in q]
    arms.append((nm + ', no surrogate', by3(A, 'alone', 'native1%'), by3(A, 'alone', 'ref+1e-3')))
block(r'reduced configuration ($3$q, depth $30$, $p{=}180$)', 7, refnat, refc, arms)
write('tab_quack', r"""\begin{tabular}{lrrrr}
\toprule
& \multicolumn{2}{c}{their criterion (1\% of the loss drop)} & \multicolumn{2}{c}{$E^\star{+}10^{-3}$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
method & cost ($\times10^3$) & speedup & cost ($\times10^3$) & succeeded \\
\midrule
""" + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')

# ---------------- Koopman on tuned bases ----------------
def qrow(nm, A, get):
    cells = []
    for T in ('ref+1e-3', 'gs+0.01'):
        cells.append(m([a['alone']['reach'][T] for a in A]))
        for nd in (1000, 100, 20):
            v = [q['quack']['reach'][T] for q in get(nd)]
            cells.append(m(v) + ('' if all(x is not None for x in v) else f'~({cnt(v)})'))
    return f'\\quad {nm} & ' + ' & '.join(cells) + r' \\'
lines = [r"\multicolumn{9}{l}{\itshape released problem, $5$ qubits, depth $250$, 7 seeds} \\"]
for base, nm in (('gd:1e-3', r'GD $10^{-3}$'), ('gd:3e-3', r'GD $3{\times}10^{-3}$'), ('gd:1e-2', r'GD $10^{-2}$'),
                 ('adam:3e-3', r'Adam $3{\times}10^{-3}$'), ('adam:1e-2', r'Adam $10^{-2}$'),
                 ('adam:3e-2', r'Adam $3{\times}10^{-2}$'), ('adam:1e-1', r'Adam $10^{-1}$')):
    A = [q for q in fsel(base, 1000) if 'alone' in q]; assert len(A) == 7, (base, len(A))
    for nd in (100, 20): assert len(fsel(base, nd)) == 7, (base, nd)
    lines.append(qrow(nm, A, lambda nd, b=base: fsel(b, nd)))
lines.append(r"\multicolumn{9}{l}{\itshape reduced configuration, $3$ qubits, depth $30$, 7 seeds} \\")
for base, nm in (('gd:1e-3', r'GD $10^{-3}$'), ('adam:3e-3', r'Adam $3{\times}10^{-3}$'),
                 ('adam:1e-2', r'Adam $10^{-2}$'), ('adam:3e-2', r'Adam $3{\times}10^{-2}$'),
                 ('adam:1e-1', r'Adam $10^{-1}$')):
    A = [q for q in qsel(3, 30, base, 1000) if 'alone' in q]; assert len(A) == 7, (base, len(A))
    lines.append(qrow(nm, A, lambda nd, b=base: qsel(3, 30, b, nd)))
write('tab_qbase', r"""\begin{tabular}{lrrrrrrrr}
\toprule
& \multicolumn{4}{c}{to $E^\star{+}10^{-3}$ ($\times10^3$)} & \multicolumn{4}{c}{to $E_0{+}10^{-2}$ ($\times10^3$)} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
base & alone & $N_{\mathrm{DMD}}{=}1000$ & $100$ & $20$ & alone & $1000$ & $100$ & $20$ \\
\midrule
""" + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')

# ---------------- E2: surrogate hyperparameters (n=8) ----------------
knobs = [('_pre2000_ep3000_o20_h1', 'released defaults'), ('_pre200_ep3000_o20_h1', r'prediction horizon $200$'),
         ('_pre500_ep3000_o20_h1', r'prediction horizon $500$'), ('_pre8000_ep3000_o20_h1', r'prediction horizon $8000$'),
         ('_pre2000_ep1000_o20_h1', r'training epochs $1000$'), ('_pre2000_ep10000_o20_h1', r'training epochs $10000$'),
         ('_pre2000_ep3000_o40_h1', r'outer iterations $40$'), ('_pre2000_ep3000_o20_h0.25', r'width $\times\frac14$'),
         ('_pre2000_ep3000_o20_h4', r'width $\times4$')]
rows = []
for kw, lab in knobs:
    cells = [lab]
    for eta in (0.01, 0.1):
        R = L(f'pal_n8_e{eta:g}_s*{kw}_t0_none.json', MPS)
        assert len(R) == 5, (kw, eta, len(R))
        c = [r['composite']['reach']['0.001'] for r in R]
        cells += [m([r['palqo']['units'] for r in R]), g3([r['palqo']['gap'] for r in R]),
                  m(c) + ('' if all(c) else f'~({cnt(c)})')]
    rows.append(' & '.join(cells) + r' \\')
write('tab_knobs', r"""\begin{tabular}{lrrrrrr}
\toprule
& \multicolumn{3}{c}{base $\eta=10^{-2}$} & \multicolumn{3}{c}{base $\eta=10^{-1}$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
setting & spent & gap & then base to $10^{-3}$ & spent & gap & then base to $10^{-3}$ \\
\midrule
""" + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

# ---------------- E3: finite sampling ----------------
rows = []
# n=20 seed 11: the surrogate accepts a jump to E*+9.3 in every run, exact or sampled (App. device);
# it is left out of the n=20 rows here, for every column, and reported in the caption.
DROP = {20: {11}}
# the n=8 Gaussian-model runs (surrogate only) are quoted in the text, not tabulated
for nq, noise, Ss, lab in ((8, 'none', (0,), 'exact'), (8, 'shot', (100, 1000, 10000), 'sampled'),
                           (20, 'none', (0,), 'exact'), (20, 'gauss', (1000, 10000, 100000), 'Gaussian')):
    for S in Ss:
        R = [r for r in L(f'pal_n{nq}_e0.01_s*_pre2000_ep3000_o20_h1_t0_{noise}{S or ""}.json')
             if r['args']['seed'] not in DROP.get(nq, ()) and (noise != 'none' or 'adam' in r)]
        if len(R) < 3: print('skip noisy', nq, noise, S, len(R)); continue
        gaps = [m([r[k]['gap_at_palqo_budget'] for r in R], 1, '{:+.3f}') if all(k in r for r in R) else '---' for k in ('gd0.3', 'adam')]
        Scell = r'$\infty$' if not S else f'$10^{{{int(np.log10(S))}}}$'
        sig = '0' if not S else f"{R[0]['sigma']:.3f}"
        rows.append(f"${nq}$ & {lab} & {Scell} & {sig} & " + ' & '.join(gaps) +
                    f" & {m([r['palqo']['gap'] for r in R], 1, '{:+.3f}')} & {len(R)} \\\\")
    if nq == 8 and noise == 'shot': rows.append(r'\midrule')
write('tab_noisy', r"""\begin{tabular}{llrrrrrr}
\toprule
$n$ & oracle & shots $S$ & $\sigma_E$ & GD $\eta{=}0.3$ & Adam & surrogate & seeds \\
\midrule
""" + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

# ---------------- multi-threshold costs and success, released configuration (R3) ----------------
rows = []
for nq in (8, 20):
    R = [r for r in L(f'pal_n{nq}_e0.01_s*{SUF}') if 'adam' in r and 'lbfgs' in r]
    assert len(R) >= 3, (nq, len(R))
    rows.append(rf"\multicolumn{{7}}{{l}}{{\itshape TFIM, $n={nq}$, {len(R)} seeds}} \\")
    for k, lab in (('base', r'GD $\eta{=}0.01$ (reference)'), ('gd0.3', r'GD $\eta{=}0.3$'), ('adam', 'Adam'),
                   ('lbfgs', 'L-BFGS'), ('composite', 'surrogate, then its base')):
        cells = []
        for t in ('0.1', '0.01', '0.001'):
            v = [r[k]['reach'][t] for r in R]
            cells += [m(v), cnt(v)]
        rows.append(f'\\quad {lab} & ' + ' & '.join(cells) + r' \\')
write('tab_tols', r"""\begin{tabular}{lrrrrrr}
\toprule
& \multicolumn{2}{c}{$E^\star{+}10^{-1}$} & \multicolumn{2}{c}{$E^\star{+}10^{-2}$} & \multicolumn{2}{c}{$E^\star{+}10^{-3}$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
method & cost & reached & cost & reached & cost & reached \\
\midrule
""" + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
