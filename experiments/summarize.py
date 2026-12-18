"""Read every result json and print the result tables (plain text; LaTeX comes later)."""
import json, glob, os, sys, re, numpy as np
RES = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('RES_DIR', 'results')
def load(pat):
    fs = sorted(glob.glob(f'{RES}/{pat}'))
    return [json.load(open(f)) for f in fs]
def ms(v, scale=1.0, fmt='{:.0f}'):
    v = [x/scale for x in v if x is not None]
    if not v: return '--'
    return fmt.format(np.mean(v)) + (('±' + fmt.format(np.std(v, ddof=1))) if len(v) > 1 else '')
def ok(v): return f"{sum(x is not None for x in v)}/{len(v)}"

def palqo_group(nq, eta, extra='_pre2000_ep3000_o20_h1_t0_none'):
    return load(f'pal_n{nq}_e{eta:g}_s*{extra}.json')

print('=== E1: PALQO on base GD(eta) vs that base alone, exact (units x1e3) ===')
print('n  eta    base->1e-3 (ok)   PALQO units  PALQO gap   base gap@B   comp->1e-2  comp->1e-3 (ok)  speedup@1e-3  speedup@1e-2')
for nq in (8, 20, 40):
    for eta in (0.003, 0.01, 0.03, 0.1, 0.3):
        R = palqo_group(nq, eta)
        if not R: continue
        b3 = [r['base']['reach']['0.001'] for r in R]; c3 = [r['composite']['reach']['0.001'] for r in R]
        b2 = [r['base']['reach']['0.01'] for r in R]; c2 = [r['composite']['reach']['0.01'] for r in R]
        sp3 = [b/c for b, c in zip(b3, c3) if b and c]; sp2 = [b/c for b, c in zip(b2, c2) if b and c]
        print(f"{nq:<3}{eta:<6g} {ms(b3,1e3):>12} ({ok(b3)})  {ms([r['palqo']['units'] for r in R],1e3):>10}  "
              f"{ms([r['palqo']['gap'] for r in R],1,'{:.3f}'):>12} {ms([r['base']['gap_at_palqo_budget'] for r in R],1,'{:.3f}'):>12}"
              f"  {ms(c2,1e3):>9}  {ms(c3,1e3):>10} ({ok(c3)})  {ms(sp3,1,'{:.2f}'):>10}  {ms(sp2,1,'{:.2f}'):>10}   [{len(R)} seeds]")
    for arm in ('adam', 'gd0.3', 'lbfgs'):
        R = [r for r in palqo_group(nq, 0.01) if arm in r]
        if R:
            v = [r[arm]['reach']['0.001'] for r in R]
            print(f"{nq:<3}{arm:<8} ->1e-3 {ms(v,1e3)} ({ok(v)})  ->1e-2 {ms([r[arm]['reach']['0.01'] for r in R],1e3)}"
                  f"  gap@PALQO budget {ms([r[arm]['gap_at_palqo_budget'] for r in R],1,'{:.3f}')}")

print('\n=== E1 variant: released time stamps rescaled to eta (tscale=1), n=8 ===')
for eta in (0.03, 0.1, 0.3):
    R = palqo_group(8, eta, '_pre2000_ep3000_o20_h1_t1_none')
    if R:
        c3 = [r['composite']['reach']['0.001'] for r in R]
        print(f"eta={eta}: PALQO gap {ms([r['palqo']['gap'] for r in R],1,'{:.3f}')}  comp->1e-3 {ms(c3,1e3)} ({ok(c3)})")

print('\n=== E2: PALQO knobs, n=8 ===')
for eta in (0.01, 0.1):
    for kw in ('_pre2000_ep3000_o20_h1', '_pre200_ep3000_o20_h1', '_pre500_ep3000_o20_h1', '_pre8000_ep3000_o20_h1',
               '_pre2000_ep1000_o20_h1', '_pre2000_ep10000_o20_h1', '_pre2000_ep3000_o40_h1',
               '_pre2000_ep3000_o20_h0.25', '_pre2000_ep3000_o20_h4'):
        R = palqo_group(8, eta, kw + '_t0_none')
        if R:
            c3 = [r['composite']['reach']['0.001'] for r in R]
            print(f"eta={eta:<5g}{kw:<28} units {ms([r['palqo']['units'] for r in R],1e3):>8}  gap {ms([r['palqo']['gap'] for r in R],1,'{:.3f}'):>12}"
                  f"  comp->1e-3 {ms(c3,1e3):>8} ({ok(c3)})  train {ms([r['palqo']['wall_train'] for r in R])}s")

print('\n=== E3: finite sampling: gap at the surrogate budget (true energy) ===')
for nq, noise, Ss in ((8, 'shot', (100, 1000, 10000)), (8, 'gauss', (100, 1000, 10000)), (20, 'gauss', (1000, 10000, 100000))):
    for S in Ss:
        for eta in (0.01, 0.1):
            R = load(f'pal_n{nq}_e{eta:g}_s*_pre2000_ep3000_o20_h1_t0_{noise}{S}.json')
            if not R: continue
            line = f"n={nq} {noise:5s} S={S:<7} eta={eta:<5g} sigma={R[0]['sigma']:.3f}  PALQO {ms([r['palqo']['gap'] for r in R],1,'{:.3f}')}"
            line += f"  base {ms([r['base']['gap_at_palqo_budget'] for r in R],1,'{:.3f}')}"
            for arm in ('adam', 'gd0.3'):
                if arm in R[0]: line += f"  {arm} {ms([r[arm]['gap_at_palqo_budget'] for r in R],1,'{:.3f}')}"
            print(line + f"  [{len(R)}]")

print('\n=== Prop 1 on the VQA: eta x (circuit evals of GD(eta) to E*+1e-3) ===')
for nq in (8, 20):
    for eta in (0.003, 0.01, 0.03, 0.1, 0.3):
        R = palqo_group(nq, eta)
        v = [r['base']['reach']['0.001'] for r in R]
        if R: print(f"n={nq} eta={eta:<6g} eta*C = {ms([x*eta for x in v if x],1e3,'{:.1f}')}k  ({ok(v)})")

print('\n=== wall clock (seconds) ===')
for nq in (8, 20, 40):
    R = palqo_group(nq, 0.01)
    if R:
        print(f"n={nq}: PALQO train {ms([r['palqo']['wall_train'] for r in R])}  net params {R[0]['palqo']['net_params']/1e6:.1f}M"
              + (f"  Adam total {ms([r['adam']['wall'] for r in R if 'adam' in r])}" if 'adam' in R[0] else ''))

print('\n=== QuACK on a base optimizer vs that base alone (units x1e3; reach per target) ===')
Q = load('quack_*.json')
for (nq, d) in ((3, 30), (5, 250)):
    rows = [q for q in Q if q['args']['nq'] == nq and q['args']['depth'] == d]
    if not rows: continue
    print(f'-- {nq}q depth {d}, targets: ' + ', '.join(rows[0]['targets']))
    for base in sorted({q['args']['base'] for q in rows}):
        for nd in (1000, 100, 20):
            R = [q for q in rows if q['args']['base'] == base and q['args']['ndmd'] == nd]
            if not R: continue
            line = f"  {base:<10} ndmd={nd:<5}"
            for t in R[0]['targets']:
                qv = [q['quack']['reach'][t] for q in R]
                line += f" | {t}: Q {ms(qv,1e3)} ({ok(qv)})"
                A = [q for q in rows if q['args']['base'] == base and 'alone' in q and q['args']['seed'] in {r['args']['seed'] for r in R}]
                if A and nd == 1000:
                    av = [a['alone']['reach'][t] for a in A]; line += f" A {ms(av,1e3)} ({ok(av)})"
            print(line + f"  [{len(R)}]")
