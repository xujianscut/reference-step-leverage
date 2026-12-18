import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Regenerate every LaTeX number in the paper from raw result files.
No number in the .tex is hand-typed."""
import json, os, numpy as np
OUT = f"{_ROOT}/paper"
MS  = ['GD lr=0.3', 'momentum .03/.9', 'Adam lr=0.1', 'L-BFGS-B']

def agg(path):
    if not os.path.exists(path): return None
    d = json.load(open(path)); r = {}
    for m in MS:
        v = [d[s][m]['speedup'] for s in d if d[s].get(m, {}).get('speedup')]
        if v: r[m] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
    P={'opt_nq20.json':120,'opt_nq40.json':240,'heis_nq20.json':120}.get(os.path.basename(path),120)
    G=3 if os.path.basename(path).startswith('heis') else 2   # Heisenberg: X, Y and Z bases
    r['_base'] = float(np.mean([d[s]['base'] for s in d]))*2*P*G/1000.0   # -> 10^3 circuit evals
    r['_n'] = len(d)
    return r

rows = [("TFIM, $n{=}20$", "opt_nq20.json"),
        ("TFIM, $n{=}40$", "opt_nq40.json"),
        ("Heisenberg, $n{=}20$", "heis_nq20.json")]
lines, notes = [], []
for label, f in rows:
    a = agg(os.path.join(_ROOT, "harness", f))
    if not a: continue
    cells = [f"{a[m][0]:.1f}$\\pm${a[m][1]:.1f}" if m in a else "--" for m in MS]
    lines.append(f"{label} & {int(a['_base'])} & " + " & ".join(cells))
    notes.append(f"{label}: n={a['_n']} seeds")
hdr = ["System", "base", r"GD $\eta{=}0.3$", "momentum", "Adam", "L-BFGS"]
body = [" & ".join(hdr) + r" \\", r"\midrule"] + [r + r" \\" for r in lines]
tab  = ([r"\begin{tabular}{lrrrrr}", r"\toprule"] + body +
        [r"\bottomrule", r"\end{tabular}"])
open(f"{OUT}/tab_speedup.tex", "w").write("\n".join(tab) + "\n")
print("\n".join(tab)); print("---"); print("\n".join(notes))
