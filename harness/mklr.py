import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Sensitivity figure: minimal ink. No in-plot annotations, legend outside the axes."""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=json.load(open("lrsens_nq20.json"))["res"]
import glob
G,P = 2,120                                     # n=20: G commuting groups, P parameters
PS = 2   # trajectory points PALQO consumes from the warm-up; same convention as Table 2
_b = [18*G + (json.load(open(f))['n_palqo']-18+PS)*2*P*G
      for f in sorted(glob.glob("palqo_nq20_s*.json"))]
assert _b, "no palqo_nq20_s*.json found: the surrogate budget would be undefined"
SUR = float(np.mean(_b))
fig, ax = plt.subplots(figsize=(4.4,2.6))
for nm,col,mk in (("Adam","#2ca02c","o"),("GD","#1f77b4","s")):
    xs=sorted(float(k) for k in d[nm]); ys=[]; fails=[]
    for x in xs:
        v=[int(z) for z in d[nm][str(x)] if z not in (None,"None")]
        ys.append(np.mean(v) if v else np.nan)
        if not v: fails.append(x)
    ax.loglog(xs, ys, mk+"-", color=col, lw=1.5, ms=3.5, label=nm)
    if fails: ax.plot(fails, [3e6]*len(fails), "X", color=col, ms=7, mec="k", mew=.4, clip_on=False)
ax.axhline(SUR, color="#d62728", lw=1.6, ls="--", label="surrogate")
ax.axvline(0.01, color="0.6", ls=":", lw=1.1)
ax.set_xlabel(r"$\eta$"); ax.set_ylabel("circuit evals")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5,1.22), ncol=3, frameon=False)
plt.tight_layout(); plt.savefig(f"{_ROOT}/paper/fig_lrsens.pdf", dpi=200)

# --- companion table, generated from the same data so it cannot drift from the figure ---
rows=[]
for nm in ("GD","Adam"):
    xs=sorted(float(k) for k in d[nm])
    conv=[x for x in xs if [z for z in d[nm][str(x)] if z not in (None,"None")]]
    beat=[x for x in conv
          if np.mean([int(z) for z in d[nm][str(x)] if z not in (None,"None")]) < SUR]
    rng=lambda v: f"$[{min(v):g},\\,{max(v):g}]$" if v else "---"
    w = f"${max(beat)/min(beat):.0f}\\times$" if len(beat)>1 else ("single point" if beat else "---")
    rows.append(f"{nm} & {rng(conv)} & {rng(beat)} & {w} \\\\")
tab=[r"\begin{tabular}{lccc}", r"\toprule",
     r"optimizer & converges for $\eta\in$ & beats the surrogate for $\eta\in$ & width \\",
     r"\midrule"]+rows+[r"\bottomrule", r"\end{tabular}"]
open(f"{_ROOT}/paper/tab_lrsens.tex","w").write("\n".join(tab)+"\n")
print("\n".join(tab))
