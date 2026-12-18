import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import json, numpy as np
OUT=f"{_ROOT}/paper"
v=json.load(open("hw_noise2.json")); r=v["rec"]; ex=v["exact"]; c2=v["c2"]
rows=[]
for S in sorted(set(x["S"] for x in r)):
    a=np.array([x["ev"] for x in r if x["S"]==S]); pred=c2/np.sqrt(S)
    rows.append(f"${S}$ & {pred:.4f} & {a.std(ddof=1):.4f} & {a.std(ddof=1)/pred:.2f}")
t1=[r"\begin{tabular}{rrrr}", r"\toprule",
    r"shots $S$ & model $\sigma_E$ & observed s.d. & ratio \\", r"\midrule"]+\
   [x+r" \\" for x in rows]+[r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/tab_hw.tex","w").write("\n".join(t1)+"\n")
b=json.load(open("hw_bias.json")); rec=b["rec"]; err=np.array([x["bias"] for x in rec])
rows2=[]
for D in sorted(set(x["depth"] for x in rec)):
    e=np.array([x["bias"] for x in rec if x["depth"]==D])
    td=int(np.mean([x["tdepth"] for x in rec if x["depth"]==D]))
    rows2.append(f"${D}$ & ${td}$ & ${e.mean():+.3f}$ & ${e.std(ddof=1):.3f}$ & $[{e.min():+.2f},{e.max():+.2f}]$")
t2=[r"\begin{tabular}{rrrrr}", r"\toprule",
    r"ansatz depth & transpiled depth & mean error & s.d.\ over points & range \\", r"\midrule"]+\
   [x+r" \\" for x in rows2]+[r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/tab_bias.tex","w").write("\n".join(t2)+"\n")
print("\n".join(t1)); print(); print("\n".join(t2))
print(f"\noverall {err.mean():+.3f}+/-{err.std(ddof=1):.3f}, sampling sd at S={b['shots']}: {c2/np.sqrt(b['shots']):.4f}")
