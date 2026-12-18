import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import json, glob, numpy as np
files=["hw_duel.json"]+sorted(glob.glob("hw_duel_s*.json"))
D=[json.load(open(f)) for f in files]
rows=[]
for lab,k in (("Adam $\\eta{=}0.1$","Adam"), ("GD $\\eta{=}0.01$ (their reference step)","GD_ref")):
    v=[d[k]["final_exact"] for d in D if k in d]
    # device_evals counts estimator calls; each submits the full Hamiltonian, which needs
    # G=2 measurement bases, so one estimator call is G circuit evaluations on the device.
    G=2; n=[d[k]["device_evals"]*G for d in D if k in d]
    rows.append(f"{lab} & {int(np.mean(n))} & ${np.mean(v):+.2f}\\pm{np.std(v,ddof=1):.2f}$ & {len(v)}")
tab=[r"\begin{tabular}{lrrr}", r"\toprule",
     r"optimizer & device circuit evaluations & energy of the parameters found & seeds \\", r"\midrule"]+\
    [x+r" \\" for x in rows]+[r"\bottomrule", r"\end{tabular}"]
open(f"{_ROOT}/paper/tab_duel.tex","w").write("\n".join(tab)+"\n")
print("\n".join(tab)); print("\nstarts:", [f"{d['start']:+.2f}" for d in D])
