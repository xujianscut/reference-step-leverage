import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Theory + shot figure: minimal ink. Reference-eta lines unlabelled (named in caption),
failure markers unlabelled, legends outside."""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.7))
d = json.load(open("theory_check.json"))["prop1"]
eta = np.array([e for e,_ in d]); N = np.array([n for _,n in d])
ext = np.logspace(np.log10(3e-6), np.log10(0.5), 50)
ax[0].loglog(ext, N[0]*eta[0]/ext, "--", color="0.55", lw=1.1)
ax[0].loglog(eta, N, "o-", color="#1f77b4", lw=1.6, ms=3.5)
for x,col in ((1e-2,"#d62728"), (5e-6,"#9467bd")):
    ax[0].axvline(x, color=col, ls=":", lw=1.4)
ax[0].set_xlabel(r"$\eta$"); ax[0].set_ylabel(r"iterations to $10^{-3}$")
ax[0].set_title("(a)", fontsize=9, loc="left")
FAIL=-6
sh = json.load(open("shots_nq20.json")); S = sorted(int(k) for k in sh)
# the runs injected sigma = 18/sqrt(S); the Hamiltonian's ||c||_2 is sqrt(24), so the effective
# shot count of each run is S * 24/18^2 (exact: scaling ||c|| by k == scaling S by 1/k^2)
C2_INJ, C2_TRUE = np.sqrt(16.0*19 + 20), np.sqrt(19 + 20*0.25)
assert abs(C2_INJ-18) < 1e-12 and all(abs(sh[str(s_)]["noise_floor"]-C2_INJ/np.sqrt(s_)) < 1e-9 for s_ in S)
Seff = [s_*(C2_TRUE/C2_INJ)**2 for s_ in S]
for nm, col in (("GD 0.3","#1f77b4"), ("Adam 0.1","#2ca02c"), ("L-BFGS","#9467bd")):
    SC=2*120*2   # one gradient = 2pG circuit evaluations at n=20, G=2
    y=[(lambda v: np.nan if v is None else v*SC/1000.0)(sh[str(s_)][nm]["0.001"][0]) for s_ in S]
    ax[1].semilogx(Seff, y, "o-", color=col, lw=1.6, ms=3.5, label=nm)
    miss=[s_ for s_,yy in zip(Seff,y) if np.isnan(yy)]
    ax[1].plot(miss, [FAIL]*len(miss), "X", color=col, ms=8, mec="k", mew=.4, clip_on=False)
ax[1].axhline(FAIL, color="0.88", lw=5, zorder=0)
ax[1].set_xlabel("shots $S$ per expectation value"); ax[1].set_ylabel(r"circuit evals to $10^{-3}$ ($\times10^3$)")
ax[1].set_ylim(-12, 190); ax[1].set_title("(b)", fontsize=9, loc="left")
ax[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5,1.24), ncol=3, frameon=False)
plt.tight_layout(); plt.savefig(f"{_ROOT}/paper/fig_theory_shots.pdf", dpi=200)
print("fig_theory_shots: annotations removed, legend above axes")
