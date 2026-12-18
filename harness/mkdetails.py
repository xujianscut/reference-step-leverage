import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Emit the appendix hyperparameter tables from the values actually used in the scripts."""
OUT=f"{_ROOT}/paper"

opt = [
 (r"GD (reference, physics-informed)", r"$\eta=10^{-2}$", "as released"),
 (r"GD (reference, Koopman)",          r"$\eta=5\times10^{-6}$", "as released"),
 (r"GD (tuned)",                       r"$\eta\in\{0.1,\,0.3\}$", "grid over $\{0.03,0.1,0.3\}$"),
 (r"Heavy-ball",                       r"$\eta=0.03$, $\beta=0.9$", "textbook defaults"),
 (r"Adam",                             r"$\eta=0.1$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$", "$\eta$ from $\{0.01,0.05,0.1\}$"),
 (r"L-BFGS-B",                         r"\texttt{scipy} defaults, \texttt{maxiter}=\texttt{maxfun}=3000", "no tuning"),
]
t1=[r"\begin{tabular}{lll}", r"\toprule",
    r"optimizer & setting & how chosen \\", r"\midrule"] + \
   [f"{a} & {b} & {c} \\\\" for a,b,c in opt] + [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/tab_opt.tex","w").write("\n".join(t1)+"\n")

cfg = [
 ('qubits $n$', '$8,\\;20,\\;40$ (TFIM, Heisenberg); $5$ and $3$ (Koopman regime)'),
 ('ansatz depth', '$3$; $250$ and $30$ in the over-parameterised regime'),
 ('parameters $p$', '$48,\\;120,\\;240$; $1250$ and $180$'),
 ('initial parameters', '$\\mathcal{U}[0,1]^p$, as in both released codebases'),
 ('seeds', '$2025,\\,7,\\,42,\\,11,\\,99$ ($+\\,123,\\,7777$ for $3$-qubit Koopman); Koopman $5$q: released init.\\ and $1$--$6$'),
 ('reference horizon', '$6000$ steps at $\\eta{=}10^{-2}$ (physics-informed); $25000$ at $\\eta{=}5{\\times}10^{-6}$ (Koopman)'),
 ('success criterion', '$E\\le E^\\star+10^{-3}$, one-sided, on the true energy'),
 ('ground-state check', 'DMRG2, bond dimensions $16/32/64/128$, tol $10^{-10}$'),
 ('shot counts $S$', '$10^{2},10^{3},10^{4}$ ($n=8$, multinomial); $10^{3},10^{4},10^{5}$ ($n=20$, Gaussian); $\\|c\\|_2=\\sqrt{(n-1)+n/4}$'),
 ('resource unit', '$G\\,n_{\\mathrm{energy}}+2pG\\,n_{\\mathrm{grad}}$, $G=2$'),
]
t2=[r"\begin{tabular}{ll}", r"\toprule", r"quantity & value \\", r"\midrule"] + \
   [f"{a} & {b} \\\\" for a,b in cfg] + [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/tab_cfg.tex","w").write("\n".join(t2)+"\n")

sw = [("Python","3.9.6","3.12.3"),("numpy","2.0.2","2.0.2"),("scipy","1.13.1","1.13.1"),
      ("quimb","1.11.2","1.11.2"),("jax (CPU)","0.4.30","0.4.30"),("torch","2.8.0","2.13.0"),
      ("openfermion","1.6.1","---"),("matplotlib","3.9.4","3.11.2")]
t3=[r"\begin{tabular}{lll}", r"\toprule",
    r"package & laptop (Apple silicon, Metal) & GPU server (NVIDIA GB200, CUDA 12.9) \\", r"\midrule"] + \
   [f"{a} & {b} & {c} \\\\" for a,b,c in sw] + [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/tab_sw.tex","w").write("\n".join(t3)+"\n")
print("wrote tab_opt.tex, tab_cfg.tex, tab_sw.tex")
