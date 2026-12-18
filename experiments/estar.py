"""E* = value reached by the audited reference (GD, eta=0.01) after 6000 steps, as in the paper;
also the DMRG ground energy and the reference's own curve (for multi-threshold read-outs)."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from harness import exact_gs
from vqa import simulate_pqc_and_get_gradient
NQ, SEED = int(sys.argv[1]), int(sys.argv[2])
fn, npar = simulate_pqc_and_get_gradient(NQ, 3, -4, 1); fn(np.zeros(npar))
np.random.seed(SEED); p0 = np.random.uniform(0, 1, npar)
o = Orc(fn, npar); t0 = time.time(); p = p0.copy()
for _ in range(6000): e, g = o.grad(p); p = p - 0.01*g
c = best_curve(o.trace); Estar = c[-1][1]
dump(f"estar_n{NQ}_s{SEED}", dict(Estar=Estar, Egs=exact_gs(NQ, -4, 1), ref_units=o.units,
     ref_curve=c, ref_reach=reach_tols(c, Estar), sec_per_grad=(time.time()-t0)/6000))
print(NQ, SEED, Estar, (time.time()-t0)/6000, 's/grad')
