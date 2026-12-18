import os as _os
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Reconstruct PALQO's energy/gradient split from its run logs, without re-running.
Protocol per outer iteration: 1 acceptance evaluation (ENERGY only, the gradient the
released code also computes is never used) + (num_train_data+1) base VQE steps (GRADIENT).
The initial VQE_MAX_ITER=20 warm-up steps are GRADIENT calls."""
import re, glob, json, sys
def split(logfile):
    tot = [int(m) for m in re.findall(r'oracle_total=(\d+)', open(logfile).read())]
    if not tot: return None
    warm = 20                                   # VQE baseline warm-up, all gradient calls
    n_e = 0; n_g = warm; prev = warm
    for t in tot:
        step = t - prev                         # = 1 (energy) + (ntd+1) (gradients)
        n_e += 1; n_g += max(step - 1, 0); prev = t
    return dict(total_calls=tot[-1], n_energy=n_e, n_grad=n_g)
if __name__ == "__main__":
    out={}
    for f in sorted(glob.glob("p8_s*.log")+glob.glob("p20_s*.log")+glob.glob("palqo20.log")+glob.glob("p40_s2025.log")):
        r=split(f)
        if r: out[f]=r; print(f"  {f:16s} total={r['total_calls']:4d}  energy={r['n_energy']:3d}  grad={r['n_grad']:4d}")
    json.dump(out, open("palqo_split.json","w"), indent=1)
