"""Write the job lists (one shell command per line), in priority order."""
P='python palqo_eta.py'; Q='python quack_base.py'
S8=(2025,7,42,11,99); S5=(2025,7,42,11,99); S7=(2025,7,42,11,99,123,7777)
pal, qk = [], []
# E1: surrogate on a tuned base, exact simulation
for n in (8,20):
    for s in S8:
        for e in (0.003,0.01,0.03,0.1,0.3):
            if n==20 and e==0.003: continue
            pal.append(f"{P} --nq {n} --seed {s} --eta {e}" + (" --arms adam,gd0.3,lbfgs" if e==0.01 else ""))
for s in S8:
    for e in (0.03,0.1,0.3): pal.append(f"{P} --nq 8 --seed {s} --eta {e} --tscale 1")
# E3: finite sampling, corrected noise; true shot sampling at n=8
for s in S8:
    for S in (100,1000,10000):
        for e in (0.01,0.1):
            pal.append(f"{P} --nq 8 --seed {s} --eta {e} --noise shot --S {S} --arms adam,gd0.3")
        pal.append(f"{P} --nq 8 --seed {s} --eta 0.01 --noise gauss --S {S}")
    for S in (1000,10000,100000):
        pal.append(f"{P} --nq 20 --seed {s} --eta 0.01 --noise gauss --S {S} --arms adam,gd0.3")
# E2: PALQO's own knobs, at the reference step and at a tuned step
for s in S8:
    for e in (0.01,0.1):
        for kw in ("--pre 200","--pre 500","--pre 8000","--epoch 1000","--epoch 10000",
                   "--outer 40","--hid 0.25","--hid 4"):
            pal.append(f"{P} --nq 8 --seed {s} --eta {e} {kw}")
# scale: n=40
for s in (2025,7,42):
    for e in (0.01,0.3): pal.append(f"{P} --nq 40 --seed {s} --eta {e}")
# QuACK: released base, then tuned bases x N_DMD
for (n,d,seeds) in ((3,30,S7),(5,250,S5)):
    for s in seeds:
        qk.append(f"{Q} --nq {n} --depth {d} --seed {s} --base gd:5e-6 --ndmd 1000 --alone 0 --capsteps 200")
for (n,d,seeds) in ((3,30,S7),(5,250,S5)):
    for s in seeds:
        for b in ("gd:1e-3","adam:3e-3","adam:1e-2","adam:3e-2","adam:1e-1"):
            for nd in (1000,100,20):
                qk.append(f"{Q} --nq {n} --depth {d} --seed {s} --base {b} --ndmd {nd} --alone {int(nd==1000)}")
open('jobs_pal.txt','w').write('\n'.join(pal)+'\n'); open('jobs_qk.txt','w').write('\n'.join(qk)+'\n')
print(len(pal), len(qk))
