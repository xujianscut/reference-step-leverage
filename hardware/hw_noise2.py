import os as _os
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Fix: the first run submitted shot counts in blocks, confounding S with elapsed time, so a
drift in calibration is indistinguishable from an S-dependence of the bias. Here the shot
counts are interleaved in a fixed repeating order, and we record submission index so drift
can be regressed out."""
import os, sys, json, time, numpy as np, warnings
warnings.filterwarnings("ignore")
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2, Batch
NQ, DEPTH = 4, 2
REPS = int(sys.argv[1]) if len(sys.argv)>1 else 10
SHOTS = [1024, 4096, 16384]
def ansatz(nq, depth, th):
    qc=QuantumCircuit(nq); k=0
    for _ in range(depth):
        for q in range(nq): qc.ry(th[k],q); k+=1
        for q in range(nq): qc.rz(th[k],q); k+=1
        for q in range(nq-1): qc.cz(q,q+1)
    return qc
terms=[("".join("Z" if i in (q,q+1) else "I" for i in range(NQ)),-4.0) for q in range(NQ-1)]
terms+=[("".join("X" if i==q else "I" for i in range(NQ)),1.0) for q in range(NQ)]
H=SparsePauliOp.from_list(terms); c2=float(np.sqrt(sum(c*c for _,c in terms)))
rng=np.random.default_rng(0); th=rng.uniform(0,1,2*NQ*DEPTH)
E_exact=float(np.real(Statevector(ansatz(NQ,DEPTH,th)).expectation_value(H)))
svc=QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_TOKEN"],
                         instance=os.environ.get("IBM_INSTANCE"))
bk=svc.backend(os.environ.get("IBM_BACKEND","ibm_kawasaki"))
qc=transpile(ansatz(NQ,DEPTH,th), backend=bk, optimization_level=2); Ht=H.apply_layout(qc.layout)
print(f"backend={bk.name} exact={E_exact:+.4f} ||c||2={c2:.2f} depth={qc.depth()}", flush=True)
order=[(r,S) for r in range(REPS) for S in SHOTS]        # interleaved, S cycles fastest
rec=[]; t0=time.time()
with Batch(backend=bk) as batch:
    est=EstimatorV2(mode=batch); jobs=[]
    for idx,(r,S) in enumerate(order):
        est.options.default_shots=S
        jobs.append((idx,S,time.time()-t0,est.run([(qc,Ht)])))
    for idx,S,tsub,j in jobs:
        rec.append(dict(idx=idx, S=S, t=tsub, ev=float(j.result()[0].data.evs)))
out=dict(backend=bk.name, exact=E_exact, c2=c2, rec=rec, wall=time.time()-t0)
json.dump(out, open("hw_noise2.json","w"), indent=1)
for S in SHOTS:
    v=np.array([r["ev"] for r in rec if r["S"]==S])
    print(f"  S={S:>6}: mean={v.mean():+.4f} bias={v.mean()-E_exact:+.4f} "
          f"sd={v.std(ddof=1):.4f} model={c2/np.sqrt(S):.4f} ratio={v.std(ddof=1)/(c2/np.sqrt(S)):.2f}", flush=True)
tt=np.array([r["t"] for r in rec]); ee=np.array([r["ev"] for r in rec])
sl=np.polyfit(tt,ee,1)[0]
print(f"  drift over session: {sl*3600:+.3f} energy/hour  (wall {out['wall']:.0f}s)", flush=True)
