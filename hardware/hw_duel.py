import os as _os
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Hardware head-to-head. Each method optimises USING the device (noisy, biased); the
parameters it ends up with are then scored in exact simulation. That separates the quality of
the search from the device bias in the readout, and avoids a threshold criterion that the
bias makes unreachable for everyone (Sec. hw).
One gradient = one job: EstimatorV2 takes the 2p shifted parameter vectors as one PUB."""
import os, sys, json, time, numpy as np, warnings
warnings.filterwarnings("ignore")
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2, Batch

NQ, DEPTH = 4, 2
P = 2*NQ*DEPTH
SHOTS = 4096
ITERS = int(sys.argv[1]) if len(sys.argv)>1 else 40
theta = ParameterVector("t", P)
def build():
    qc=QuantumCircuit(NQ); k=0
    for _ in range(DEPTH):
        for q in range(NQ): qc.ry(theta[k],q); k+=1
        for q in range(NQ): qc.rz(theta[k],q); k+=1
        for q in range(NQ-1): qc.cz(q,q+1)
    return qc
terms=[("".join("Z" if i in (q,q+1) else "I" for i in range(NQ)),-4.0) for q in range(NQ-1)]
terms+=[("".join("X" if i==q else "I" for i in range(NQ)),1.0) for q in range(NQ)]
H=SparsePauliOp.from_list(terms)
def exact(th):
    qc=build().assign_parameters({theta:list(th)})
    return float(np.real(Statevector(qc).expectation_value(H)))

svc=QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_TOKEN"],
                         instance=os.environ.get("IBM_INSTANCE"))
bk=svc.backend(os.environ.get("IBM_BACKEND","ibm_kawasaki"))
qct=transpile(build(), backend=bk, optimization_level=2); Ht=H.apply_layout(qct.layout)
print(f"backend={bk.name} p={P} depth={qct.depth()} iters={ITERS} shots={SHOTS}", flush=True)

class HW:
    """counts device circuit evaluations; one gradient costs 2p, one energy costs 1"""
    def __init__(s, est): s.est=est; s.n=0; s.log=[]
    def energy(s, th):
        r=s.est.run([(qct, Ht, [list(th)])]).result()[0]
        s.n+=1; v=float(np.atleast_1d(r.data.evs)[0]); s.log.append((s.n, exact(th))); return v
    def grad(s, th):
        pts=[]
        for i in range(P):
            a=list(th); a[i]+=np.pi/2; b=list(th); b[i]-=np.pi/2; pts += [a,b]
        r=s.est.run([(qct, Ht, pts)]).result()[0]
        ev=np.atleast_1d(r.data.evs).astype(float); s.n += 2*P
        g=np.array([(ev[2*i]-ev[2*i+1])/2 for i in range(P)])
        e=s.energy(th)
        return e, g

def adam(o, p0, lr, iters, b1=.9,b2=.999,eps=1e-8):
    p=np.array(p0,float); m=np.zeros(P); v=np.zeros(P)
    for t in range(1,iters+1):
        e,g=o.grad(p); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        p=p-lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
        if t%5==0: print(f"    it{t} n={o.n} exact={exact(p):+.4f}", flush=True)
    return p
def gd(o, p0, lr, iters):
    p=np.array(p0,float)
    for t in range(iters):
        e,g=o.grad(p); p=p-lr*g
        if (t+1)%5==0: print(f"    it{t+1} n={o.n} exact={exact(p):+.4f}", flush=True)
    return p
def surrogate(o, p0, lr, iters, K=200):
    """the trajectory-surrogate protocol, with the cheapest faithful predictor (linear
    extrapolation of the measured path) so that its device cost is the protocol's, not a
    particular model's: tau base steps, one rollout, one energy check, accept if better."""
    p=np.array(p0,float); hist=[p.copy()]; e,g=o.grad(p); best=e
    it=0
    while it < iters:
        for _ in range(2):
            p=p-lr*g; e,g=o.grad(p); hist.append(p.copy()); it+=1
            if it>=iters: break
        if it>=iters: break
        if len(hist)>=2:
            cand=hist[-1]+K*(hist[-1]-hist[-2])
            en=o.energy(cand)
            if en<e: p=cand; e,g=o.grad(p); hist.append(p.copy()); it+=1
        print(f"    it{it} n={o.n} exact={exact(p):+.4f}", flush=True)
    return p

np.random.seed(2025); p0=np.random.uniform(0,1,P)
print(f"start exact={exact(p0):+.4f}", flush=True)
res={"backend":bk.name,"p":P,"shots":SHOTS,"iters":ITERS,"start":exact(p0)}
t0=time.time()
with Batch(backend=bk) as batch:
    est=EstimatorV2(mode=batch); est.options.default_shots=SHOTS
    for name, fn in (("Adam", lambda o: adam(o,p0,0.1,ITERS)),
                     ("GD_ref", lambda o: gd(o,p0,0.01,ITERS)),
                     ("surrogate", lambda o: surrogate(o,p0,0.01,ITERS))):
        o=HW(est); print(f"  [{name}]", flush=True)
        pf=fn(o)
        res[name]=dict(device_evals=o.n, final_exact=exact(pf), curve=o.log)
        print(f"  {name}: device evals={o.n}  final exact={exact(pf):+.4f}  [{time.time()-t0:.0f}s]", flush=True)
json.dump(res, open("hw_duel.json","w"), indent=1)
print("done", flush=True)
