"""Exact statevector HEA matching quimb's TNOptimizer parameter vector, with true
shot sampling: Z-basis and X-basis measurement (G=2 commuting groups for TFIM)."""
import numpy as np
def _ry(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-s],[s,c]],complex)
def _rz(t): return np.array([[np.exp(-1j*t/2),0],[0,np.exp(1j*t/2)]])
class HEA:
    def __init__(self, n, depth, order):
        self.n,self.d=n,depth; self.order=order          # order: list of (layer,qubit,'RY'|'RZ') per param index
        idx=np.arange(2**n); bits=(idx[:,None]>>(n-1-np.arange(n)))&1   # qubit 0 = most significant
        self.zs=1-2*bits                                                  # (2^n, n) Z eigenvalues
        cz=np.ones(2**n)
        for q in range(n-1): cz*=np.where(bits[:,q]&bits[:,q+1],-1,1)
        self.cz=cz; self.pos={k:i for i,k in enumerate(order)}
    def _apply1(self, psi, U, q):
        psi=psi.reshape([2]*self.n); psi=np.moveaxis(np.tensordot(U,psi,axes=([1],[q])),0,q); return psi.reshape(-1)
    def state(self, th):
        psi=np.zeros(2**self.n,complex); psi[0]=1
        for r in range(self.d):
            for q in range(self.n):
                psi=self._apply1(psi,_ry(th[self.pos[(r,q,'RY')]]),q)
                psi=self._apply1(psi,_rz(th[self.pos[(r,q,'RZ')]]),q)
            psi=psi*self.cz
        return psi
    def _hadamard_all(self, psi):
        H=np.array([[1,1],[1,-1]])/np.sqrt(2)
        for q in range(self.n): psi=self._apply1(psi,H,q)
        return psi
    def terms(self, psi, S=None, rng=None):
        """returns (sum_i <Z_i Z_i+1>, sum_i <X_i>) exactly, or estimated from S shots per basis"""
        pz=np.abs(psi)**2; px=np.abs(self._hadamard_all(psi.copy()))**2
        zz=(self.zs[:,:-1]*self.zs[:,1:]).sum(1); xx=self.zs.sum(1)
        if S is None: return float(pz@zz), float(px@xx)
        cz=rng.multinomial(int(S),pz/pz.sum()); cx=rng.multinomial(int(S),px/px.sum())
        return float(cz@zz)/S, float(cx@xx)/S

def quimb_order(n, depth):
    return [(r,q,g) for g in ('RZ','RY') for r in range(depth) for q in range(n)]
class ShotOracle:
    """Energy / parameter-shift gradient of H=-sum ZZ - 0.5 sum X, estimated from S shots per
    commuting group per circuit (S=None: exact). Logs the TRUE energy for the success criterion."""
    CZZ, CX = -1.0, -0.5
    def __init__(self, n, depth, S=None, seed=0, G=2):
        self.h=HEA(n,depth,quimb_order(n,depth)); self.S=S; self.rng=np.random.default_rng(seed)
        self.p=2*n*depth; self.G=G; self.n_e=self.n_g=0; self.trace=[]
    @property
    def units(self): return self.n_e*self.G + self.n_g*2*self.p*self.G
    def _E(self, th, S):
        zz,xx=self.h.terms(self.h.state(th),S,self.rng); return self.CZZ*zz+self.CX*xx
    def true_energy(self, th): return self._E(th,None)
    def energy(self, th):
        self.n_e+=1; et=self.true_energy(th); self.trace.append((self.units,et))
        return et if self.S is None else self._E(th,self.S)
    def grad(self, th):
        self.n_g+=1; et=self.true_energy(th); self.trace.append((self.units,et))
        g=np.empty(self.p); S=self.S
        for i in range(self.p):
            tp=th.copy(); tp[i]+=np.pi/2; tm=th.copy(); tm[i]-=np.pi/2
            g[i]=0.5*(self._E(tp,S)-self._E(tm,S))
        e = et if S is None else self._E(th,S)    # energy at theta comes with the gradient batch
        return float(e), g
    def best_curve(self):
        b=np.inf; out=[]
        for u,e in self.trace: b=min(b,e); out.append((u,b))
        return out

class AdjointFn:
    """Exact energy and adjoint-mode gradient of H=-sum ZZ - 0.5 sum X for the released ansatz,
    same parameter vector as quimb's TNOptimizer. Drop-in for vqa.simulate_pqc_and_get_gradient's
    value_and_grad (no XLA compile; used where the depth-250 circuit cannot be compiled)."""
    def __init__(self, n, depth):
        self.n, self.d = n, depth; self.h = HEA(n, depth, quimb_order(n, depth)); self.p = 2*n*depth
        z = self.h.zs; self.zz = (z[:, :-1]*z[:, 1:]).sum(1).astype(float)
        self.X = np.array([[0, 1], [1, 0]], complex); self.Y = np.array([[0, -1j], [1j, 0]]); self.Z = np.diag([1, -1]).astype(complex)
        self.gates = [(r, q, g) for r in range(depth) for q in range(n) for g in ('RY', 'RZ')]
    def _H(self, psi):
        out = -self.zz*psi
        for q in range(self.n): out = out - 0.5*self.h._apply1(psi, self.X, q)
        return out
    def __call__(self, th):
        th = np.asarray(th, float); h = self.h; pos = h.pos
        psi = h.state(th); lam = self._H(psi); E = float(np.real(np.vdot(psi, lam)))
        g = np.zeros(self.p); phi = psi
        for r in reversed(range(self.d)):
            phi = phi*h.cz; lam = lam*h.cz
            for q in reversed(range(self.n)):
                for gname, U, P in (('RZ', _rz, self.Z), ('RY', _ry, self.Y)):
                    i = pos[(r, q, gname)]; Ud = U(th[i]).conj().T
                    phi = h._apply1(phi, Ud, q)                       # state before this gate
                    # d/dt [U(t) phi] = -i/2 P U phi
                    g[i] = 2*np.real(np.vdot(lam, -0.5j*h._apply1(h._apply1(phi, U(th[i]), q), P, q)))
                    lam = h._apply1(lam, Ud, q)
        return E, g
