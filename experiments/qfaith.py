"""The circuit and Hamiltonian of QuACK's released 5-qubit run (quack_julia.ipynb, cell 3), in
float64 like the released Julia/Yao code:
  circuit  = ry_layer, then (depth-1) x [circular CX (CX(n->1), then CX(i->i+1)), ry_layer]
             ("RealAmplitudes", reps = depth-1; p = n*depth)
  H        = -sum_{i=1..n} Z_i Z_{i%n+1} - h sum_i X_i, periodic, h = 0.5
  Ry(t)    = [[cos t/2, -sin t/2], [sin t/2, cos t/2]]; parameters in circuit order.
The state stays real, so energy and adjoint gradient are real arithmetic.
fn(theta) -> (E, dE/dtheta), the interface of sv.AdjointFn."""
import numpy as np

class RealAmpFn:
    def __init__(self, n, depth, h=0.5, periodic=True):
        self.n, self.d, self.p = n, depth, n*depth
        N = 2**n; idx = np.arange(N)
        bit = lambda q: (idx >> q) & 1            # Yao qubit q+1 = bit q (little endian)
        z = 1 - 2*np.stack([bit(q) for q in range(n)], 1)
        bonds = [(i, (i+1) % n) for i in range(n if periodic else n-1)]
        H = np.diag(-sum(z[:, a]*z[:, b] for a, b in bonds).astype(float))
        for q in range(n): H[idx, idx ^ (1 << q)] += -h
        self.H = H
        perm = idx.copy()                           # circular CX as one index permutation
        def cx(c, t, v): return np.where(((v >> c) & 1) == 1, v ^ (1 << t), v)
        cur = idx.copy()
        for c, t in [(n-1, 0)] + [(i, i+1) for i in range(n-1)]: cur = cx(c, t, cur)
        self.fwd = cur                              # basis state k -> cur[k]
        self.inv = np.argsort(cur)
    def _ry(self, psi, q, t):
        c, s = np.cos(t/2), np.sin(t/2)
        v = psi.reshape(-1, 2, 2**q); a, b = v[:, 0, :], v[:, 1, :]
        return np.stack([c*a - s*b, s*a + c*b], 1).reshape(-1)
    def _dry(self, psi, q, t):
        c, s = np.cos(t/2), np.sin(t/2)
        v = psi.reshape(-1, 2, 2**q); a, b = v[:, 0, :], v[:, 1, :]
        return 0.5*np.stack([-s*a - c*b, c*a - s*b], 1).reshape(-1)
    def _perm(self, psi):  out = np.empty_like(psi); out[self.fwd] = psi; return out
    def _iperm(self, psi): return psi[self.fwd]
    def state(self, th):
        psi = np.zeros(2**self.n); psi[0] = 1; k = 0
        for r in range(self.d):
            if r > 0: psi = self._perm(psi)
            for q in range(self.n): psi = self._ry(psi, q, th[k]); k += 1
        return psi
    def energy(self, th):
        psi = self.state(th); return float(psi @ self.H @ psi)
    def __call__(self, th):
        th = np.asarray(th, float); psi = self.state(th); lam = self.H @ psi
        E = float(psi @ lam); g = np.empty(self.p); k = self.p - 1
        for r in range(self.d-1, -1, -1):
            for q in range(self.n-1, -1, -1):
                psi = self._ry(psi, q, -th[k])      # state before this gate
                g[k] = 2*lam @ self._dry(psi, q, th[k])
                lam = self._ry(lam, q, -th[k]); k -= 1
            if r > 0: psi = self._iperm(psi); lam = self._iperm(lam)
        return E, g

if __name__ == '__main__':
    f = RealAmpFn(3, 4); th = np.random.default_rng(0).uniform(0, 1, f.p)
    E, g = f(th); eps = 1e-6
    gn = np.array([(f.energy(th+eps*np.eye(f.p)[i]) - f.energy(th-eps*np.eye(f.p)[i]))/(2*eps) for i in range(f.p)])
    print('grad check', np.abs(g-gn).max())
    f = RealAmpFn(5, 250); print('E0 (ground)', np.linalg.eigvalsh(f.H)[0])
