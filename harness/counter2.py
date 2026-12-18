"""Two-channel resource accounting.

One energy evaluation costs G circuit evaluations, where G is the number of commuting groups
of H (G=2 for TFIM: all ZZ terms, all X terms). Under the parameter-shift rule each partial
derivative needs TWO energy evaluations, hence 2G circuit evaluations, so a full gradient over
p parameters costs 2pG -- not 2p. An earlier version of this code charged gradients at 2p,
which is inconsistent with charging energies at G and undercharges gradient-heavy methods by a
factor of G relative to energy-heavy ones.
    units = G * n_energy + 2 * p * G * n_grad"""
class Oracle2:
    def __init__(self, fn, p, G=2):
        self.fn, self.p, self.G = fn, p, G
        self.n_e = self.n_g = 0; self.trace = []      # (units, true energy)
    def _log(self, e):
        self.trace.append((self.units, float(e)))
    @property
    def units(self):
        return self.n_e*self.G + self.n_g*2*self.p*self.G
    def energy(self, th):
        e, _ = self.fn(th); self.n_e += 1; self._log(e); return float(e)
    def grad(self, th):
        e, g = self.fn(th); self.n_g += 1; self._log(e); return float(e), g
    def __call__(self, th):                            # default: full gradient step
        return self.grad(th)
    def best_curve(self):
        b = float('inf'); out = []
        for u, e in self.trace:
            b = min(b, e); out.append((u, b))
        return out
def units_to_reach(curve, target, tol=1e-3):
    for u, e in curve:
        if e <= target + tol: return u
    return None
