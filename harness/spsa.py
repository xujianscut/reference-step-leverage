"""SPSA and quantum natural gradient -- the two optimizers a VQA practitioner would actually
reach for, and the ones whose absence makes 'we added the omitted baselines' too weak.
SPSA needs only TWO energy evaluations per step regardless of p, which under the
circuit-evaluation unit makes it dramatically cheaper than any parameter-shift gradient."""
import numpy as np

def spsa(o, p0, iters, a=0.2, c=0.1, A=None, alpha=0.602, gamma=0.101, seed=0, budget=None):
    """Standard Spall schedule. Each step: 2 ENERGY evaluations (not gradients)."""
    rng = np.random.default_rng(seed); p = p0.copy(); A = A if A is not None else iters*0.1
    for k in range(iters):
        if budget is not None and o.units > budget: return
        ak = a/((k+1+A)**alpha); ck = c/((k+1)**gamma)
        delta = rng.choice([-1.0, 1.0], size=p.shape)
        ep = o.energy(p + ck*delta); em = o.energy(p - ck*delta)
        ghat = (ep - em)/(2*ck) * (1.0/delta)
        p = p - ak*ghat
    return p

def qng(o, p0, lr, iters, fim_fn=None, eps=1e-3, budget=None):
    """Quantum natural gradient with a diagonal Fisher approximation estimated by
    parameter shift; charged at its true cost (2p extra energy evaluations per refresh)."""
    p = p0.copy(); F = None
    for k in range(iters):
        if budget is not None and o.units > budget: return
        e, g = o.grad(p)
        if k % 10 == 0 and fim_fn is not None:
            F = fim_fn(o, p)
        d = g/(F+eps) if F is not None else g
        p = p - lr*d
    return p

def diag_fim(o, p, shift=np.pi/2):
    """Diagonal of the Fubini-Study metric via the standard 2-point formula, charged as
    2p energy evaluations."""
    n = len(p); F = np.zeros(n)
    e0 = o.energy(p)
    for i in range(n):
        pp = p.copy(); pp[i] += shift; ep = o.energy(pp)
        pm = p.copy(); pm[i] -= shift; em = o.energy(pm)
        F[i] = max(0.5*(1 - 0.5*(ep+em)), 1e-6)
    return F
