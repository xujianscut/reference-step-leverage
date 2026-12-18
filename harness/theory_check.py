import os as _os
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Numerical verification of the two propositions."""
import numpy as np, json

# --- Prop 1: speedup ratio against fixed-step GD diverges as the step shrinks -------------
def gd_iters_to_eps(A, th0, eta, eps):
    th = th0.copy(); f0 = 0.5*th@A@th
    for t in range(1, 2_000_000):
        th = th - eta*(A@th)
        if 0.5*th@A@th <= eps*f0: return t
    return None
rng = np.random.default_rng(0)
A = np.diag(np.linspace(0.05, 1.0, 20))          # mu=0.05, L=1.0
th0 = rng.normal(size=20)
print("Prop 1: iterations of GD to reach 1e-3 relative accuracy, vs step size")
rows=[]
for eta in (0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005):
    N = gd_iters_to_eps(A, th0, eta, 1e-3)
    rows.append((eta, N)); print(f"   eta={eta:<7} N={N:>7}   N*eta={N*eta:.1f}")
prod = [N*eta for eta,N in rows]
print(f"   -> N*eta nearly constant ({min(prod):.1f}-{max(prod):.1f}): N = Theta(1/eta), so any")
print("      speedup ratio measured against this baseline grows without bound as eta -> 0.")

# --- Prop 2: heavy-ball increments are not a gradient field in theta ----------------------
print("\nProp 2: is the heavy-ball increment field curl-free in theta?")
B = np.array([[1.0, 0.0],[0.0, 0.12]])
def heavy_ball(th0, eta, beta, T):
    th = np.array(th0, float); prev = th.copy(); traj=[th.copy()]
    for _ in range(T):
        nxt = th - eta*(B@th) + beta*(th-prev); prev, th = th, nxt; traj.append(th.copy())
    return np.array(traj)
tr = heavy_ball([1.0,1.0], 0.3, 0.9, 400)
d  = np.diff(tr, axis=0)
# find two times whose theta almost coincide but whose increments differ
best=None
for i in range(len(d)):
    for j in range(i+5, len(d)):
        dist = np.linalg.norm(tr[i]-tr[j])
        if dist < 2e-3:
            gap = np.linalg.norm(d[i]-d[j])
            if best is None or gap > best[2]: best=(i,j,gap,dist)
if best:
    i,j,gap,dist = best
    print(f"   theta(t={i}) and theta(t={j}) differ by {dist:.2e}")
    print(f"   but their increments differ by {gap:.2e}  ({gap/max(dist,1e-12):.0f}x the position gap)")
    print("   -> the increment is not a function of theta alone, hence not -eta*grad(eps(theta)).")
else:
    print("   (no near-revisit found in this trajectory)")
json.dump({"prop1":[(e,int(n)) for e,n in rows]}, open("theory_check.json","w"))
