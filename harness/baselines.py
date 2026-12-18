"""Naive alternatives to the PINN, using the SAME accept/reject protocol PALQO uses:
   propose a long jump from the recent trajectory; evaluate once; accept iff it improves.
PALQO's PDE residual (theta_next - theta + lr * d eps/d theta) just encodes a gradient
step, and rolling it forward K steps approximates integrating the gradient flow.  These
baselines integrate the same flow without any network."""
import numpy as np

def propose_linear(hist, K):
    """theta + K * (theta_t - theta_{t-1}) : plain linear extrapolation of the trajectory"""
    if len(hist) < 2: return None
    return hist[-1] + K * (hist[-1] - hist[-2])

def propose_momentum(hist, K, beta=0.9):
    """geometric (momentum) sum of the last step, i.e. sum_{i<K} beta^i * delta"""
    if len(hist) < 2: return None
    d = hist[-1] - hist[-2]
    scale = (1 - beta**K) / (1 - beta)
    return hist[-1] + scale * d

def propose_quadratic(hist, K):
    """fit theta(t) componentwise with a quadratic on the last 3 points, extrapolate K ahead"""
    if len(hist) < 3: return None
    y = np.stack(hist[-3:])                      # (3, P)
    t = np.array([-2.0, -1.0, 0.0])
    c = np.polyfit(t, y, 2)                      # (3, P)
    tt = float(K)
    return c[0]*tt**2 + c[1]*tt + c[2]

def propose_anderson(hist, K, m=3):
    """Anderson/AA-style extrapolation on the last m increments"""
    if len(hist) < m+1: return propose_linear(hist, K)
    D = np.stack([hist[-i] - hist[-i-1] for i in range(1, m+1)])   # (m,P) recent deltas
    w = np.linalg.lstsq(D.T, D[0], rcond=None)[0]
    step = (w[:, None] * D).sum(0)
    return hist[-1] + K * step

PROPOSERS = dict(linear=propose_linear, momentum=propose_momentum,
                 quadratic=propose_quadratic, anderson=propose_anderson)
