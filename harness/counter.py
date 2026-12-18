"""Instrumented wrapper: count EVERY call to the quantum energy+gradient oracle.
Both PALQO and every baseline must be charged through this one counter, so the
x-axis is a real resource unit rather than a loop index."""
class OracleCounter:
    def __init__(self, fn):
        self.fn = fn; self.n = 0; self.trace = []   # trace: (call_idx, energy)
    def __call__(self, params):
        e, g = self.fn(params)
        self.n += 1
        self.trace.append((self.n, float(e)))
        return e, g
    def best_curve(self):
        """running-best energy vs number of quantum oracle calls"""
        best = float('inf'); out = []
        for n, e in self.trace:
            best = min(best, e); out.append((n, best))
        return out
    def reset(self):
        self.n = 0; self.trace = []
