"""Re-score Koopman runs under a second accounting convention.

Default convention (the counters): a gradient call at x logs E(x) at the units *including* that
gradient, and a scan is charged point by point, so a target met inside a scan is charged only
up to the point that met it.
Post-update convention (this file): an iterate produced by k gradient calls costs k gradients
(the call made at it is not charged to reaching it), and a scan is charged in full, since the
algorithm commits to the argmin only after the whole batch is measured.
The record type of each best-curve entry is recovered by replaying the deterministic protocol
schedule (nsim gradients, then ndmd energies, per piece; then gradients); every entry must be
found on that schedule."""
import bisect

def schedule(P, nsim, ndmd, npieces, G=2, upto=None):
    """list of (units_after_call, kind, scan_end_units) in call order"""
    GU = 2*P*G; u = 0; out = []
    for _ in range(npieces):
        for _ in range(nsim):
            u += GU; out.append((u, 'g', None))
        end = u + ndmd*G
        for _ in range(ndmd):
            u += G; out.append((u, 'e', end))
        if upto is not None and u > upto: return out
    while upto is None or u <= upto:
        u += GU; out.append((u, 'g', None))
    return out

def rescore_quack(curve, P, nsim, ndmd, npieces, G=2):
    GU = 2*P*G; umax = curve[-1][0] if curve else 0
    sch = schedule(P, nsim, ndmd, npieces, G, upto=umax)
    us = [s[0] for s in sch]; out = []
    for u, e in curve:
        i = bisect.bisect_left(us, u)
        assert i < len(us) and us[i] == u, ('not on schedule', u)
        _, k, end = sch[i]
        out.append((u - GU if k == 'g' else end, e))
    # keep it a best-so-far curve with non-decreasing cost
    res = []; b = float('inf')
    for u, e in sorted(out):
        if e < b: b = e; res.append((u, e))
    return res

def rescore_grad_only(curve, P, G=2):
    GU = 2*P*G
    return [(u - GU, e) for u, e in curve]

def reach(c, t): return next((u for u, e in c if e <= t), None)

def rescore_run(d, arm):
    """post-update / full-batch curve for one scenario-sweep run (qscen.py / qscen2.py output).
    Runs whose scans skipped non-finite points do not replay on the schedule; for those every
    record is charged a full scan more (an upper bound, against the surrogate)."""
    a = d['args']; P = d['p']; k = arm.split(':')[0]
    if k in ('dmd', 'lin'):
        N = a['ndmd'] if k == 'dmd' else int(arm.split(':')[3])
        try: return rescore_quack(d['curve'], P, a['nsim'], N, 5*a['nq'])
        except AssertionError: return [(u + N*2, e) for u, e in d['curve']]
    return rescore_grad_only(d['curve'], P)
