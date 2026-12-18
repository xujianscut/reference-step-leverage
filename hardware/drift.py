import os as _os
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import json, numpy as np
d=json.load(open("hw_noise2.json")); r=d["rec"]
t=np.array([x["t"] for x in r]); e=np.array([x["ev"] for x in r]); ex=d["exact"]
print("submit-time span: %.1f s  (wall %.0f s)" % (t.max()-t.min(), d["wall"]))
print("energy range: %+.3f .. %+.3f" % (e.min(), e.max()))
sl, ic = np.polyfit(t, e, 1)
res = e-(sl*t+ic)
se = np.sqrt(np.sum(res**2)/(len(e)-2)/np.sum((t-t.mean())**2))
print("slope %+.5f +/- %.5f per s -> %+.1f per hour, t=%.2f" % (sl, se, sl*3600, sl/se))
print("overall bias %+.4f +/- %.4f (n=%d)" % (e.mean()-ex, e.std(ddof=1)/np.sqrt(len(e)), len(e)))
for S in sorted(set(x["S"] for x in r)):
    v=np.array([x["ev"] for x in r if x["S"]==S])
    print("  S=%6d bias=%+.4f sem=%.4f" % (S, v.mean()-ex, v.std(ddof=1)/np.sqrt(len(v))))
