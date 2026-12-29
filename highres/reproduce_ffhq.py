import os, glob
import numpy as np
from sklearn.metrics import roc_auc_score

H = os.path.dirname(os.path.abspath(__file__))
RC, JC = os.path.join(H, "cache_recon"), os.path.join(H, "cache_jac")
GAMMA = 0.0
SETS = ["id_cal", "id", "afhq", "micro"]

def _ts_recon():
    return sorted({int(f.rsplit("__t", 1)[1].split(".")[0])
                   for f in os.listdir(RC) if f.startswith("ffhq__id__t")})

def _units_jac():
    us = set()
    for f in os.listdir(JC):
        if f.startswith("ffhq__id__") and "_smoke" not in f:
            parts = f[:-4].split("__")
            us.add((parts[2], int(parts[3][1:])))
    return sorted(us)

def rload(s, t):        return np.load(os.path.join(RC, f"ffhq__{s}__t{t}.npy"))
def jload(s, tap, t):   return np.load(os.path.join(JC, f"ffhq__{s}__{tap}__t{t}.npy"))
def auroc(a, b):        return roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
def zc(x, cal):         return (x - cal.mean()) / (cal.std() + 1e-9)

def recon_aggr(s, ts):
    agg = None
    for t in ts:
        z = (rload(s, t) - rload("id_cal", t).mean()) / (rload("id_cal", t).std() + 1e-9)
        agg = z if agg is None else agg + z
    return agg

def jac_aggr(s, units):
    agg = None
    for tap, t in units:
        cal = jload("id_cal", tap, t)
        z = (jload(s, tap, t) - cal.mean()) / (cal.std() + 1e-9)
        agg = z if agg is None else agg + z
    return agg

ts, units = _ts_recon(), _units_jac()
r = {s: recon_aggr(s, ts) for s in SETS}
j = {s: jac_aggr(s, units) for s in SETS}
zR = {s: zc(r[s], r["id_cal"]) for s in SETS}
zJ = {s: zc(j[s], j["id_cal"]) for s in SETS}

print(f"FFHQ-256 (ID) high-resolution OOD   |  recon t={ts}  jac units={units}  gamma={GAMMA}")
print(f"{'OOD':<10}{'recon':>8}{'jac':>8}{'fused':>8}")
for ood, name in [("afhq", "AFHQ"), ("micro", "Microscopy")]:
    aR, aJ = auroc(zR["id"], zR[ood]), auroc(zJ["id"], zJ[ood])
    Sid, So = GAMMA * zR["id"] + (1 - GAMMA) * zJ["id"], GAMMA * zR[ood] + (1 - GAMMA) * zJ[ood]
    print(f"{name:<10}{aR:>8.3f}{aJ:>8.3f}{auroc(Sid, So):>8.3f}")
