import zlib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve


def sens_seed(row, t):
    return (int(row) * 100003 + int(t)) & 0x7FFFFFFF


def recon_seed(row, t, d=0):
    return (int(row) * 100003 + int(t) + 1000 * (int(d) + 1)) & 0x7FFFFFFF


def crc_seed(tag, row, t):
    return zlib.crc32(f"{tag}|{int(row)}|{int(t)}".encode()) & 0x7FFFFFFF


def generator(seed, device):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


@torch.no_grad()
def sensitivity(model, buf, x_t, t_arg, taps, gen, *, M, K, eps, block=32, chunk=None):
    C, H, W = x_t.shape
    R = {tap: [] for tap in taps}
    for s in range(0, M, block):
        V = torch.randn(min(block, M - s), C, H, W, generator=gen, device=x_t.device)
        V = V / V.flatten(1).norm(dim=1)[:, None, None, None]
        m = len(V)
        signed = torch.cat([V, -V], 0)
        cb = chunk or 2 * m
        cols = {tap: [] for tap in taps}
        for a in range(0, 2 * m, cb):
            vb = signed[a:a + cb]
            model(x_t[None] + eps * vb, t_arg(len(vb)))
            for tap in taps:
                cols[tap].append(buf[tap].reshape(len(vb), -1).float())
        for tap in taps:
            phi = torch.cat(cols[tap], 0)
            R[tap].append((phi[:m] - phi[m:]) / (2 * eps))
    out = {}
    for tap in taps:
        Rm = torch.cat(R[tap], 0)
        out[tap] = float(torch.linalg.eigvalsh(Rm @ Rm.T)[-K:].sum())
    return out


def cv(x):
    return float(np.std(x, ddof=1) / (abs(np.mean(x)) + 1e-12))


def level_weights(cal, levels, mode="uniform"):
    if mode == "uniform":
        return list(levels), {t: 1.0 for t in levels}
    c = {t: cv(cal[t]) for t in levels}
    lv = sorted(levels, key=c.get)
    return lv, {t: (1 / c[t]) / sum(1 / c[u] for u in lv) for t in lv}


def zsum(raw, levels, ref, weights=None, eps=1e-12):
    st = {t: (raw[ref][t].mean(), raw[ref][t].std() + eps) for t in levels}
    w = weights or {t: 1.0 for t in levels}
    return {s: sum(w[t] * (v[t] - st[t][0]) / st[t][1] for t in levels) for s, v in raw.items()}


def standardize(z, ref, eps=1e-12):
    mu, sd = z[ref].mean(), z[ref].std() + eps
    return {s: (v - mu) / sd for s, v in z.items()}


def auroc(id_scores, ood_scores):
    return float(roc_auc_score(np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))],
                               np.r_[id_scores, ood_scores]))


def fpr95(id_scores, ood_scores):
    y = np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))]
    fpr, tpr, _ = roc_curve(y, -np.r_[id_scores, ood_scores], drop_intermediate=False)
    return float(fpr[np.searchsorted(tpr, 0.95, side="left")])


def report(S, oods, id_name="id", log=print):
    log("OOD".ljust(14) + "AUROC".rjust(8) + "FPR95".rjust(8))
    rows = []
    for o in oods:
        a, f = auroc(S[id_name], S[o]), fpr95(S[id_name], S[o])
        rows.append((a, f))
        log(o.ljust(14) + f"{a:.3f}".rjust(8) + f"{f:.3f}".rjust(8))
    a, f = np.mean(rows, axis=0)
    log("avg".ljust(14) + f"{a:.3f}".rjust(8) + f"{f:.3f}".rjust(8))
    return rows
