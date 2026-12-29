import numpy as np

from fusion_detector.detector import auroc


def tap_score(clean, proxies, taps, taus):
    out = {}
    for tap in taps:
        per_tau = []
        for tau in taus:
            a = [auroc(clean[(tap, tau)], p[(tap, tau)]) for p in proxies.values()]
            per_tau.append(float(np.mean(a)))
        out[tap] = float(np.mean(per_tau))
    return out


def select_tap(clean, proxies, taps, taus):
    s = tap_score(clean, proxies, taps, taus)
    ranked = sorted(s, key=lambda t: -s[t])
    return ranked[0], s


def cv(values):
    v = np.asarray(values, dtype=np.float64)
    return float(v.std(ddof=1) / (abs(v.mean()) + 1e-12))


def select_taus(clean, tap, taus, k_ens):
    c = {tau: cv(clean[(tap, tau)]) for tau in taus}
    order = sorted(c, key=lambda t: c[t])[:k_ens]
    inv = {t: 1.0 / c[t] for t in order}
    z = sum(inv.values())
    return order, {t: inv[t] / z for t in order}, c
