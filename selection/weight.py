import numpy as np


def _standardize(x, mu, sd):
    return (np.asarray(x, dtype=np.float64) - mu) / sd


def channel_shift(cal, proxies):
    mu, sd = float(np.mean(cal)), float(np.std(cal)) + 1e-12
    return float(np.mean([np.mean(_standardize(p, mu, sd)) for p in proxies.values()]))


def fusion_weight(cal_recon, cal_jac, proxy_recon, proxy_jac):
    rho = float(np.corrcoef(np.asarray(cal_recon, dtype=np.float64),
                            np.asarray(cal_jac, dtype=np.float64))[0, 1])
    d_r = channel_shift(cal_recon, proxy_recon)
    d_j = channel_shift(cal_jac, proxy_jac)

    a = d_r - rho * d_j
    b = d_j - rho * d_r
    q = (d_r ** 2 - 2 * rho * d_r * d_j + d_j ** 2) / max(1.0 - rho ** 2, 1e-12)
    d_star = float(np.sqrt(max(q, 0.0)))

    if a > 0 and b > 0 and d_star >= 1:
        gamma, branch = a / (a + b), "interior"
    elif d_r >= d_j:
        gamma, branch = 1.0, "endpoint-reconstruction"
    else:
        gamma, branch = 0.0, "endpoint-sensitivity"

    return dict(gamma=float(gamma), branch=branch, rho=rho,
                delta_recon=d_r, delta_jac=d_j, d_star=d_star)
