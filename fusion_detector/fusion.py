import numpy as np
import torch

from .detector import (TapHooks, feature_jacobian_scores, recon_scores,
                       fuse, auroc, fpr_at_tpr)

GAMMA_GRID = [0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]


def _extract_jac(model, hooks, imgs, units, noiser, time_arg, device, *, M, K, eps, chunk):
    by_t = {}
    for tap, t in units:
        by_t.setdefault(t, []).append(tap)
    out = {u: np.zeros(len(imgs)) for u in units}
    for i, im in enumerate(imgs):
        x = im.to(device)
        for t, taps in by_t.items():
            x_t = noiser(x, t)
            sc = feature_jacobian_scores(
                model, hooks, x_t, lambda n, t=t: time_arg(n, t), taps,
                M=M, K=K, eps=eps, chunk=chunk)
            for tap in taps:
                out[(tap, t)][i] = sc[tap]
    return out


def run_fusion(model, noiser, time_arg, *, sets, jac_units, recon_noise, device,
               id_name="id", id_cal_name="id_cal", gamma=0.5, gamma_grid=False,
               M=32, K=3, eps=0.1, draws=1, chunk=None, batch=128, log=print):
    taps = sorted({tap for tap, _ in jac_units})
    hooks = TapHooks(model, taps)

    jac_raw = {}
    rec_raw = {}
    for setn, imgs in sets.items():
        jr = _extract_jac(model, hooks, imgs, jac_units, noiser, time_arg, device,
                          M=M, K=K, eps=eps, chunk=chunk)
        for u, arr in jr.items():
            jac_raw[(setn, *u)] = arr
        X = torch.stack(imgs)
        for t in recon_noise:
            sig = time_arg(1, t)
            rec_raw[(setn, t)] = recon_scores(model, X, sig, device,
                                              draws=draws, batch=batch)
        log(f"  [{setn}] channels extracted (jac {len(jac_units)} units, "
            f"recon {len(recon_noise)} levels)")
    hooks.remove()

    jst = {u: (jac_raw[(id_cal_name, *u)].mean(), jac_raw[(id_cal_name, *u)].std() + 1e-9)
           for u in jac_units}
    rst = {t: (rec_raw[(id_cal_name, t)].mean(), rec_raw[(id_cal_name, t)].std() + 1e-9)
           for t in recon_noise}

    def jz(setn):
        s = None
        for u in jac_units:
            mu, sd = jst[u]
            z = (jac_raw[(setn, *u)] - mu) / sd
            s = z if s is None else s + z
        return s

    def rz(setn):
        s = None
        for t in recon_noise:
            mu, sd = rst[t]
            z = (rec_raw[(setn, t)] - mu) / sd
            s = z if s is None else s + z
        return s

    cal_r = rz(id_cal_name)
    cal_j = jz(id_cal_name)
    r = {s: rz(s) for s in sets}
    j = {s: jz(s) for s in sets}

    oods = [s for s in sets if s not in (id_name, id_cal_name)]
    gammas = GAMMA_GRID if gamma_grid else [gamma]

    log("\n=== recon (+) feature-Jacobian fusion  (higher = OOD) ===")
    log(f"jac units: {jac_units}   recon grid: {recon_noise}   draws={draws}")
    if gamma_grid:
        header = "OOD".ljust(10) + "recon".rjust(8) + "jac".rjust(8) + \
                 "".join(f"g{a:.2f}".rjust(8) for a in GAMMA_GRID) + "best".rjust(12)
        log(header)
        for o in oods:
            rec_au = auroc(fuse(r[id_name], j[id_name], cal_r, cal_j, 1.0),
                           fuse(r[o], j[o], cal_r, cal_j, 1.0))
            jac_au = auroc(fuse(r[id_name], j[id_name], cal_r, cal_j, 0.0),
                           fuse(r[o], j[o], cal_r, cal_j, 0.0))
            row_au = [auroc(fuse(r[id_name], j[id_name], cal_r, cal_j, a),
                            fuse(r[o], j[o], cal_r, cal_j, a)) for a in GAMMA_GRID]
            ba = GAMMA_GRID[int(np.argmax(row_au))]
            row = o.ljust(10) + f"{rec_au:.3f}".rjust(8) + f"{jac_au:.3f}".rjust(8) + \
                "".join(f"{x:.3f}".rjust(8) for x in row_au) + f"{max(row_au):.3f}@{ba:.2f}".rjust(12)
            log(row)
        log("(recon col = gamma=1.0, jac col = gamma=0.0)")
    else:
        log("OOD".ljust(10) + f"AUROC(g={gamma:.2f})".rjust(16) + "FPR@95".rjust(10))
        for o in oods:
            S_id = fuse(r[id_name], j[id_name], cal_r, cal_j, gamma)
            S_o = fuse(r[o], j[o], cal_r, cal_j, gamma)
            log(o.ljust(10) + f"{auroc(S_id, S_o):.3f}".rjust(16)
                + f"{fpr_at_tpr(S_id, S_o):.3f}".rjust(10))

    return dict(recon=r, jac=j, cal_recon=cal_r, cal_jac=cal_j,
                jac_raw=jac_raw, rec_raw=rec_raw)
