import os

import numpy as np
import torch

from .proxy import apply_transform

CACHE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "highres", "cache_sel"))
ID_DIR = "ffhq-256"
TAPS = ["output_blocks.3", "output_blocks.5", "output_blocks.6", "output_blocks.8", "output_blocks.9"]
TAUS = [25, 50, 150, 200, 250]
RECON_TAUS = [25, 50, 150, 200, 250]


def hook_taps(model, taps):
    mods = dict(model.named_modules())
    buf, handles = {}, []
    for tap in taps:
        m = [n for n in mods if n.endswith(tap)]
        if len(m) != 1:
            raise ValueError(f"tap {tap!r} matched {m}")
        handles.append(mods[m[0]].register_forward_hook(
            lambda _m, _i, o, tap=tap: buf.__setitem__(
                tap, (o[0] if isinstance(o, (tuple, list)) else o).detach())))
    return buf, handles


@torch.no_grad()
def jac_scores(model, buf, taps, x_t, t, M, K, eps, chunk):
    V = torch.randn(M, *x_t.shape, device=x_t.device)
    V = V / V.flatten(1).norm(dim=1)[:, None, None, None]
    signed = torch.cat([V, -V], 0)
    cols = {tap: [] for tap in taps}
    for s in range(0, 2 * M, chunk):
        vb = signed[s:s + chunk]
        tt = torch.full((len(vb),), t, device=x_t.device, dtype=torch.long)
        model(x_t[None] + eps * vb, tt)
        for tap in taps:
            cols[tap].append(buf[tap].reshape(len(vb), -1).float())
    out = {}
    for tap in taps:
        phi = torch.cat(cols[tap], 0)
        R = (phi[:M] - phi[M:]) / (2 * eps)
        out[tap] = float(torch.linalg.eigvalsh(R @ R.T)[-K:].sum())
    return out


@torch.no_grad()
def recon_scores(model, abar, X, t, draws, chunk, device):
    ab = abar[t]
    err = np.zeros(X.shape[0])
    for s in range(0, X.shape[0], chunk):
        xb = X[s:s + chunk].to(device)
        acc = torch.zeros(len(xb), device=device)
        for _ in range(draws):
            e = torch.randn_like(xb)
            xt = ab.sqrt() * xb + (1 - ab).sqrt() * e
            tt = torch.full((len(xb),), t, device=device, dtype=torch.long)
            acc += ((model(xt, tt)[:, :3] - e) ** 2).mean(dim=(1, 2, 3))
        err[s:s + len(xb)] = (acc / draws).cpu().numpy()
    return err


def jpath(cache, name, tap, t):
    return os.path.join(cache, f"ffhq__{name}__{tap}__t{t}.npy")


def rpath(cache, name, t):
    return os.path.join(cache, f"ffhq__{name}__recon__t{t}.npy")


def extract_jac(model, abar, cal, names, taps, taus, cache, M, K, eps, chunk, device):
    os.makedirs(cache, exist_ok=True)
    todo = {n: [(tap, t) for tap in taps for t in taus if not os.path.exists(jpath(cache, n, tap, t))]
            for n in names}
    need = sorted({tap for u in todo.values() for tap, _ in u})
    buf, handles = hook_taps(model, need) if need else ({}, [])
    for n in names:
        if not todo[n]:
            continue
        m_taps = sorted({tap for tap, _ in todo[n]})
        m_taus = sorted({t for _, t in todo[n]})
        acc = {u: np.zeros(len(cal)) for u in todo[n]}
        for i, x in enumerate(cal):
            x = apply_transform(n, x).to(device)
            for t in m_taus:
                ab = abar[t]
                x_t = ab.sqrt() * x + (1 - ab).sqrt() * torch.randn_like(x)
                s = jac_scores(model, buf, m_taps, x_t, int(t), M, K, eps, chunk)
                for tap in m_taps:
                    if (tap, t) in acc:
                        acc[(tap, t)][i] = s[tap]
        for (tap, t), arr in acc.items():
            np.save(jpath(cache, n, tap, t), arr)
    for h in handles:
        h.remove()
    return {(n, tap, t): np.load(jpath(cache, n, tap, t)) for n in names for tap in taps for t in taus}


def extract_recon(model, abar, cal, names, taus, cache, draws, chunk, device):
    os.makedirs(cache, exist_ok=True)
    for n in names:
        miss = [t for t in taus if not os.path.exists(rpath(cache, n, t))]
        if not miss:
            continue
        X = torch.stack([apply_transform(n, x) for x in cal])
        for t in miss:
            np.save(rpath(cache, n, t), recon_scores(model, abar, X, int(t), draws, chunk, device))
        del X
    return {(n, t): np.load(rpath(cache, n, t)) for n in names for t in taus}
