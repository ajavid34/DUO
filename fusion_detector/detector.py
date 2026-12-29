from __future__ import annotations
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


class TapHooks:

    def __init__(self, model: torch.nn.Module, taps: list[str]):
        self.buf: dict[str, torch.Tensor] = {}
        self._handles = []
        matched = set()
        for name, mod in model.named_modules():
            tap = next((t for t in taps if name.endswith(t)), None)
            if tap is not None and tap not in matched:
                matched.add(tap)
                self._handles.append(mod.register_forward_hook(self._make(tap)))
        missing = [t for t in taps if t not in matched]
        if missing:
            raise ValueError(f"taps matched no module: {missing}")

    def _make(self, tap):
        def hook(_m, _i, o):
            self.buf[tap] = (o[0] if isinstance(o, (tuple, list)) else o).detach()
        return hook

    def remove(self):
        for h in self._handles:
            h.remove()


@torch.no_grad()
def feature_jacobian_scores(model, hooks: TapHooks, x_t, t, taps, *,
                            M=32, K=3, eps=0.1, chunk=None):
    C, H, W = x_t.shape
    V = torch.randn(M, C, H, W, device=x_t.device)
    V = V / V.flatten(1).norm(dim=1)[:, None, None, None]
    signed = torch.cat([V, -V], 0)
    chunk = chunk or 2 * M
    cols = {tap: [] for tap in taps}
    for s in range(0, 2 * M, chunk):
        vb = signed[s:s + chunk]
        model(x_t[None] + eps * vb, t(len(vb)))
        for tap in taps:
            cols[tap].append(hooks.buf[tap].reshape(len(vb), -1).float())
    out = {}
    for tap in taps:
        phi = torch.cat(cols[tap], 0)
        R = (phi[:M] - phi[M:]) / (2 * eps)
        out[tap] = float(torch.linalg.eigvalsh(R @ R.T)[-K:].sum())
    return out


@torch.no_grad()
def recon_scores(model, X, sigma, device, *, draws=1, batch=128):
    sig = torch.as_tensor(float(sigma), device=device)
    N = X.shape[0]
    err = np.zeros(N)
    for s in range(0, N, batch):
        xb = X[s:s + batch].to(device)
        acc = torch.zeros(len(xb), device=device)
        for _ in range(draws):
            xt = xb + sig * torch.randn_like(xb)
            acc += ((model(xt, sig) - xb) ** 2).mean(dim=(1, 2, 3))
        err[s:s + len(xb)] = (acc / draws).cpu().numpy()
    return err


def signed_zsum(scores: dict, units, cal_stats):
    out = None
    for u in units:
        mu, sd = cal_stats[u]
        z = (scores[u] - mu) / (sd + 1e-9)
        out = z if out is None else out + z
    return out


def fuse(r_aggr, j_aggr, cal_r, cal_j, gamma):
    rmu, rsd = cal_r.mean(), cal_r.std() + 1e-9
    jmu, jsd = cal_j.mean(), cal_j.std() + 1e-9
    fr = (r_aggr - rmu) / rsd
    fj = (j_aggr - jmu) / jsd
    return gamma * fr + (1 - gamma) * fj


def auroc(id_scores, ood_scores):
    return roc_auc_score(np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))],
                         np.r_[id_scores, ood_scores])


def fpr_at_tpr(id_scores, ood_scores, tpr=0.95):
    id_scores = np.asarray(id_scores)
    ood_scores = np.asarray(ood_scores)
    thr = np.quantile(ood_scores, 1.0 - tpr)
    return float((id_scores >= thr).mean())
