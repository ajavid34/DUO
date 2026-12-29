import argparse
import importlib.util
import math
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fusion_detector.backbones import calculate_noise_level
from fusion_detector.channels import (sens_seed, recon_seed, generator, sensitivity, level_weights,
                                      zsum, standardize, report)
from fusion_detector.data import load_folder, split_indices
from fusion_detector.detector import TapHooks

CONFIGS = {
    "uvit": dict(model="models/cifar10_uvit_small.pth", tap="out_blocks.1", levels=[10, 50, 100],
                 M=64, K=1, delta=0.3, gamma=0.17),
    "otcfm": dict(model="models/otcfm_cifar10_weights_step_400000.pt", tap="output_blocks.6",
                  levels=[25, 10, 50], M=32, K=3, delta=0.1, gamma=0.2536501462334477),
}
RECON = [5, 10, 25, 50, 100, 150, 200, 300, 400]
UVIT = dict(img_size=32, patch_size=2, embed_dim=512, depth=12, num_heads=8, mlp_ratio=4,
            qkv_bias=False, mlp_time_embed=False, num_classes=-1)
CFM = dict(dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
           num_heads=4, num_head_channels=64, attention_resolutions="16", dropout=0.1)


class TokenHooks(TapHooks):

    def __init__(self, model, taps, extras):
        self.extras = int(extras)
        super().__init__(model, taps)

    def _make(self, tap):
        def hook(_m, _i, o):
            o = o[0] if isinstance(o, (tuple, list)) else o
            self.buf[tap] = o[:, self.extras:, :].detach()
        return hook


class UViTEps(torch.nn.Module):

    def __init__(self, nnet):
        super().__init__()
        self.nnet = nnet

    def forward(self, x_t, t):
        return self.nnet(x_t, t * 999)


class CFMVel(torch.nn.Module):

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x_t, t):
        return self.net(t, x_t)


def uvit_level(tau):
    sigma = calculate_noise_level(int(tau))
    abar = 1.0 / (1.0 + sigma ** 2)
    b0, b1 = 0.1, 20.0
    a2 = 0.5 * (b1 - b0)
    t = (-b0 + math.sqrt(b0 * b0 - 4.0 * a2 * math.log(abar))) / (2.0 * a2)
    abar = math.exp(-(b0 * t + (b1 - b0) * t ** 2 * 0.5))
    return dict(alpha=math.sqrt(abar), beta=math.sqrt(1.0 - abar), t=t)


def cfm_level(tau):
    t = 1.0 / (1.0 + calculate_noise_level(int(tau)))
    return dict(alpha=t, beta=1.0 - t, t=t)


def load_uvit(path, root, device):
    pkg = types.ModuleType("uvit_libs")
    pkg.__path__ = [os.path.join(root, "libs")]
    sys.modules["uvit_libs"] = pkg
    spec = importlib.util.spec_from_file_location("uvit_libs.uvit", os.path.join(root, "libs", "uvit.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["uvit_libs.uvit"] = mod
    spec.loader.exec_module(mod)
    nnet = mod.UViT(**UVIT)
    nnet.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    net = UViTEps(nnet).to(device).eval()
    x_hat = lambda x_t, out, lv: (x_t - lv["beta"] * out) / lv["alpha"]
    return net, uvit_level, x_hat, lambda taps: TokenHooks(net, taps, nnet.extras)


def load_otcfm(path, device):
    from torchcfm.models.unet.unet import UNetModelWrapper
    sd = torch.load(path, map_location="cpu")["ema_model"]
    if all(k.startswith("module.") for k in sd):
        sd = {k[7:]: v for k, v in sd.items()}
    unet = UNetModelWrapper(**CFM)
    unet.load_state_dict(sd, strict=True)
    net = CFMVel(unet).to(device).eval()
    x_hat = lambda x_t, out, lv: x_t + lv["beta"] * out
    return net, cfm_level, x_hat, lambda taps: TapHooks(net, taps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--uvit_root", default=os.path.join(ROOT, "third_party", "U-ViT"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "eigenscore_exact"))
    ap.add_argument("--id", default="cifar10")
    ap.add_argument("--oods", nargs="+", default=["cifar100", "svhn", "celeba"])
    ap.add_argument("--tap", default=None)
    ap.add_argument("--levels", nargs="+", type=int, default=None)
    ap.add_argument("--M", type=int, default=None)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--recon_levels", nargs="+", type=int, default=RECON)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = dict(CONFIGS[args.backbone])
    for k in ("model", "tap", "levels", "M", "K", "delta", "gamma"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    model_path = cfg["model"] if os.path.isabs(cfg["model"]) else os.path.join(ROOT, cfg["model"])

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    if args.backbone == "uvit":
        net, level, x_hat, make_hooks = load_uvit(model_path, args.uvit_root, device)
    else:
        net, level, x_hat, make_hooks = load_otcfm(model_path, device)
    for p in net.parameters():
        p.requires_grad_(False)
    tap, levels = cfg["tap"], cfg["levels"]
    L = {t: level(t) for t in sorted(set(levels) | set(args.recon_levels))}
    time = lambda n, lv: torch.full((n,), lv["t"], dtype=torch.float32, device=device)
    print(f"{args.backbone}: tap {tap}  levels {levels}  M={cfg['M']} K={cfg['K']} delta={cfg['delta']}  "
          f"gamma={cfg['gamma']}  recon {args.recon_levels} x {args.draws}  device={device}")

    cal_idx, test_idx = split_indices(1000, seed=42)
    if args.limit:
        cal_idx, test_idx = cal_idx[:args.limit], test_idx[:args.limit]
    folder = lambda name: os.path.join(args.data, f"{name}-32")
    sets = {"cal": torch.stack(load_folder(folder(args.id), cal_idx, size=32)),
            "id": torch.stack(load_folder(folder(args.id), test_idx, size=32))}
    for o in args.oods:
        sets[o] = torch.stack(load_folder(folder(o), test_idx, size=32))

    J, R = {}, {}
    for s, X in sets.items():
        R[s] = {}
        for t in args.recon_levels:
            lv, err = L[t], np.zeros((len(X), args.draws))
            for d in range(args.draws):
                for a in range(0, len(X), args.batch):
                    xb = X[a:a + args.batch].to(device)
                    e = torch.stack([torch.randn(xb.shape[1:], generator=generator(recon_seed(a + j, t, d), device),
                                                 device=device) for j in range(len(xb))])
                    x_t = lv["alpha"] * xb + lv["beta"] * e
                    out = x_hat(x_t, net(x_t, time(len(xb), lv)), lv)
                    err[a:a + len(xb), d] = ((out - xb) ** 2).mean(dim=(1, 2, 3)).double().cpu().numpy()
            R[s][t] = err.mean(1)
        print(f"  [{s}] recon done")
    hooks = make_hooks([tap])
    for s, X in sets.items():
        J[s] = {t: np.zeros(len(X)) for t in levels}
        for i in range(len(X)):
            x = X[i].to(device)
            for t in levels:
                lv = L[t]
                gen = generator(sens_seed(i, t), device)
                x_t = lv["alpha"] * x + lv["beta"] * torch.randn(x.shape, generator=gen, device=device)
                J[s][t][i] = sensitivity(net, hooks.buf, x_t, lambda n, lv=lv: time(n, lv), [tap], gen,
                                         M=cfg["M"], K=cfg["K"], eps=cfg["delta"])[tap]
        print(f"  [{s}] sensitivity done")
    hooks.remove()

    lv, w = level_weights(J["cal"], levels, "uniform")
    zj = standardize(zsum(J, lv, "cal", w, eps=1e-9), "cal", eps=1e-9)
    zr = standardize(zsum(R, args.recon_levels, "cal", eps=1e-9), "cal", eps=1e-9)
    g = cfg["gamma"]
    report({s: g * zr[s] + (1 - g) * zj[s] for s in sets}, args.oods)


if __name__ == "__main__":
    main()
