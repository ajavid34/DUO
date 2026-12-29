import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fusion_detector.channels import (sens_seed, crc_seed, generator, sensitivity, level_weights,
                                      zsum, standardize, report)
from fusion_detector.data import load_folder, split_indices
from fusion_detector.detector import TapHooks

OODS = ["svhn", "texture", "ssb_hard", "ninco", "inaturalist", "openimage_o"]


def load_model(path, device):
    sys.path.insert(0, os.path.join(ROOT, "third_party", "guided-diffusion"))
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults
    d = model_and_diffusion_defaults()
    d.update(dict(image_size=64, num_channels=128, num_res_blocks=3, learn_sigma=True,
                  diffusion_steps=4000, noise_schedule="cosine", class_cond=False))
    model, diff = create_model_and_diffusion(**d)
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, torch.tensor(diff.alphas_cumprod, dtype=torch.float32, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "imagenet64_uncond.pt"))
    ap.add_argument("--data", default=os.path.join(ROOT, "highres", "data"))
    ap.add_argument("--id", default="imagenet64")
    ap.add_argument("--oods", nargs="+", default=OODS)
    ap.add_argument("--tap", default="output_blocks.12")
    ap.add_argument("--levels", nargs="+", type=int, default=[150, 200, 250])
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--recon_levels", nargs="+", type=int, default=[25, 50, 150, 200, 250])
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    model, abar = load_model(args.model, device)
    tt = lambda n, t: torch.full((n,), float(t), dtype=torch.float32, device=device) * 0.25
    print(f"ImageNet-64: tap {args.tap}  levels {args.levels}  M={args.M} K={args.K} delta={args.delta}  "
          f"gamma={args.gamma}  device={device}")

    cal_idx, test_idx = split_indices(1000, seed=42)
    if args.limit:
        cal_idx, test_idx = cal_idx[:args.limit], test_idx[:args.limit]
    folder = lambda name: os.path.join(args.data, f"{name}-64")
    sets = {"cal": torch.stack(load_folder(folder(args.id), cal_idx, size=64)),
            "id": torch.stack(load_folder(folder(args.id), test_idx, size=64))}
    for o in args.oods:
        sets[o] = torch.stack(load_folder(folder(o), test_idx, size=64))

    hooks = TapHooks(model, [args.tap])
    J, R = {}, {}
    for s, X in sets.items():
        J[s] = {t: np.zeros(len(X)) for t in args.levels}
        R[s] = {t: np.zeros(len(X)) for t in args.recon_levels}
        for i in range(len(X)):
            x = X[i].to(device)
            for t in args.levels:
                ab = abar[t]
                gen = generator(sens_seed(i, t), device)
                x_t = ab.sqrt() * x + (1 - ab).sqrt() * torch.randn(x.shape, generator=gen, device=device)
                J[s][t][i] = sensitivity(model, hooks.buf, x_t, lambda n, t=t: tt(n, t), [args.tap], gen,
                                         M=args.M, K=args.K, eps=args.delta, chunk=args.chunk)[args.tap]
            if args.gamma > 0:
                for t in args.recon_levels:
                    ab = abar[t]
                    e = torch.randn((1, *x.shape), generator=generator(crc_seed("g9recon", i, t), device),
                                    device=device)
                    pred = model(ab.sqrt() * x[None] + (1 - ab).sqrt() * e, tt(1, t))[:, :3]
                    R[s][t][i] = float(((pred - e) ** 2).mean())
        print(f"  [{s}] done")
    hooks.remove()

    lv, w = level_weights(J["cal"], args.levels, "cv")
    zj = standardize(zsum(J, lv, "cal", w), "cal")
    if args.gamma > 0:
        zr = standardize(zsum(R, args.recon_levels, "cal"), "cal")
        S = {s: args.gamma * zr[s] + (1 - args.gamma) * zj[s] for s in sets}
    else:
        S = zj
    report(S, args.oods)


if __name__ == "__main__":
    main()
