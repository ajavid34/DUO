import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fusion_detector.channels import (sens_seed, crc_seed, generator, sensitivity, level_weights,
                                      zsum, standardize, report)
from fusion_detector.detector import TapHooks

SETS = dict(cal="benchmark_imglist/imagenet/val_imagenet.txt",
            id="benchmark_imglist/imagenet/test_imagenet.txt",
            inaturalist="benchmark_imglist/imagenet/test_inaturalist.txt",
            sun="SUN", places="Places", textures="dtd")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp")
RES = 256


def load_model(path, device):
    sys.path.insert(0, os.path.join(ROOT, "third_party", "guided-diffusion"))
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults
    d = model_and_diffusion_defaults()
    d.update(dict(image_size=256, num_channels=256, num_res_blocks=2, num_head_channels=64,
                  attention_resolutions="32,16,8", resblock_updown=True, use_scale_shift_norm=True,
                  learn_sigma=True, diffusion_steps=1000, noise_schedule="linear"))
    model, diff = create_model_and_diffusion(**d)
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, torch.tensor(diff.alphas_cumprod, dtype=torch.float32, device=device)


def center_crop_arr(pil_image, image_size):
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y:crop_y + image_size, crop_x:crop_x + image_size]


def listing(spec, data, image_root):
    p = spec if os.path.isabs(spec) else os.path.join(data, spec)
    if p.endswith(".txt"):
        with open(p) as f:
            return [os.path.join(image_root, ln.split()[0]) for ln in f if ln.strip()]
    rel = []
    for d, dirs, files in os.walk(p):
        dirs[:] = [x for x in dirs if x != "__MACOSX"]
        for f in files:
            if f.lower().endswith(IMG_EXT) and not f.startswith("._"):
                rel.append(os.path.relpath(os.path.join(d, f), p).replace(os.sep, "/"))
    return [os.path.join(p, r) for r in sorted(rel)]


def load_rows(spec, data, image_root, n, limit):
    paths = listing(spec, data, image_root)
    rows = sorted(np.random.default_rng(0).choice(len(paths), n, replace=False))[:limit]
    to = lambda f: torch.from_numpy(center_crop_arr(Image.open(f).convert("RGB"), RES)).permute(2, 0, 1).float() / 127.5 - 1
    return [int(r) for r in rows], torch.stack([to(paths[r]) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "256x256_diffusion_uncond.pt"))
    ap.add_argument("--data", default=os.path.join(ROOT, "highres", "data", "imagenet1k"))
    ap.add_argument("--image_root", default=None)
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--tap", default="output_blocks.0")
    ap.add_argument("--levels", nargs="+", type=int, default=[25, 50, 150])
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.22)
    ap.add_argument("--recon_levels", nargs="+", type=int, default=[25, 50, 150, 200, 250])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--cache", default=os.path.join(ROOT, "highres", "cache_in1k"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    specs = dict(kv.split("=", 1) for kv in args.sets) if args.sets else dict(SETS)
    image_root = args.image_root or os.path.join(args.data, "images_largescale")
    oods = [s for s in specs if s not in ("cal", "id")]

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    os.makedirs(args.cache, exist_ok=True)
    print(f"ImageNet-1K: tap {args.tap}  levels {args.levels}  M={args.M} K={args.K} delta={args.delta}  "
          f"gamma={args.gamma}  recon {args.recon_levels}  device={device}")

    sfx = f"_n{args.limit}" if args.limit else ""
    jpath = lambda s, t: os.path.join(args.cache, f"{s}__{args.tap}__M{args.M}K{args.K}d{args.delta}__t{t}{sfx}.npy")
    rpath = lambda s, t: os.path.join(args.cache, f"{s}__recon__t{t}{sfx}.npy")
    model, hooks, abar = None, None, None
    J, R = {}, {}
    for s, spec in specs.items():
        need_j = [t for t in args.levels if not os.path.exists(jpath(s, t))]
        need_r = [t for t in args.recon_levels if args.gamma > 0 and not os.path.exists(rpath(s, t))]
        if need_j or need_r:
            if model is None:
                model, abar = load_model(args.model, device)
                hooks = TapHooks(model, [args.tap])
            rows, X = load_rows(spec, args.data, image_root, args.n, args.limit)
            tt = lambda n, t: torch.full((n,), int(t), dtype=torch.long, device=device)
            for t in need_j:
                v = np.zeros(len(X))
                for i, r in enumerate(rows):
                    x, ab = X[i].to(device), abar[t]
                    gen = generator(sens_seed(r, t), device)
                    x_t = ab.sqrt() * x + (1 - ab).sqrt() * torch.randn(x.shape, generator=gen, device=device)
                    v[i] = sensitivity(model, hooks.buf, x_t, lambda n, t=t: tt(n, t), [args.tap], gen,
                                       M=args.M, K=args.K, eps=args.delta, chunk=args.chunk)[args.tap]
                np.save(jpath(s, t), v)
            for t in need_r:
                v = np.zeros(len(X))
                for i, r in enumerate(rows):
                    x, ab = X[i].to(device)[None], abar[t]
                    e = torch.randn(x.shape, generator=generator(crc_seed("g9recon", r, t), device), device=device)
                    pred = model(ab.sqrt() * x + (1 - ab).sqrt() * e, tt(1, t))[:, :3]
                    v[i] = float(((pred - e) ** 2).mean())
                np.save(rpath(s, t), v)
            print(f"  [{s}] done")
        J[s] = {t: np.load(jpath(s, t)) for t in args.levels}
        if args.gamma > 0:
            R[s] = {t: np.load(rpath(s, t)) for t in args.recon_levels}
    if hooks is not None:
        hooks.remove()

    lv, w = level_weights(J["cal"], args.levels, "cv")
    zj = standardize(zsum(J, lv, "cal", w), "cal")
    if args.gamma > 0:
        zr = standardize(zsum(R, args.recon_levels, "cal"), "cal")
        S = {s: args.gamma * zr[s] + (1 - args.gamma) * zj[s] for s in specs}
    else:
        S = zj
    report(S, oods)


if __name__ == "__main__":
    main()
