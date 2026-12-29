import os
import sys
import glob
import argparse

import numpy as np
import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.model_selection import train_test_split

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DUO_DATA_HIRES", os.path.join(_HERE, "data"))
MODELS = os.environ.get("DUO_MODELS_HIRES", os.path.join(_HERE, "..", "models"))
GD_ROOT = os.environ.get("DUO_GUIDED_DIFFUSION", os.path.join(_HERE, "..", "third_party", "guided-diffusion"))
JCACHE = os.path.join(_HERE, "cache_jac")

TAP = "output_blocks.5"
TS = [150, 200, 250]
M_DEPLOYED = 8
K = 3
EPS = 0.1
RES = 256
GB = 1024 ** 3

SET_DIRS = {
    "id_cal": "ffhq-256",
    "id":     "ffhq-256",
    "afhq":   "afhq-256",
    "micro":  "microscopy-256",
}


def load_backbone(device):
    sys.path.insert(0, GD_ROOT)
    from guided_diffusion.script_util import (
        create_model_and_diffusion as cmd,
        model_and_diffusion_defaults as md,
    )
    d = md()
    d.update(dict(image_size=256, num_channels=256, num_res_blocks=2, num_head_channels=64,
                  attention_resolutions="32,16,8", resblock_updown=True, use_scale_shift_norm=True,
                  learn_sigma=True, diffusion_steps=1000, noise_schedule="linear"))
    model, diff = cmd(**d)
    model.load_state_dict(torch.load(os.path.join(MODELS, "ffhq.pt"), map_location="cpu"))
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    abar = torch.tensor(diff.alphas_cumprod, dtype=torch.float32, device=device)
    return model, abar


def load_imgs(folder, idx):
    fs = sorted(f for f in glob.glob(os.path.join(folder, "*"))
                if f.lower().endswith((".png", ".jpg", ".jpeg")))
    to = (lambda f: torch.from_numpy(np.array(Image.open(f).convert("RGB").resize((RES, RES))))
          .permute(2, 0, 1).float() / 127.5 - 1)
    return torch.stack([to(fs[i]) for i in idx])


def hook_tap(model, tap):
    matches = [name for name, _ in model.named_modules() if name.endswith(tap)]
    if len(matches) == 0:
        raise ValueError(f"tap {tap!r} matched no module in the ADM FFHQ model")
    if len(matches) > 1:
        raise ValueError(f"tap {tap!r} is NOT unique (endswith matched {matches})")
    buf = {}
    handle = None
    for name, mod in model.named_modules():
        if name == matches[0]:
            handle = mod.register_forward_hook(
                lambda _m, _i, o: buf.__setitem__(
                    tap, (o[0] if isinstance(o, (tuple, list)) else o).detach()))
            break
    return buf, handle


@torch.no_grad()
def jac_score_one(model, buf, x_t, t_int, M, chunk, device):
    C, H, W = x_t.shape
    V = torch.randn(M, C, H, W, device=device)
    V = V / V.flatten(1).norm(dim=1)[:, None, None, None]
    signed = torch.cat([V, -V], 0)
    cols = []
    for s in range(0, 2 * M, chunk):
        vb = signed[s:s + chunk]
        inp = x_t[None] + EPS * vb
        tt = torch.full((len(vb),), t_int, device=device, dtype=torch.long)
        model(inp, tt)
        cols.append(buf[TAP].reshape(len(vb), -1).float())
    phi = torch.cat(cols, 0)
    R = (phi[:M] - phi[M:]) / (2 * EPS)
    return float(torch.linalg.eigvalsh(R @ R.T)[-K:].sum())


def jpath(setn, tap, t, suffix):
    return os.path.join(JCACHE, f"ffhq__{setn}__{tap}__t{t}{suffix}.npy")


def main():
    ap = argparse.ArgumentParser(
        description="FFHQ-256 feature-Jacobian extraction.")
    ap.add_argument("--smoke-test", action="store_true",
                    help="20 imgs/set, one unit (t150), M=4, _smoke suffix, fast exit.")
    ap.add_argument("--chunk", type=int, default=8,
                    help="per-forward probe batch cap at 256x256 (<=8 recommended).")
    ap.add_argument("--mem-cap-gb", type=float, default=4.0,
                    help="soft peak-allocation cap; warns if exceeded.")
    args = ap.parse_args()

    import random
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    if not torch.cuda.is_available():
        print("[fatal] CUDA not available; FFHQ-256 extraction requires a GPU.", flush=True)
        sys.exit(1)
    device = torch.device("cuda")

    suffix = "_smoke" if args.smoke_test else ""
    M = 4 if args.smoke_test else M_DEPLOYED
    units = [(TAP, TS[0])] if args.smoke_test else [(TAP, t) for t in TS]
    n_imgs = 20 if args.smoke_test else None
    chunk = min(args.chunk, 2 * M)

    os.makedirs(JCACHE, exist_ok=True)

    print(f"[cfg] tap={TAP}  t={[t for _, t in units]}  M={M}  K={K}  eps={EPS}  "
          f"res={RES}  chunk={chunk}",
          flush=True)
    print(f"[cfg] {'SMOKE: 20 imgs/set, one unit, M=4' if args.smoke_test else 'FULL: 500 imgs/set, 3 units, M=8'}",
          flush=True)

    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] {torch.cuda.get_device_name(0)}  free {free / GB:.2f} GB / "
          f"total {total / GB:.2f} GB  (soft cap {args.mem_cap_gb:.1f} GB)", flush=True)
    if free / GB < args.mem_cap_gb + 1.0:
        print(f"[gpu] WARNING: free memory below cap+1GB headroom; reducing chunk to 4.",
              flush=True)
        chunk = min(chunk, 4)

    cal_idx, test_idx = train_test_split(np.arange(1000), test_size=0.5, random_state=42)
    set_idx = {"id_cal": cal_idx, "id": test_idx, "afhq": test_idx, "micro": test_idx}

    todo = {}
    for setn in SET_DIRS:
        miss = [(tap, t) for (tap, t) in units if not os.path.exists(jpath(setn, tap, t, suffix))]
        if miss:
            todo[setn] = miss
        else:
            print(f"  [{setn}] all units present -> skip", flush=True)
    if not todo:
        print("[done] every requested FFHQ jac cache already exists; nothing to do.", flush=True)
        return

    model, abar = load_backbone(device)
    buf, handle = hook_tap(model, TAP)
    print(f"[hook] tap {TAP!r} hooked (endswith-unique).", flush=True)

    written = []
    with torch.no_grad():
        for setn, miss_units in todo.items():
            folder = os.path.join(DATA, SET_DIRS[setn])
            idx = set_idx[setn]
            if n_imgs is not None:
                idx = idx[:n_imgs]
            print(f"  [{setn}] loading {len(idx)} imgs from {SET_DIRS[setn]} "
                  f"({'cal' if setn == 'id_cal' else 'test'} split) ...", flush=True)
            X = load_imgs(folder, idx)
            N = X.shape[0]
            acc = {(tap, t): np.zeros(N, dtype=np.float64) for (tap, t) in miss_units}
            for i in range(N):
                x = X[i].to(device)
                for (tap, t) in miss_units:
                    ab = abar[t]
                    eps = torch.randn_like(x)
                    x_t = ab.sqrt() * x + (1 - ab).sqrt() * eps
                    acc[(tap, t)][i] = jac_score_one(model, buf, x_t, int(t), M, chunk, device)
                if (i + 1) % 50 == 0 or (i + 1) == N:
                    used = torch.cuda.max_memory_allocated() / GB
                    print(f"    [{setn}] {i + 1}/{N}  peak {used:.2f} GB", flush=True)
                    if used > args.mem_cap_gb:
                        print(f"    [warn] peak alloc {used:.2f} GB exceeded soft cap "
                              f"{args.mem_cap_gb:.2f} GB", flush=True)
            for (tap, t), arr in acc.items():
                p = jpath(setn, tap, t, suffix)
                np.save(p, arr)
                written.append(p)
                print(f"    [{setn}] saved {os.path.basename(p)}  "
                      f"(N={N}, mean={arr.mean():.4g})", flush=True)
            del X
            torch.cuda.empty_cache()

    handle.remove()
    del model
    torch.cuda.empty_cache()

    print(f"\n[done] wrote {len(written)} file(s) into {JCACHE}", flush=True)
    for p in written:
        print(f"  {p}", flush=True)
    if args.smoke_test:
        print("[smoke] 20 imgs/set, one unit (t150), M=4 -> _smoke files; NOT the "
              "deployed caches. Run full mode (no flag) for the 12 reported files.",
              flush=True)
    else:
        print("[next] run highres/recon_hires.py, then highres/reproduce_ffhq.py "
              "to fuse these caches with cache_recon.", flush=True)


if __name__ == "__main__":
    main()
