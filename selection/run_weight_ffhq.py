import argparse
import json
import os

import numpy as np
import torch

from fusion_detector.data import split_indices
from highres.extract_jac_ffhq_aligned import DATA, load_backbone, load_imgs
from .criteria import select_taus
from .ffhq import CACHE, ID_DIR, RECON_TAUS, extract_jac, extract_recon
from .proxy import TRANSFORMS
from .weight import fusion_weight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id_dir", default=os.path.join(DATA, ID_DIR))
    ap.add_argument("--selection", default=None)
    ap.add_argument("--tap", default=None)
    ap.add_argument("--taus", nargs="+", type=int, default=None)
    ap.add_argument("--recon_taus", nargs="+", type=int, default=RECON_TAUS)
    ap.add_argument("--gamma_weights", choices=["uniform", "cv"], default="uniform")
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.selection:
        sel = json.load(open(args.selection))
        tap, taus = sel["tap"], [int(t) for t in sel["taus"]]
    else:
        tap, taus = args.tap, args.taus
    if tap is None or not taus:
        ap.error("give --selection or both --tap and --taus")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, abar = load_backbone(device)

    cal_idx, _ = split_indices(args.n, seed=args.split_seed)
    cache = args.cache
    if args.limit:
        cal_idx = cal_idx[:args.limit]
        cache = os.path.join(cache, f"limit{args.limit}")
    cal = list(load_imgs(args.id_dir, cal_idx))
    names = ["clean"] + TRANSFORMS

    j = extract_jac(model, abar, cal, names, [tap], taus, cache,
                    args.M, args.K, args.eps, min(args.chunk, 2 * args.M), device)
    r = extract_recon(model, abar, cal, names, args.recon_taus, cache, args.draws, args.chunk, device)

    if args.gamma_weights == "cv":
        _, w, _ = select_taus({(tap, t): j[("clean", tap, t)] for t in taus}, tap, taus, len(taus))
    else:
        w = {t: 1.0 for t in taus}
    jst = {t: (j[("clean", tap, t)].mean(), j[("clean", tap, t)].std() + 1e-12) for t in taus}
    rst = {t: (r[("clean", t)].mean(), r[("clean", t)].std() + 1e-12) for t in args.recon_taus}

    def agg_j(n):
        return sum(w[t] * (j[(n, tap, t)] - jst[t][0]) / jst[t][1] for t in taus)

    def agg_r(n):
        return sum((r[(n, t)] - rst[t][0]) / rst[t][1] for t in args.recon_taus)

    res = fusion_weight(agg_r("clean"), agg_j("clean"),
                        {g: agg_r(g) for g in TRANSFORMS}, {g: agg_j(g) for g in TRANSFORMS})
    res.update(tap=tap, taus=taus, recon_taus=args.recon_taus,
               config=dict(M=args.M, K=args.K, eps=args.eps, draws=args.draws, n=args.n,
                           split_seed=args.split_seed, gamma_weights=args.gamma_weights))
    print(json.dumps(res, indent=1))
    print(f"\ngamma {res['gamma']:.3f} ({res['branch']})")
    print(f"use:  --gamma {res['gamma']:.3f}")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
