import argparse
import json
import os

import numpy as np
import torch

from fusion_detector.data import split_indices
from highres.extract_jac_ffhq_aligned import DATA, load_backbone, load_imgs
from .criteria import select_tap, select_taus
from .ffhq import CACHE, ID_DIR, TAPS, TAUS, extract_jac
from .proxy import TRANSFORMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id_dir", default=os.path.join(DATA, ID_DIR))
    ap.add_argument("--taps", nargs="+", default=TAPS)
    ap.add_argument("--taus", nargs="+", type=int, default=TAUS)
    ap.add_argument("--k_ens", type=int, default=3)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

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

    j = extract_jac(model, abar, cal, names, args.taps, args.taus, cache,
                    args.M, args.K, args.eps, min(args.chunk, 2 * args.M), device)
    clean_j = {(tap, t): j[("clean", tap, t)] for tap in args.taps for t in args.taus}
    proxy_j = {g: {(tap, t): j[(g, tap, t)] for tap in args.taps for t in args.taus} for g in TRANSFORMS}

    tap, tap_scores = select_tap(clean_j, proxy_j, args.taps, args.taus)
    taus, weights, cvs = select_taus(clean_j, tap, args.taus, args.k_ens)

    result = dict(tap=tap, taus=taus, weights={str(k): v for k, v in weights.items()},
                  tap_scores=tap_scores, cv={str(k): v for k, v in cvs.items()},
                  config=dict(M=args.M, K=args.K, eps=args.eps, k_ens=args.k_ens,
                              taus=args.taus, n=args.n, split_seed=args.split_seed))
    print(json.dumps(result, indent=1))
    print(f"\nselected tap {tap}  taus {taus}")
    if args.out:
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
