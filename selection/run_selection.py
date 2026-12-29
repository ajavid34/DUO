import argparse
import json

import numpy as np
import torch

from fusion_detector.backbones import load_edm
from fusion_detector.data import load_folder, split_indices
from fusion_detector.detector import TapHooks, feature_jacobian_scores
from .criteria import select_tap, select_taus
from .proxy import TRANSFORMS, proxy_bank

DEFAULT_TAUS = [10, 25, 50, 100, 150]


def _jac(model, hooks, images, taps, taus, noiser, time_arg, device, M, K, eps):
    out = {(tap, tau): [] for tap in taps for tau in taus}
    for x in images:
        x = x.to(device)
        for tau in taus:
            x_t = noiser(x, tau)
            s = feature_jacobian_scores(model, hooks, x_t, lambda n, t=tau: time_arg(n, t),
                                        taps, M=M, K=K, eps=eps)
            for tap in taps:
                out[(tap, tau)].append(s[tap])
    return {k: np.asarray(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--id_dir", required=True)
    ap.add_argument("--eigenscore_root", default=None)
    ap.add_argument("--taps", nargs="+", required=True)
    ap.add_argument("--taus", nargs="+", type=int, default=DEFAULT_TAUS)
    ap.add_argument("--k_ens", type=int, default=3)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, noiser, time_arg, _ = load_edm(args.model, device, args.eigenscore_root)
    hooks = TapHooks(model, args.taps)

    cal_idx, _ = split_indices(args.n, seed=args.split_seed)
    if args.limit:
        cal_idx = cal_idx[:args.limit]
    cal = load_folder(args.id_dir, cal_idx, size=32)
    bank = proxy_bank(cal, TRANSFORMS)

    clean_j = _jac(model, hooks, cal, args.taps, args.taus, noiser, time_arg,
                   device, args.M, args.K, args.eps)
    proxy_j = {n: _jac(model, hooks, imgs, args.taps, args.taus, noiser, time_arg,
                       device, args.M, args.K, args.eps) for n, imgs in bank.items()}

    tap, tap_scores = select_tap(clean_j, proxy_j, args.taps, args.taus)
    taus, weights, cvs = select_taus(clean_j, tap, args.taus, args.k_ens)

    result = dict(tap=tap, taus=taus, weights={str(k): v for k, v in weights.items()},
                  tap_scores=tap_scores, cv={str(k): v for k, v in cvs.items()},
                  config=dict(M=args.M, K=args.K, eps=args.eps, k_ens=args.k_ens,
                              taus=args.taus, n=args.n, split_seed=args.split_seed))
    print(json.dumps(result, indent=1))
    print(f"\nselected tap {tap}  taus {taus}")
    print("use:  --jac_units " + " ".join(f"{tap}:{t}" for t in taus))
    if args.out:
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
