import argparse
import json

import numpy as np
import torch

from fusion_detector.backbones import calculate_noise_level, load_edm
from fusion_detector.data import load_folder, split_indices
from fusion_detector.detector import TapHooks, feature_jacobian_scores, recon_scores
from .criteria import select_taus
from .proxy import TRANSFORMS, proxy_bank
from .weight import fusion_weight

RECON_TAUS = [5, 10, 25, 50, 100, 150, 200, 300, 400]


def _jac(model, hooks, images, tap, taus, noiser, time_arg, device, M, K, eps):
    out = {tau: [] for tau in taus}
    for x in images:
        x = x.to(device)
        for tau in taus:
            x_t = noiser(x, tau)
            s = feature_jacobian_scores(model, hooks, x_t, lambda n, t=tau: time_arg(n, t),
                                        [tap], M=M, K=K, eps=eps)
            out[tau].append(s[tap])
    return {t: np.asarray(v) for t, v in out.items()}


def _recon(model, images, taus, device, draws):
    X = torch.stack(images).to(device)
    return {t: recon_scores(model, X, calculate_noise_level(t), device, draws=draws) for t in taus}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--id_dir", required=True)
    ap.add_argument("--eigenscore_root", default=None)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--tap", default=None)
    ap.add_argument("--taus", nargs="+", type=int, default=None)
    ap.add_argument("--recon_taus", nargs="+", type=int, default=RECON_TAUS)
    ap.add_argument("--gamma_weights", choices=["uniform", "cv"], default="uniform")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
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

    model, noiser, time_arg, _ = load_edm(args.model, device, args.eigenscore_root)
    hooks = TapHooks(model, [tap])

    cal_idx, _ = split_indices(args.n, seed=args.split_seed)
    if args.limit:
        cal_idx = cal_idx[:args.limit]
    cal = load_folder(args.id_dir, cal_idx, size=32)
    bank = proxy_bank(cal, TRANSFORMS)

    cal_j = _jac(model, hooks, cal, tap, taus, noiser, time_arg, device, args.M, args.K, args.eps)
    bank_j = {n: _jac(model, hooks, imgs, tap, taus, noiser, time_arg, device,
                      args.M, args.K, args.eps) for n, imgs in bank.items()}
    cal_r = _recon(model, cal, args.recon_taus, device, args.draws)
    bank_r = {n: _recon(model, imgs, args.recon_taus, device, args.draws) for n, imgs in bank.items()}

    if args.gamma_weights == "cv":
        _, w, _ = select_taus({(tap, t): v for t, v in cal_j.items()}, tap, taus, len(taus))
    else:
        w = {t: 1.0 for t in taus}
    jst = {t: (cal_j[t].mean(), cal_j[t].std() + 1e-12) for t in taus}
    rst = {t: (cal_r[t].mean(), cal_r[t].std() + 1e-12) for t in args.recon_taus}

    def agg_j(s):
        return sum(w[t] * (s[t] - jst[t][0]) / jst[t][1] for t in taus)

    def agg_r(s):
        return sum((s[t] - rst[t][0]) / rst[t][1] for t in args.recon_taus)

    res = fusion_weight(agg_r(cal_r), agg_j(cal_j),
                        {n: agg_r(s) for n, s in bank_r.items()},
                        {n: agg_j(s) for n, s in bank_j.items()})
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
