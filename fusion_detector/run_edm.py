import argparse
import numpy as np
import torch

from .backbones import load_edm
from .data import load_folder, split_indices
from .fusion import run_fusion


def _parse_units(taps, jac_noise, jac_units):
    if jac_units:
        units = []
        for s in jac_units:
            tap, t = s.rsplit(":", 1)
            units.append((tap, int(t)))
        return units
    if not taps or not jac_noise:
        raise SystemExit("provide either --jac_units, or both --taps and --jac_noise")
    return [(tap, t) for tap in taps for t in jac_noise]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--eigenscore_root", default=None,
                    help="path to third_party/eigenscore (only for EDM pickle unpickling; "
                         "the noise schedule is vendored, no import needed)")
    ap.add_argument("--id_dir", required=True)
    ap.add_argument("--ood_dirs", nargs="+", required=True)
    ap.add_argument("--taps", nargs="+", default=None,
                    help="jac tap name(s); units = taps x jac_noise")
    ap.add_argument("--jac_noise", nargs="+", type=int, default=None,
                    help="jac noise level(s); units = taps x jac_noise")
    ap.add_argument("--jac_units", nargs="+", default=None,
                    help="explicit jac units as tap:t (overrides taps x jac_noise)")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--noise", nargs="+", type=int,
                    default=[10, 25, 50, 100, 150],
                    help="one-sided recon noise grid")
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--gamma_grid", action="store_true",
                    help="sweep gamma in {0,0.1,0.2,0.35,0.5,0.65,0.8,1.0} and print the table")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke path: cap each set to this many images (e.g. 64)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jac_units = _parse_units(args.taps, args.jac_noise, args.jac_units)
    print(f"jac units: {jac_units}")
    print(f"recon grid: {args.noise}  draws={args.draws}  "
          f"M={args.M} K={args.K} eps={args.eps}")
    print(f"device={device}  gamma={'grid' if args.gamma_grid else args.gamma}"
          + (f"  LIMIT={args.limit} (SMOKE)" if args.limit else ""))

    model, noiser, time_arg, _denoise = load_edm(args.model, device, args.eigenscore_root)

    cal_idx, test_idx = split_indices(args.n, seed=args.split_seed)
    if args.limit:
        cal_idx, test_idx = cal_idx[:args.limit], test_idx[:args.limit]

    sets = {"id_cal": load_folder(args.id_dir, cal_idx, size=32),
            "id": load_folder(args.id_dir, test_idx, size=32)}
    for d in args.ood_dirs:
        sets[d.rstrip("/").split("/")[-1]] = load_folder(d, test_idx, size=32)

    run_fusion(model, noiser, time_arg, sets=sets, jac_units=jac_units,
               recon_noise=args.noise, device=device, id_name="id", id_cal_name="id_cal",
               gamma=args.gamma, gamma_grid=args.gamma_grid,
               M=args.M, K=args.K, eps=args.eps, draws=args.draws,
               chunk=args.chunk, batch=args.batch)


if __name__ == "__main__":
    main()
