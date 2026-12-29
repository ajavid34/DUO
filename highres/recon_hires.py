import os, sys, glob
import numpy as np
import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from itertools import combinations
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DUO_DATA_HIRES", os.path.join(_HERE, "data"))
MODELS = os.environ.get("DUO_MODELS_HIRES", os.path.join(_HERE, "..", "models"))
RCACHE = os.path.join(_HERE, "cache_recon"); os.makedirs(RCACHE, exist_ok=True)
DRAWS = 1

EXPS = {
    "ffhq": dict(res=256, id_dir="ffhq-256", oods={"afhq": "afhq-256", "micro": "microscopy-256"},
                 ts=[25, 50, 150, 200, 250], chunk=8, tscale=1.0,
                 jac_cache=os.path.join(_HERE, "cache_jac"),
                 jac_units=[("output_blocks.5", 150), ("output_blocks.5", 200), ("output_blocks.5", 250)],
                 jac_sets=dict(id="ffhq__id", id_cal="ffhq__id_cal", afhq="ffhq__afhq", micro="ffhq__micro")),
}


def load_backbone(exp, device):
    sys.path.insert(0, os.environ.get("DUO_GUIDED_DIFFUSION", os.path.join(_HERE, "..", "third_party", "guided-diffusion")))
    from guided_diffusion.script_util import create_model_and_diffusion as cmd, model_and_diffusion_defaults as md
    d = md(); d.update(dict(image_size=256, num_channels=256, num_res_blocks=2, num_head_channels=64,
                            attention_resolutions="32,16,8", resblock_updown=True, use_scale_shift_norm=True,
                            learn_sigma=True, diffusion_steps=1000, noise_schedule="linear"))
    model, diff = cmd(**d); model.load_state_dict(torch.load(os.path.join(MODELS, "ffhq.pt"), map_location="cpu"))
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    abar = torch.tensor(diff.alphas_cumprod, dtype=torch.float32, device=device)
    return model, abar


def load_imgs(folder, idx, res):
    fs = sorted(f for f in glob.glob(os.path.join(folder, "*"))
                if f.lower().endswith((".png", ".jpg", ".jpeg")))
    to = lambda f: torch.from_numpy(np.array(Image.open(f).convert("RGB").resize((res, res)))).permute(2, 0, 1).float() / 127.5 - 1
    return torch.stack([to(fs[i]) for i in idx])


def auroc(a, b): return roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])


@torch.no_grad()
def recon_error(model, abar, X, t, res, chunk, device, tscale):
    ab = abar[t]; N = X.shape[0]; err = np.zeros(N)
    for s in range(0, N, chunk):
        xb = X[s:s + chunk].to(device); acc = torch.zeros(len(xb), device=device)
        for _ in range(DRAWS):
            eps = torch.randn_like(xb)
            xt = ab.sqrt() * xb + (1 - ab).sqrt() * eps
            tt = torch.full((len(xb),), t, device=device, dtype=torch.long)
            tcond = tt if tscale == 1.0 else tt.float() * tscale
            pred = model(xt, tcond)[:, :3]
            acc += ((pred - eps) ** 2).mean(dim=(1, 2, 3))
        err[s:s + len(xb)] = (acc / DRAWS).cpu().numpy()
    return err


def rpath(exp, setn, t): return os.path.join(RCACHE, f"{exp}__{setn}__t{t}.npy")


def jac_zsum(cfg):
    jc, units, sets = cfg["jac_cache"], cfg["jac_units"], cfg["jac_sets"]
    def jp(setn, tap, t):
        for nm in (f"{setn}__{tap}__t{t}.npy", f"{setn}__{tap}__t{t}__M32R1.npy"):
            p = os.path.join(jc, nm)
            if os.path.exists(p):
                return p
        return None
    raw = {}
    for skey, sname in sets.items():
        for tap, t in units:
            p = jp(sname, tap, t)
            if p is None:
                return None
            raw[(skey, tap, t)] = np.load(p)
    cal = "id_cal"
    res = {}
    for skey in sets:
        zz = None
        for tap, t in units:
            c = raw[(cal, tap, t)]
            z = (raw[(skey, tap, t)] - c.mean()) / (c.std() + 1e-9)
            zz = z if zz is None else zz + z
        res[skey] = zz
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="ffhq", choices=list(EXPS))
    args = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    device = torch.device("cuda")
    _, test_idx = train_test_split(np.arange(1000), test_size=0.5, random_state=42)
    cal_idx, _ = train_test_split(np.arange(1000), test_size=0.5, random_state=42)

    for exp, cfg in [(args.exp, EXPS[args.exp])]:
        res, ts = cfg["res"], cfg["ts"]
        sets = {"id_cal": (cfg["id_dir"], cal_idx), "id": (cfg["id_dir"], test_idx)}
        for okey, odir in cfg["oods"].items():
            sets[okey] = (odir, test_idx)
        if not all(os.path.exists(rpath(exp, s, t)) for s in sets for t in ts):
            model, abar = load_backbone(exp, device)
            for setn, (folder, idx) in sets.items():
                if all(os.path.exists(rpath(exp, setn, t)) for t in ts):
                    continue
                X = load_imgs(os.path.join(DATA, folder), idx, res)
                for t in ts:
                    np.save(rpath(exp, setn, t), recon_error(model, abar, X, t, res, cfg["chunk"], device, cfg["tscale"]))
                print(f"  [{exp}/{setn}] recon done", flush=True)
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    for exp, cfg in [(args.exp, EXPS[args.exp])]:
        ts = cfg["ts"]; oods = list(cfg["oods"])
        cal = {t: np.load(rpath(exp, "id_cal", t)) for t in ts}
        z = lambda s, t: (np.load(rpath(exp, s, t)) - cal[t].mean()) / (cal[t].std() + 1e-9)
        print(f"\n@@@ EXP={exp}  OODs={oods}")
        print("NOISEGRID " + " ".join(oods))
        for t in ts:
            print(f"NG {t} " + " ".join(f"{auroc(z('id', t), z(o, t)):.3f}" for o in oods))
        for o in oods:
            b1 = max(auroc(z("id", t), z(o, t)) for t in ts)
            allt = auroc(sum(z("id", t) for t in ts), sum(z(o, t) for t in ts))
            print(f"R {o:<8} oneside_best1={b1:.3f}  oneside_allt={allt:.3f}")
        J = jac_zsum(cfg)
        if J is None:
            print("JAC cache not found — skip fusion"); continue
        jac = {o: auroc(J["id"], J[o]) for o in oods}
        print("JAC " + " ".join(f"{o}={jac[o]:.3f}" for o in oods))
        rcal = sum(z("id_cal", t) for t in ts); rmu, rsd = rcal.mean(), rcal.std() + 1e-9
        jcal = J["id_cal"]; jmu, jsd = jcal.mean(), jcal.std() + 1e-9
        fr = lambda s: (sum(z(s, t) for t in ts) - rmu) / rsd
        fj = lambda s: (J[s] - jmu) / jsd
        print("FUSEGRID(1s-recon (+) jac) " + " ".join(oods) + " mean")
        for a in [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]:
            aus = [auroc(a * fr("id") + (1 - a) * fj("id"), a * fr(o) + (1 - a) * fj(o)) for o in oods]
            print(f"FG {a:.2f} " + " ".join(f"{x:.3f}" for x in aus) + f" {np.mean(aus):.3f}")


if __name__ == "__main__":
    main()
