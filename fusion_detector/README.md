# DUO detector (32x32 EDM)

Two label-free channels of a frozen denoiser, each standardized on an ID calibration
split and combined into one score. Higher means more OOD.

```
S(x) = gamma * z(recon(x)) + (1 - gamma) * z(sensitivity(x))
```

- **Reconstruction** is the per-pixel denoising MSE on a fixed timestep grid, one-sided.
- **Sensitivity** is the top-`K_spec` spectral mass of the probe Gram of an intermediate
  decoder feature, estimated by central differences with `M` probes at scale `delta`,
  summed over the selected timesteps.

No labels, no training, no backward pass.

## Deployed configuration

Tap and timesteps come from ID-only selection; `gamma` is the ID-evaluated per-denoiser
weight. When the ID-only estimates do not support an interior weight, the rule returns
the endpoint favouring the channel with the larger proxy shift. `K_spec=3`, `K_ens=3`, `M=32`, `delta=0.1`, one noise draw per image and timestep,
1000 images per set split 500 calibration / 500 test.

| ID | tap | timesteps | gamma |
|---|---|---|---|
| CIFAR-10 | `dec.16x16_block1` | 10, 25, 50 | 0.206 |
| CIFAR-100 | `dec.16x16_block4` | 10, 25, 50 | 0.318 |
| SVHN | `dec.8x8_block1` | 10, 25, 50 | 0.438 |
| CelebA | `dec.8x8_block1` | 25, 50, 100 | 0.507 |

Both channels use the candidate timestep pool 10, 25, 50, 100, 150. Sensitivity keeps the
`K_ens` most stable levels from it; reconstruction uses the whole pool with one noise
draw per image and timestep (`--draws`).

## Usage Example

```bash
python -m fusion_detector.run_edm \
  --model models/cifar10-32x32.pkl --eigenscore_root third_party/eigenscore \
  --id_dir data/eigenscore_exact/cifar10-32 \
  --ood_dirs data/eigenscore_exact/cifar100-32 data/eigenscore_exact/svhn-32 \
  --jac_units dec.16x16_block1:10 dec.16x16_block1:25 dec.16x16_block1:50 \
  --gamma 0.206 --M 32 --K 3
```

`--gamma` is the reconstruction weight in the score above. `--gamma_grid` sweeps it and
prints recon-only, sensitivity-only, and each fused value. `--limit 64` runs a fast smoke check.

EDM is sigma-conditioned: the model is called as `model(x_t, sigma)` with
`sigma = calculate_noise_level(tau)`, which is vendored in `backbones.py`. The checkpoint
pickle re-executes NVIDIA `torch_utils.persistence`, so pass `--eigenscore_root` to make
the vendored EDM packages importable.

## Layout

```
fusion_detector/
|- detector.py    tap hooks, sensitivity scores, reconstruction scores, AUROC, FPR@95
|- backbones.py   frozen EDM loader and the noise schedule
|- data.py        image loading and the calibration/test split
|- fusion.py      channel standardization, fusion, result table
|- run_edm.py     command-line entry point
```
