# ID-only selection

Chooses the decoder tap, the sensitivity timesteps and the fusion weight from
in-distribution calibration data alone. No OOD data is read anywhere in this package.

The tap is scored by how well its sensitivity statistic separates the calibration
images from geometric proxy shifts of those same images (rotations and a vertical
flip). The timesteps are the `K_ens` candidates whose calibration scores have the
smallest coefficient of variation; the detector sums their standardized scores. The
fusion weight follows the two-channel result: the interior weight when both
coordinates of the plug-in are positive, otherwise the endpoint favouring the channel
with the larger proxy shift.

## Usage Example

```bash
python -m selection.run_selection \
  --model models/cifar10-32x32.pkl --eigenscore_root third_party/eigenscore \
  --id_dir data/eigenscore_exact/cifar10-32 \
  --taps dec.8x8_block1 dec.8x8_block4 dec.16x16_block1 dec.16x16_block4 \
         dec.32x32_block1 dec.32x32_block3 \
  --k_ens 3 --M 32 --K 3 --eps 0.1
```

It prints the selected tap and timesteps as ready-made arguments for
`fusion_detector.run_edm`; `--out sel.json` saves the record with the per-tap scores and
the per-timestep coefficients of variation. The fusion weight is computed separately:

```bash
python -m selection.run_weight \
  --model models/cifar10-32x32.pkl --eigenscore_root third_party/eigenscore \
  --id_dir data/eigenscore_exact/cifar10-32 --selection sel.json
```

It prints the weight with the correlation, channel shifts and branch behind it.

## Layout

```
selection/
|- proxy.py         geometric proxy shifts of the calibration images
|- criteria.py      tap score and the coefficient-of-variation timestep choice
|- weight.py        the fusion-weight plug-in and its branches
|- run_selection.py tap and timestep selection
|- run_weight.py    fusion weight
```
