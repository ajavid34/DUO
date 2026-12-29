# High resolution (FFHQ-256)

FFHQ-256 as ID, AFHQ and Microscopy as OOD, on a frozen 256x256 DDPM.

## Datasets / Models

```bash
bash scripts/download_weights_hires.sh
```

Fetches the FFHQ-256 DDPM from
[ddpm-segmentation](https://storage.yandexcloud.net/yandex-research/ddpm-segmentation/models/ddpm_checkpoints/ffhq.pt)
into `models/ffhq.pt`. Put the FFHQ, AFHQ and Microscopy images in
`highres/data/{ffhq,afhq,microscopy}-256`.

## Usage Example

Extract the two channels, then score:

```bash
python highres/extract_jac_ffhq_aligned.py
python highres/recon_hires.py
python highres/reproduce_ffhq.py
```

The tap is `output_blocks.5` at timesteps 150, 200 and 250, and the reconstruction channel
uses timesteps 25, 50, 150, 200 and 250 with one noise draw each. The model takes raw integer
timesteps.
