<h1 align="center">DUO: Dual Readouts of Diffusion Models for OOD Detection</h1>

<p align="center"><i>Training-free, label-free OOD detection from a frozen diffusion model.</i></p>

<p align="center">
  <b>Alireza Javid</b><sup>1</sup> &nbsp;&middot;&nbsp;
  <b>Shirin Shoushtari</b><sup>2</sup> &nbsp;&middot;&nbsp;
  <b>Nuria Gonz&aacute;lez-Prelcic</b><sup>1</sup>
  <br>
  <sup>1</sup>University of California, San Diego &nbsp;&nbsp;&nbsp; <sup>2</sup>Washington University in St. Louis
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=2L04XFPBON"><img src="https://img.shields.io/badge/ICLR-2027-3c4450?style=flat-square" alt="ICLR 2027"></a>
  <a href="https://arxiv.org/abs/2611.13304"><img src="https://img.shields.io/badge/arXiv-2611.13304-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv 2611.13304"></a>
  <a href="https://ajavid34.github.io/duo/"><img src="https://img.shields.io/badge/project-page-2f6feb?style=flat-square" alt="Project page"></a>
</p>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of DUO: a test image is noised and passed through a frozen diffusion denoiser; a reconstruction channel and a sensitivity channel each give a score, and the two are combined into one OOD score.">
</p>

**Overview.** A test image is noised and passed through a frozen diffusion denoiser. The
reconstruction channel measures the denoising residual; the sensitivity channel measures the
local response of an intermediate feature map to input perturbations. The two scores are
combined into the DUO score, with higher values indicating OOD.

## Abstract

Diffusion models are powerful generative methods for learning and sampling from complex data distributions. Safely deploying these models requires detecting inputs that fall outside their training distribution. Because diffusion models recover clean samples from noisy inputs, reconstruction error is often used for out-of-distribution (OOD) detection. This approach assumes that in-distribution (ID) inputs are reconstructed more accurately than OOD inputs. However, OOD inputs may be reconstructed equally well or even better, making this score unreliable. We therefore propose the leading *sensitivity spectrum* of intermediate denoising features as a complementary OOD signal and demonstrate that it remains informative when reconstruction error is misleading. We introduce DUal-readout of diffusion models for OOD detection (DUO), a fully unsupervised, training-free OOD detector that combines reconstruction error and feature sensitivity. DUO improves average AUROC by approximately 6% points over the strongest baselines while substantially reducing inference cost, and achieves SOTA on near-OOD and high-resolution benchmarks.

## Setup

```bash
git clone https://github.com/ajavid34/DUO.git
cd DUO
pip install -r requirements.txt
```

### Datasets and models

We follow the evaluation protocol of [EigenScore](https://github.com/wustl-cig/EigenScore)
for datasets, baselines and diffusion models wherever possible. This repository holds code
only. Images and checkpoints go here:

```text
DUO/
├── models/
│   ├── cifar10-32x32.pkl  cifar100-32x32.pkl
│   ├── svhn-32x32.pkl  CelebA-32x32.pkl
│   ├── ffhq.pt  imagenet64_uncond.pt  256x256_diffusion_uncond.pt
│   ├── otcfm_cifar10_weights_step_400000.pt
│   └── cifar10_uvit_small.pth
├── data/
│   ├── eigenscore_exact/{celeba,cifar10,cifar100,svhn}-32
│   ├── extra_ood/{lsun,isun,texture}-32
│   └── tinyimagenet-32
└── highres/data/
    ├── {ffhq,afhq,microscopy}-256
    ├── {name}-64
    └── imagenet1k/
```

- **Main benchmark.** The CelebA, CIFAR-10, CIFAR-100 and SVHN images and the four EDM
  checkpoints are available from the EigenScore repository.
- **Additional OOD datasets.** LSUN, iSUN, Textures and TinyImageNet are the standard public
  benchmarks, resized to 32x32.
- **High resolution, ImageNet and OT-CFM.** `bash scripts/download_weights_hires.sh` fetches the
  FFHQ-256 DDPM and the ImageNet-64, ImageNet-1K (256x256) and OT-CFM checkpoints.
  `highres/data/imagenet1k` holds the OpenOOD v1.5 image lists and images, and the SUN, Places
  and DTD archives.
- **U-ViT.** `cifar10_uvit_small.pth` is the CIFAR10 (U-ViT-S/2) checkpoint of
  [U-ViT](https://github.com/baofff/U-ViT).

U-ViT also needs its repository and `einops`, and OT-CFM needs `torchcfm`:

```bash
git clone https://github.com/baofff/U-ViT third_party/U-ViT
pip install einops
pip install --no-deps torchcfm==1.0.4 pot
```

## Run

One command per experiment:

| Experiment | Command |
|:--|:--|
| **Main benchmark**<br>CIFAR-10, CIFAR-100, SVHN and CelebA,<br>each against the other three | `bash scripts/reproduce_table1.sh` |
| **Additional OOD datasets**<br>CIFAR-10 and CIFAR-100 &rarr;<br>LSUN, iSUN, Textures, TinyImageNet | `bash scripts/reproduce_addood.sh` |
| **High resolution**<br>FFHQ-256 &rarr; AFHQ, Microscopy | `bash scripts/reproduce_hires.sh` |
| **ImageNet-64**<br>ImageNet-64 &rarr; SVHN, Textures, SSB-hard,<br>NINCO, iNaturalist, OpenImage-O | `python highres/in64.py` |
| **ImageNet-1K**<br>ImageNet-1K &rarr; iNaturalist, SUN,<br>Places, Textures | `python highres/in1k.py` |
| **Diffusion transformer** (U-ViT)<br>CIFAR-10 &rarr; CIFAR-100, SVHN, CelebA | `python dit_flow/run.py --backbone uvit` |
| **Flow matching** (OT-CFM)<br>CIFAR-10 &rarr; CIFAR-100, SVHN, CelebA | `python dit_flow/run.py --backbone otcfm` |

## Repository layout

| Folder | Contents |
|:--|:--|
| [`fusion_detector/`](fusion_detector/README.md) | the DUO detector for the 32x32 EDM models: the score, the deployed per-dataset configuration and the command-line arguments |
| [`selection/`](selection/README.md) | how the tap, timesteps and weight are chosen from ID data alone |
| [`highres/`](highres/README.md) | FFHQ-256, ImageNet-64 and ImageNet-1K |
| [`dit_flow/`](dit_flow) | U-ViT and OT-CFM |
| [`scripts/`](scripts) | checkpoint download and the reproduce scripts |
| [`third_party/`](third_party) | vendored EDM support code and guided-diffusion; see [`LICENSE`](LICENSE) |

## Citation

```bibtex
@inproceedings{javid2027duo,
  title     = {DUO: Dual Readouts of Diffusion Models for OOD Detection},
  author    = {Javid, Alireza and Shoushtari, Shirin and Gonz{\'a}lez-Prelcic, Nuria},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
