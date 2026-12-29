#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ES=third_party/eigenscore
run() { python -m fusion_detector.run_edm --eigenscore_root "$ES" --M 32 --K 3 "$@"; }

echo "### CIFAR-10 (ID) vs LSUN, iSUN, Texture, TinyImageNet"
run --model models/cifar10-32x32.pkl --id_dir data/eigenscore_exact/cifar10-32 \
    --ood_dirs data/extra_ood/lsun-32 data/extra_ood/isun-32 data/extra_ood/texture-32 data/tinyimagenet-32 \
    --jac_units dec.16x16_block1:10 dec.16x16_block1:25 dec.16x16_block1:50 \
    --gamma 0.206

echo "### CIFAR-100 (ID) vs LSUN, iSUN, Texture, TinyImageNet"
run --model models/cifar100-32x32.pkl --id_dir data/eigenscore_exact/cifar100-32 \
    --ood_dirs data/extra_ood/lsun-32 data/extra_ood/isun-32 data/extra_ood/texture-32 data/tinyimagenet-32 \
    --jac_units dec.16x16_block4:10 dec.16x16_block4:25 dec.16x16_block4:50 \
    --gamma 0.318
