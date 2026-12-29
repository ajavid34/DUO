#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ES=third_party/eigenscore
D=data/eigenscore_exact
run() { python -m fusion_detector.run_edm --eigenscore_root "$ES" --M 32 --K 3 "$@"; }

echo "### CIFAR-10 (ID) vs CIFAR-100, SVHN, CelebA"
run --model models/cifar10-32x32.pkl --id_dir "$D/cifar10-32" \
    --ood_dirs "$D/cifar100-32" "$D/svhn-32" "$D/celeba-32" \
    --jac_units dec.16x16_block1:10 dec.16x16_block1:25 dec.16x16_block1:50 \
    --gamma 0.206

echo "### CIFAR-100 (ID) vs CIFAR-10, CelebA, SVHN"
run --model models/cifar100-32x32.pkl --id_dir "$D/cifar100-32" \
    --ood_dirs "$D/cifar10-32" "$D/celeba-32" "$D/svhn-32" \
    --jac_units dec.16x16_block4:10 dec.16x16_block4:25 dec.16x16_block4:50 \
    --gamma 0.318

echo "### SVHN (ID) vs CIFAR-10, CIFAR-100, CelebA"
run --model models/svhn-32x32.pkl --id_dir "$D/svhn-32" \
    --ood_dirs "$D/cifar10-32" "$D/cifar100-32" "$D/celeba-32" \
    --jac_units dec.8x8_block1:10 dec.8x8_block1:25 dec.8x8_block1:50 \
    --gamma 0.438

echo "### CelebA (ID) vs CIFAR-10, CIFAR-100, SVHN"
run --model models/CelebA-32x32.pkl --id_dir "$D/celeba-32" \
    --ood_dirs "$D/cifar10-32" "$D/cifar100-32" "$D/svhn-32" \
    --jac_units dec.8x8_block1:25 dec.8x8_block1:50 dec.8x8_block1:100 \
    --gamma 0.507
