#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python highres/extract_jac_ffhq_aligned.py
python highres/recon_hires.py
python highres/reproduce_ffhq.py
