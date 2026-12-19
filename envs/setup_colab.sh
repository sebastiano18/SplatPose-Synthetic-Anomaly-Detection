#!/usr/bin/env bash
# Prepares a fresh GPU runtime (Colab or WSL2, PyTorch with CUDA already installed):
# Python packages, submodules and the two CUDA extensions.
#     bash envs/setup_colab.sh
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -q kornia plyfile yacs einops easydict pyyaml
git submodule update --init --recursive

# Recent compilers no longer include these headers indirectly (fix found by Federico, docs/STATUS_A.md).
header=submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
for inc in cstdint cstddef; do
    grep -q "#include <$inc>" "$header" || sed -i "s/#include <iostream>/#include <iostream>\n#include <$inc>/" "$header"
done

bash scripts/apply_simple_knn_patch.sh

# setup.py imports torch, so the build must see the installed one
pip install -q --no-build-isolation ./submodules/simple-knn ./submodules/diff-gaussian-rasterization

python - <<'PY'
import torch
from simple_knn._C import distCUDA2
from diff_gaussian_rasterization import GaussianRasterizer
assert torch.isfinite(distCUDA2(torch.rand(32, 3, device="cuda"))).all()
print("environment ready:", torch.__version__, torch.cuda.get_device_name())
PY
