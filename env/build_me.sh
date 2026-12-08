#!/usr/bin/env bash
# Build MinkowskiEngine (branch cuda12-blackwell) into the active conda env.
#
#   conda activate rob498-me
#   bash env/build_me.sh               # local RTX PRO 6000 Blackwell (sm_120)
#   ARCH="8.0;8.6" bash env/build_me.sh    # e.g. Great Lakes A100/A40
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${CONDA_PREFIX:?activate the rob498-me env first}"

export CUDA_HOME="$CONDA_PREFIX"                # conda-forge cuda-nvcc 12.8
export TORCH_CUDA_ARCH_LIST="${ARCH:-12.0}"
export MAX_JOBS="${MAX_JOBS:-16}"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
# conda-forge puts CUDA headers/libs under targets/x86_64-linux
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:${CPATH:-}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:${LIBRARY_PATH:-}"

cd "$HERE/../third_party/MinkowskiEngine"   # clone at 02fc608 + env/minkowski_engine_sm120.patch (README)
rm -rf build
python setup.py install --force_cuda --blas=openblas \
  --blas_include_dirs="$CONDA_PREFIX/include" \
  --blas_library_dirs="$CONDA_PREFIX/lib"
