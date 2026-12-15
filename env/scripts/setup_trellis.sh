#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Build the CUDA extension TRELLIS uses: kaolin (FlexiCubes).
# Not TRELLIS's vox2seq: upstream deleted it as unused (microsoft/TRELLIS e74d605). Only the serialized
# sparse-attention modes import it, lazily, and no model here (LiTo, TRELLIS, MDT-dist, SAM 3D) uses them.
# Not diffoctreerast or mip-splatting's diff-gaussian-rasterization either: only the TRELLIS and SAM 3D
# renderers need them, for training, preview videos and GLB texture baking, none of which runs here
# (gaussians are rendered with gsplat), and neither package needs them to import.
# Run through `pixi run post-install` (needs the environment's CUDA toolkit and torch).
set -euo pipefail

# Parallel compile jobs for the extensions built below: by default 80% of the available memory at 16 GB per job, at
# most the number of CPUs (max_jobs.sh); override with MAX_JOBS=<n> bash env/setup.sh
export MAX_JOBS="${MAX_JOBS:-$(bash "$(dirname "$0")/max_jobs.sh")}"
echo "Compiling with MAX_JOBS=$MAX_JOBS"

CUR_DIR="$(dirname -- "$(readlink -f -- "$0")")"
REPO_ROOT="$(dirname -- "$(dirname -- "$CUR_DIR")")"

# Where the extension sources are cloned and built. kaolin is installed in develop mode, so this
# directory has to stay around.
PKG_INSTALL_DIR="${PKG_INSTALL_DIR:-${REPO_ROOT}/.pixi/pkg_install}"
mkdir -p "${PKG_INSTALL_DIR}"

# kaolin, pinned for reproducibility
cd "${PKG_INSTALL_DIR}"
rm -rf kaolin
git clone --recursive https://github.com/NVIDIAGameWorks/kaolin
cd kaolin
git checkout 3915474ca2af92a569f6180c6a42efd92b17de26
pip install -r tools/build_requirements.txt -r tools/viz_requirements.txt -r tools/requirements.txt
IGNORE_TORCH_VER=1 python setup.py develop

cd "${REPO_ROOT}"
