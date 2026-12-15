#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Optional: what the demo's "PBR mesh" (--enable_pbr_mesh) needs beyond the environment. PBR mesh is work in progress.
# Specifically, at regions with complex geometry it usually produces triangle soups.
#   - Linux: FlexGEMM (github.com/JeffreyXiang/FlexGEMM, MIT), the sparse convolutions of TRELLIS.2's decoders, built
#     against this environment's torch with its CUDA toolkit; pinned to a tested commit.
#   - Both: fast-simplification (github.com/pyvista/fast-simplification, MIT), the quadric decimation behind the page's
#     "Simplify" (without it open3d's runs, 10-30x slower).
#   - macOS: TRELLIS.2's decoders run on MLX, or on Metal FlexGEMM (about 2x faster) after `pixi run setup_mtlgemm`.
# A pip install into the environment, as the other optional tasks: nothing is relocked.
#
# Usage: pixi run setup_pbr_mesh   (or bash env/scripts/setup_pbr_mesh.sh in the activated environment)

set -euo pipefail

FLEXGEMM_SHA="6dd94a859c26ee8246888502eada3dd8ad85532e"
FAST_SIMPLIFICATION_VERSION="0.2.0"

echo "Checking installation for 'fast_simplification'..."
if python -c "import fast_simplification" &> /dev/null; then
    echo "✅ fast_simplification is already installed. Skipping."
else
    pip install "fast-simplification==${FAST_SIMPLIFICATION_VERSION}"
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
    if python -c "import flex_gemm" &> /dev/null; then
        echo "✅ flex_gemm (Metal FlexGEMM) is installed: the PBR mesh runs TRELLIS.2's decoders with it."
    else
        echo "TRELLIS.2's decoders will run on MLX. For Metal FlexGEMM (about 2x faster): pixi run setup_mtlgemm"
    fi
    echo "✅ PBR mesh setup complete. Start the demo with --enable_pbr_mesh."
    exit 0
fi

echo "Checking installation for 'flex_gemm' (FlexGEMM)..."
if python -c "import flex_gemm, flex_gemm.ops.spconv, flex_gemm.ops.grid_sample" &> /dev/null; then
    echo "✅ flex_gemm is already installed. Skipping."
else
    command -v nvcc > /dev/null || { echo "❌ nvcc not found: run this inside the environment (pixi run setup_pbr_mesh)"; exit 1; }
    # parallel compile jobs: by default 80% of the available memory at 16 GB per job, at most the CPUs
    export MAX_JOBS="${MAX_JOBS:-$(bash "$(dirname "$0")/max_jobs.sh")}"
    echo "Building FlexGEMM@${FLEXGEMM_SHA:0:7} for TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-unset}," \
        "MAX_JOBS=$MAX_JOBS (a few minutes)..."
    pip install --no-build-isolation --no-deps \
        "git+https://github.com/JeffreyXiang/FlexGEMM.git@${FLEXGEMM_SHA}"
fi

python -c "import torch, flex_gemm, flex_gemm.ops.spconv, flex_gemm.ops.grid_sample; print('flex_gemm', flex_gemm.__file__, 'torch', torch.__version__)"
echo "✅ PBR mesh setup complete. Start the demo with --enable_pbr_mesh."
