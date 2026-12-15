#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Optional, macOS on Apple silicon: Metal FlexGEMM (github.com/pedronaugusto/mtlgemm, MIT; a fork of
# github.com/JeffreyXiang/FlexGEMM that adds a Metal backend), installed as this environment's `flex_gemm` package.
# The demo's SDF mesh then runs the sparse convolutions of its mesh decoder with it instead of PyTorch
# (`--sdf_mesh_conv_backend auto`): that step takes about 1 s instead of 3-4 s per mesh on an M5 Max, with about
# 2 GB less GPU memory. Linux needs nothing: there the mesh decoder runs on spconv.
#
# Pinned to a tested commit. With PyTorch < 2.11 (this environment pins 2.9.1), env/patches/mtlgemm_torch29.patch
# makes it build (2 lines). Needs Xcode's Metal Toolchain, once per Mac (about 700 MB):
#   xcodebuild -downloadComponent MetalToolchain
#
# Usage: pixi run setup_mtlgemm   (or bash env/scripts/setup_mtlgemm.sh in the activated environment)

set -euo pipefail

MTLGEMM_SHA="c2e5d3fa15152bc4aef65773cab1ded5a1855d38"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PATCH="$REPO_ROOT/env/patches/mtlgemm_torch29.patch"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "mtlgemm is for macOS on Apple silicon; nothing to do here (on Linux the mesh decoder runs on spconv)."
    exit 0
fi

echo "Checking installation for 'flex_gemm' (Metal FlexGEMM)..."
if python -c "import flex_gemm, flex_gemm.ops.spconv; assert flex_gemm.__file__" &> /dev/null; then
    echo "✅ flex_gemm is already installed. Skipping."
    exit 0
fi

if ! xcrun -sdk macosx metal -v &> /dev/null; then
    echo "❌ Xcode's Metal Toolchain is missing, so Metal FlexGEMM cannot be built. Install it once with"
    echo "     xcodebuild -downloadComponent MetalToolchain"
    echo "   then run: pixi run setup_mtlgemm"
    echo "   Without it the demo runs the mesh decoder's sparse convolutions with PyTorch."
    exit 1
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
echo "Downloading mtlgemm@${MTLGEMM_SHA:0:7}..."
curl -fsSL "https://github.com/pedronaugusto/mtlgemm/archive/${MTLGEMM_SHA}.tar.gz" -o "$WORK/mtlgemm.tar.gz"
tar -xzf "$WORK/mtlgemm.tar.gz" -C "$WORK"
SRC="$WORK/mtlgemm-${MTLGEMM_SHA}"

if python -c "import sys, torch; sys.exit(0 if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) < (2, 11) else 1)"; then
    echo "PyTorch < 2.11: applying $(basename "$PATCH")"
    (cd "$SRC" && patch -p1 < "$PATCH")
fi

echo "Building mtlgemm (about 2 minutes)..."
MACOSX_DEPLOYMENT_TARGET=14.0 pip install --no-build-isolation --no-deps "$SRC"

python -c "import torch, flex_gemm, flex_gemm.ops.spconv; print('flex_gemm', flex_gemm.__file__, 'torch', torch.__version__)"
echo "✅ mtlgemm installation complete. The demo's SDF mesh now uses it (\"FlexGEMM convs\" in its start-up log)."
