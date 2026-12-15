#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Install the comparison demo's extra packages into the pixi environment (Linux, CUDA). Run at the repo
# root, after env/setup.sh:
#   bash demos/compare/setup.sh
#
# The `default` environment already has everything heavy that SAM 3D Objects needs (torch, pytorch3d,
# kaolin, flash-attn, xformers, spconv, gsplat, utils3d, omegaconf, ...). This adds only the small
# gaps, as wheels with --no-deps so pip cannot replace torch:
#   hydra-core + antlr4  SAM3D's pipeline.yaml is instantiated with hydra
#   optree, astor        imported by sam3d_objects.model / .pipeline
#   loguru               imported by sam3d_objects.pipeline (the version SAM3D's requirements.txt pins)
#   pymeshfix, igraph    imported by sam3d_objects.pipeline, through its mesh post-processing (texttable
#                        is igraph's one dependency)
#   MoGe                 the depth model SAM3D's released pipeline estimates its pointmap with
# SAM 3D Objects itself is the third_party/sam-3d-objects submodule; the demo imports it from there.
set -euo pipefail

: "${PIXI_ENV:=default}"
cd "$(dirname "$0")/../.."  # the repo root

if [ ! -f third_party/sam-3d-objects/pyproject.toml ]; then
    echo "third_party/sam-3d-objects is empty: run 'git submodule update --init --recursive' first" >&2
    exit 1
fi

TORCH_BEFORE="$(pixi run -e "$PIXI_ENV" --as-is python -c 'import torch; print(torch.__version__)')"
pixi run -e "$PIXI_ENV" --as-is pip install --no-deps \
    "hydra-core==1.3.2" \
    "antlr4-python3-runtime==4.9.3" \
    "optree" \
    "astor" \
    "loguru==0.7.2" \
    "pymeshfix==0.18.1" \
    "igraph==1.0.0" \
    "texttable==1.7.0" \
    "MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"
TORCH_AFTER="$(pixi run -e "$PIXI_ENV" --as-is python -c 'import torch; print(torch.__version__)')"
if [ "$TORCH_BEFORE" != "$TORCH_AFTER" ]; then
    echo "error: torch changed $TORCH_BEFORE -> $TORCH_AFTER" >&2
    exit 1
fi
echo "Finished demos/compare/setup.sh. Next: bash demos/compare/download_checkpoints.sh"
