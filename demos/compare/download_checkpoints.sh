#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Download the comparison demo's baseline releases from the Hugging Face Hub into artifacts/compare/,
# where the demo looks for them by default. Run at the repo root:
#   bash demos/compare/download_checkpoints.sh            # all three
#   bash demos/compare/download_checkpoints.sh sam3d mdt  # some
#
#   sam3d    facebook/sam-3d-objects        -> artifacts/compare/sam-3d-objects/checkpoints
#            GATED: request access on https://huggingface.co/facebook/sam-3d-objects, then log in
#            (`pixi run hf auth login`, or export HF_TOKEN)
#   trellis  microsoft/TRELLIS-image-large  -> artifacts/compare/TRELLIS-image-large   (also MDT-dist's base)
#   mdt      Zanwei/mdt-dist                -> artifacts/compare/mdt-dist
set -euo pipefail

cd "$(dirname "$0")/../.."  # the repo root
ROOT="artifacts/compare"
mkdir -p "$ROOT"
WHAT=("$@")
if [ ${#WHAT[@]} -eq 0 ]; then
    WHAT=(sam3d trellis mdt)
fi

hf_download() {
    pixi run --as-is hf download "$@"
}

for what in "${WHAT[@]}"; do
    case "$what" in
        sam3d)
            # The repo keeps the release under checkpoints/ (pipeline.yaml and the weights it names).
            hf_download facebook/sam-3d-objects --include "checkpoints/*" --local-dir "$ROOT/sam-3d-objects"
            test -f "$ROOT/sam-3d-objects/checkpoints/pipeline.yaml"
            ;;
        trellis)
            hf_download microsoft/TRELLIS-image-large --local-dir "$ROOT/TRELLIS-image-large"
            test -f "$ROOT/TRELLIS-image-large/pipeline.json"
            ;;
        mdt)
            hf_download Zanwei/mdt-dist --local-dir "$ROOT/mdt-dist"
            test -f "$ROOT/mdt-dist/pipeline.json"
            ;;
        *)
            echo "unknown release '$what' (choose from: sam3d trellis mdt)" >&2
            exit 2
            ;;
    esac
    echo "$what: OK"
done
