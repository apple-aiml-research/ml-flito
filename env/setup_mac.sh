#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Set up the environment on macOS (Apple Silicon). Run at the repo root:
#   bash env/setup_mac.sh                 # the `default` environment
#   PIXI_ENV=infer bash env/setup_mac.sh  # the demo only
set -euo pipefail

# pixi, at the version pixi.lock was written with (into ~/.pixi/bin, unless that version is already on PATH)
PIXI_VERSION=0.82.0
if ! command -v pixi > /dev/null 2>&1 || [ "$(pixi --version)" != "pixi $PIXI_VERSION" ]; then
    curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION="v$PIXI_VERSION" bash
    export PATH="$HOME/.pixi/bin:$PATH"
fi
echo "using $(pixi --version)"

: "${PIXI_ENV:=default}"
export PIXI_ENV
echo "using pixi environment $PIXI_ENV"
pixi install -e "$PIXI_ENV" --locked
pixi run --as-is -e "$PIXI_ENV" post-install

echo "Finished env/setup_mac.sh. Activate the environment with: pixi shell -e $PIXI_ENV"
