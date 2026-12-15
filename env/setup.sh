#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Set up the environment on Linux (CUDA). Run at the repo root:
#   bash env/setup.sh                 # the `default` environment (training + demo)
#   PIXI_ENV=infer bash env/setup.sh  # the demo only
#
# Installs pixi 0.82.0 if needed, the system libraries headless Open3D and Blender need (apt, when run as
# root or with sudo), then the pixi environment and the CUDA extensions (`pixi run post-install`).
set -euo pipefail

# Loading many images at once needs a high open-file limit; fine to fail where it cannot be raised.
ulimit -n 262140 2>/dev/null || echo "note: could not raise the open-file limit (ulimit -n)"

# pixi, at the version pixi.lock was written with (into ~/.pixi/bin, unless that version is already on PATH)
PIXI_VERSION=0.82.0
if ! command -v pixi > /dev/null 2>&1 || [ "$(pixi --version)" != "pixi $PIXI_VERSION" ]; then
    curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION="v$PIXI_VERSION" bash
    export PATH="$HOME/.pixi/bin:$PATH"
fi
echo "using $(pixi --version)"

# system libraries: headless Open3D (OSMesa / Xvfb) and Blender (data rendering)
APT_PACKAGES=(
    libosmesa6-dev xvfb
    libx11-6 libxi6 libxrender1 libxrandr2 libxfixes3 libxkbcommon0 libsm6 libglu1-mesa
    libxxf86vm1 libxcb1 libxcb-xinerama0 libfontconfig1 libxshmfence1 libwayland-client0
    libwayland-cursor0 libwayland-egl1 libpulse0 libsndfile1
)
if command -v apt-get > /dev/null 2>&1; then
    if [ "$(id -u)" -eq 0 ]; then
        apt-get update && apt-get install -y "${APT_PACKAGES[@]}"
    elif command -v sudo > /dev/null 2>&1; then
        sudo apt-get update && sudo apt-get install -y "${APT_PACKAGES[@]}"
    else
        echo "note: install these system packages yourself: ${APT_PACKAGES[*]}"
    fi
else
    echo "note: not a Debian/Ubuntu system; install the equivalents of: ${APT_PACKAGES[*]}"
fi

# the pixi environment, then the CUDA extensions that must be compiled against it
: "${PIXI_ENV:=default}"
export PIXI_ENV
echo "using pixi environment $PIXI_ENV"
pixi install -e "$PIXI_ENV" --locked
pixi run --as-is -e "$PIXI_ENV" post-install

echo "Finished env/setup.sh. Activate the environment with: pixi shell -e $PIXI_ENV"
