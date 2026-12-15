#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Exit on error
set -e

echo "Checking installation for 'spz'..."

# 1. Check if already installed
if python -c "import spz" &> /dev/null; then
    echo "✅ spz is already installed. Skipping."
    exit 0
fi

# 2. Detect OS and Architecture
OS="$(uname -s)"
ARCH="$(uname -m)"

# 3. Installation Logic
# spz 1.1.0, pinned to a tested commit
SPZ_URL="git+https://github.com/nianticlabs/spz.git@affd0ecea7fbb4c265ee119475af7ee5b2997482"
if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
    echo "🍎 Detected MacOS (Apple Silicon). Installing spz with custom compilation flags..."

    # Flags required to force proper ARM64 compilation on Mac
    export ARCHFLAGS="-arch arm64"
    export CMAKE_ARGS="-DCMAKE_OSX_ARCHITECTURES=arm64"

    # A git URL is always compiled from source; its build tools (CMake, ...) come as wheels. (`--no-binary=:all:`
    # would compile those too: CMake itself, on a Mac without a cmake of its own.)
    pip install "$SPZ_URL"

else
    echo "🐧 Detected Linux (or Intel Mac). Installing spz normally..."

    # Standard installation for Linux/Intel
    pip install "$SPZ_URL"
fi

echo "✅ spz installation complete."