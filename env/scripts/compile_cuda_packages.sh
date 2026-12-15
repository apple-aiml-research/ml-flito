#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Build the CUDA packages that must be compiled against the environment's torch (glibc 2.39, torch 2.9.1 + CUDA 12.8).
# Run through `pixi run post-install`.
set -euo pipefail

# Parallel compile jobs for the extensions built below: by default 80% of the available memory at 16 GB per job, at
# most the number of CPUs (max_jobs.sh); override with MAX_JOBS=<n> bash env/setup.sh. One nvcc thread per job: flash-attn's
# default of 4 would need 4x the CPUs and memory per job.
export MAX_JOBS="${MAX_JOBS:-$(bash "$(dirname "$0")/max_jobs.sh")}"
export NVCC_THREADS="${NVCC_THREADS:-1}"
echo "Compiling with MAX_JOBS=$MAX_JOBS, NVCC_THREADS=$NVCC_THREADS"

# Each package below is pinned to what a clean install built (2026-12-05, B200, Ubuntu 24.04), with which the demo
# was verified.

# xformers (might need to compile from source if want to use on B200)
pip install xformers==v0.0.33.post2 --no-build-isolation

# flash attention (-v: its long compile shows its progress)
pip install flash-attn==2.8.3.post2 --no-build-isolation -v

# pytorch3d (0.7.9)
pip install "git+https://github.com/facebookresearch/pytorch3d.git@590f1630a5c83e053d7f34af2b2c0b4cb3794282" --no-build-isolation

# open3d (you might need to follow https://www.open3d.org/docs/latest/tutorial/Advanced/headless_rendering.html
# if you have a headless machine)
pip install open3d==0.20.0 --no-build-isolation

# gsplat: only training renders with it (plibs.gs_utils.render_3dgs_gsplat), so the demo-only `infer` environment skips
# it, the longest build here (about 2 hours on a B200 node)
if [ "${PIXI_ENVIRONMENT_NAME:-}" = "infer" ]; then
    echo "Skipping gsplat in the infer environment: the demo does not use it"
else
    pip install "git+https://github.com/nerfstudio-project/gsplat.git@512d366b67073d77ca099ede742683c165dfc23b" --no-build-isolation
fi

# fused_ssim
pip install "git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38" --no-build-isolation

# torchsparse
# apt install -y libsparsehash-dev  # potentially needed for compiling torchsparse
pip install "git+https://github.com/mit-han-lab/torchsparse.git@385f5ce8718fcae93540511b7f5832f4e71fd835" --no-build-isolation
