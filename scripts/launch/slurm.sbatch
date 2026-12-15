#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Multi-node training on SLURM: one task per node, and Lightning starts one process per GPU. Submit
# from the repo root, with `num_nodes` in the config equal to --nodes:
#   sbatch --nodes=8 scripts/launch/slurm.sbatch configs/flito/flito_4step_mfinit.yaml
#SBATCH --job-name=flito
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
set -euo pipefail

CONFIG="$1"
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="${MASTER_PORT:-29001}"

# SLURM_NODEID is this node's index in the allocation, so the first host (MASTER_ADDR) is node 0.
srun --kill-on-bad-exit=1 bash -c "NODE_RANK=\$SLURM_NODEID pixi run python scripts/train.py --config $CONFIG"
