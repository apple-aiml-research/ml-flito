#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Start one node of a multi-node training run. Run it on EVERY node, with the same config:
#   NODE_RANK=<0 .. N-1> MASTER_ADDR=<address of node 0> [MASTER_PORT=29001] \
#       bash scripts/launch/multinode.sh <config.yaml>
# `num_nodes` in the config must be N. Lightning then starts one process per GPU on each node
# (see `lito.script_utils.pl_utils.get_environment_info`).
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "usage: NODE_RANK=<i> MASTER_ADDR=<host> bash $0 <config.yaml>" >&2
    exit 2
fi
CONFIG="$1"
: "${NODE_RANK:?set NODE_RANK to the index of this node (0 .. num_nodes - 1)}"
: "${MASTER_ADDR:?set MASTER_ADDR to the address of node 0}"
export NODE_RANK MASTER_ADDR
export MASTER_PORT="${MASTER_PORT:-29001}"

cd "$(dirname "$0")/../.."  # the repo root
pixi run python scripts/train.py --config "$CONFIG"
