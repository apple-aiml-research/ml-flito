#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Print the default number of parallel compile jobs (MAX_JOBS) for the CUDA extension builds: 80% of the available
# memory at 16 GB per job (a conservative bound for one nvcc job; the builds set NVCC_THREADS=1), at most the CPUs this
# process may run on, at least 1 (e.g. 51 jobs with 1 TB available). In a container whose memory limit (cgroup) is
# below the machine's available memory, which is what /proc/meminfo shows, the limit's headroom counts instead.
set -euo pipefail

[ -r /proc/meminfo ] || { echo 8; exit 0; }  # not Linux
avail=$(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) * 1024 ))  # bytes
for dir in /sys/fs/cgroup /sys/fs/cgroup/memory; do  # cgroup v2, then v1
    limit_file="$dir/memory.max" used_file="$dir/memory.current"
    [ -r "$limit_file" ] || { limit_file="$dir/memory.limit_in_bytes" used_file="$dir/memory.usage_in_bytes"; }
    if [ -r "$limit_file" ] && [ -r "$used_file" ]; then
        limit=$(cat "$limit_file")
        if [ "$limit" != "max" ] && [ $(( limit - $(cat "$used_file") )) -lt "$avail" ]; then
            avail=$(( limit - $(cat "$used_file") ))
        fi
        break
    fi
done
jobs=$(( avail / (20 * 1024 ** 3) ))  # 0.8 * avail / 16 GB
cpus=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)  # affinity mask's CPUs; nproc caps at OMP_NUM_THREADS
[ "$jobs" -le "$cpus" ] || jobs=$cpus
[ "$jobs" -ge 1 ] || jobs=1
echo "$jobs"
