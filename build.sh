#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -ne 1 || ! -d "$1" ]]; then
    echo "Usage: ./build.sh SIMPACK_INSTALLATION" >&2
    exit 2
fi
installation=$(realpath "$1")
cd "$(dirname "$0")"
# CMake 3.20 predates CUDA_ARCHITECTURES=native.
arch=${CUDAARCHS:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1{s/\.//g;p;}')}
cmake --preset release -DSIMPACK_ROOT="$installation" -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build --preset release
