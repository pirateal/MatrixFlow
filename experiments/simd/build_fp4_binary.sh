#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

TARGET="${1:-test}"
SVE_OBJECT=""
if [[ "$(uname -m)" == "aarch64" ]]; then
  if [[ ! -f matrixflow_fp4_sve.o ]]; then
    cc -O3 -std=c11 -Wall -Wextra -Werror -march=armv8.2-a+sve \
      -Iexperiments/runner_probe \
      -c experiments/simd/matrixflow_fp4_sve.c -o matrixflow_fp4_sve.o
  fi
  SVE_OBJECT="matrixflow_fp4_sve.o"
fi

COMMON=(
  -O3 -std=c11 -Wall -Wextra -Werror
  -Iexperiments/runner_probe
  -Iexperiments/simd
  experiments/runner_probe/matrixflow_cpu_features.c
  experiments/simd/matrixflow_fp4_kernels.c
)
EXTRA=()
if [[ -n "$SVE_OBJECT" ]]; then EXTRA+=("$SVE_OBJECT"); fi

case "$TARGET" in
  test)
    cc "${COMMON[@]}" "${EXTRA[@]}" experiments/simd/test_fp4_kernels.c -o test_fp4_kernels
    exec ./test_fp4_kernels
    ;;
  base16-bench)
    cc "${COMMON[@]}" "${EXTRA[@]}" experiments/simd/bench_fp4_kernels.c -o bench_fp4_kernels
    exec ./bench_fp4_kernels --target-bytes 33554432 --repeats 3
    ;;
  lane-bench)
    cc "${COMMON[@]}" "${EXTRA[@]}" experiments/simd/bench_fp4_lanes.c -o bench_fp4_lanes
    exec ./bench_fp4_lanes --target-bytes 33554432 --repeats 3
    ;;
  native-bench)
    cc "${COMMON[@]}" "${EXTRA[@]}" experiments/three_architecture/native_benchmark.c -o native_benchmark
    exec ./native_benchmark --iterations 1000000 --repeats 3
    ;;
  *)
    echo "usage: $0 {test|base16-bench|lane-bench}" >&2
    exit 2
    ;;
esac
