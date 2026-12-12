#!/bin/sh
# Builds bin/p5000-bench. Run inside nvdriver-build:pve6172 (Debian trixie, gcc 14) with the
# kit mounted. PTXAS points at a CUDA 12.x ptxas (12.9 still targets sm_61; 13.x does not).
# Also builds and runs the host self-test (no GPU needed); a self-test failure stops the build.
set -eu
cd "$(dirname "$0")"
PTXAS=${PTXAS:-ptxas}
mkdir -p ../bin gen
python3 gen_ptx.py gen/kernels.ptx gen/pattern_vectors.h
"$PTXAS" --gpu-name sm_61 -O3 -v gen/kernels.ptx -o gen/kernels.sm61.cubin
python3 embed.py kernels_cubin gen/kernels.sm61.cubin gen/kernels_cubin.h
python3 embed.py kernels_ptx gen/kernels.ptx gen/kernels_ptx.h text
gcc -std=gnu11 -O2 -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-variable -ffp-contract=off -Igen -DP5000_BENCH_SELFTEST \
    p5000-bench.c -o gen/p5000-bench-selftest -lm
./gen/p5000-bench-selftest
gcc -std=gnu11 -O2 -Wall -Wextra -Werror -ffp-contract=off -Igen p5000-bench.c -o ../bin/p5000-bench -ldl -lm
strip ../bin/p5000-bench
ls -l ../bin/p5000-bench gen/kernels.sm61.cubin
