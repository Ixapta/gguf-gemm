#!/usr/bin/env bash
# Env: NVCC, ARCH, OUT_DIR, MODE, OPT_LEVEL. Arguments go to nvcc.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc} arch=${ARCH:-sm_86} out=${OUT_DIR:-$root/build} mode=${MODE:-shared} opt_level=${OPT_LEVEL:-3}
die() { echo "build_v5.sh: $1" >&2; exit 64; }

case $arch in sm_86 | sm_89 | sm_90 | sm_120) ;; *) die "unsupported ARCH $arch" ;; esac
case $opt_level in [0-3]) ;; *) die "OPT_LEVEL must be 0..3" ;; esac
case $mode in cubin) emit=--cubin ;; shared) emit=-c ;; *) die "MODE must be cubin or shared" ;; esac
case "$* ${NVCC_PREPEND_FLAGS:-} ${NVCC_APPEND_FLAGS:-}" in *fast* | *ftz* | *prec-*) die "fast-math is forbidden" ;; esac

audit="--verbose,--opt-level=${opt_level},--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error"
pids=()
for unit in ggf_v5_path_a ggf_v5_path_b; do
	mkdir -p -- "$out/$unit"
	"$nvcc" "$emit" "-O${opt_level}" -std=c++20 -Xcompiler -fPIC "-arch=$arch" --keep "--keep-dir=$out/$unit" \
		"--ptxas-options=$audit" "$@" "$root/$unit.cu" -o "$out/$unit.${mode/shared/o}" &
	pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[ "$status" = 0 ] || exit 1
[ "$mode" = cubin ] || "$nvcc" -shared "$out"/ggf_v5_path_{a,b}.o -o "$out/libggf_v5.so"
