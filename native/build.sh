#!/bin/sh
# Usage: build.sh OUTPUT_DIR TARGET...   with TARGET one of host, sanitize, sm_86, sm_89, sm_120.
# Writes only to OUTPUT_DIR, compiler temporaries included. CXX and NVCC select the compilers.
set -eu

[ "$#" -ge 2 ] || { echo "usage: build.sh OUTPUT_DIR TARGET..." >&2; exit 64; }
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
case "$1/" in "$root"/*) echo "output directory is inside the source tree" >&2; exit 64 ;; esac
mkdir -p "$1"
out=$(CDPATH='' cd -- "$1" && pwd)
shift
export TMPDIR="$out"

opt_level=3
opt="-O$((opt_level))"
common="-std=c++20 -I$root/include -fPIC -fvisibility=hidden -ffp-contract=off"
strict="-Wall -Wextra -Wpedantic -Wshadow -Werror"
host_sources="$root/src/ggf_abi.cpp $root/src/ggf_host_ref.cpp"

# The unquoted variables split into words on purpose.
for target in "$@"; do
	case "$target" in
		host)
			"${CXX:-g++}" "$opt" $common $strict -fno-exceptions -fno-rtti $host_sources \
				-shared -Wl,-z,noexecstack -Wl,-z,defs -o "$out/libggf_host.so" ;;
		sanitize)
			"${CXX:-g++}" "$opt" -g $common $strict -fsanitize=address,undefined -fno-sanitize-recover=all \
				-fno-omit-frame-pointer $host_sources "$root/tests/ggf_abi_test.cpp" -o "$out/ggf_abi_test" ;;
		sm_86 | sm_89 | sm_120)
			"${NVCC:-nvcc}" "$opt" -std=c++20 "-arch=$target" "-DGGF_SM=${target#sm_}" "-I$root/include" \
				-Werror all-warnings -Xcompiler -fPIC,-fvisibility=hidden,-Wall,-Werror -Xptxas -v \
				"$root/cuda/ggf_gemm_fp16acc.cu" "$root/cuda/ggf_gemm_w4a8.cu" "$root/src/ggf_abi.cpp" \
				-shared -Xlinker -z,noexecstack -Xlinker --exclude-libs,ALL -o "$out/libggf_cuda_$target.so" ;;
		*) echo "unknown target $target" >&2; exit 64 ;;
	esac
done
