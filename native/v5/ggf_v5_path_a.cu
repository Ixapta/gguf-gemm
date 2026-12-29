// Path A: fp16 or bf16 GEMM with fp32 accumulation and no workspace.
#include "ggf_v5_common.cuh"

namespace ggf_v5 {

template <int Type>
__global__ void __launch_bounds__(256, 1)
gemm_pathA_256x128_v5(i64 M, i64 N, i64 K, int group_m, const u8* __restrict__ W, const u8* __restrict__ W_end,
					  const __half* __restrict__ X, __half* __restrict__ Y) {
	gemm_tile<Type, false>(M, N, K, group_m, W, W_end, (const u8*)X, Y, nullptr, nullptr);
}

template <int Type>
__global__ void __launch_bounds__(256, 1)
gemm_bf16A_256x128_v5(i64 M, i64 N, i64 K, int group_m, const u8* __restrict__ W, const u8* __restrict__ W_end,
					  const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y) {
	gemm_tile<Type, false, __nv_bfloat16>(M, N, K, group_m, W, W_end, (const u8*)X, Y, nullptr, nullptr);
}

template <int Type, class IoT>
void launch_path_a_typed(JobT<IoT> j, cudaStream_t st) {
	constexpr auto kernel = [] {
		if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return gemm_bf16A_256x128_v5<Type>;
		else return gemm_pathA_256x128_v5<Type>;
	}();
	unsigned tiles = prepare_tiles<Type, kernel>(j, 2);
	const u8* W_end = superblock<Type>(j.W, j.K, j.N, 0);
	kernel<<<tiles, 256, SMEM_BYTES<Type>, st>>>(j.M, j.N, j.K, j.group_m, j.W, W_end, j.X, j.Y);
}

int launch_path_a(int type, const Job& j, cudaStream_t st) {
	GGF_BY_TYPE(type, launch_path_a_typed, __half)(j, st);
	return cuda_status();
}

int launch_path_a_bf16(int type, const JobBf16& j, cudaStream_t st) {
	GGF_BY_TYPE(type, launch_path_a_typed, __nv_bfloat16)(j, st);
	return cuda_status();
}

}
