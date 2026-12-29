// Path B: int8 GEMM over L2-sized bands of X, plus an fp32 outlier residual.
#include "ggf_v5_common.cuh"

namespace ggf_v5 {

// Bounds max|w| of each row from block headers alone.
template <int Type>
__global__ void compute_weight_row_scales(Job j) {
	i64 n = i64(blockIdx.x) * 256 + threadIdx.x;
	if (n >= j.N) return;
	float peak = 0;
	for (i64 k = 0; k < j.K; k += 256) {
		const u8* sb = superblock<Type>(j.W, j.K, n, k);
		if constexpr (Type == TYPE_Q4_K) {
			float d = load_half(sb), dmin = load_half(sb + 2);
#pragma unroll
			for (int sub = 0; sub < 8; ++sub) {
				int sc, mn;
				q4k_sub_sc_mn(sb + 4, sub, sc, mn);
				float mn_v = dmin * float(mn);
				peak = fmaxf(peak, fmaxf(fabsf(mn_v), fabsf(d * float(sc) * 15.0f - mn_v)));
			}
		} else if constexpr (Type == TYPE_Q6_K) {
			int max_abs_sc = 0;
#pragma unroll
			for (int i = 0; i < 16; ++i) max_abs_sc = max(max_abs_sc, abs(int(int8_t(sb[192 + i]))));
			peak = fmaxf(peak, fabsf(load_half(sb + 208)) * float(max_abs_sc) * 32.0f);
		} else {
#pragma unroll
			for (int b = 0; b < 8; ++b) peak = fmaxf(peak, fabsf(load_half(sb + b * 34)) * 128.0f);
		}
	}
	j.scales_n[n] = peak * (1.0f / 127.0f);
}

// Channel RMS and peak over at most 256 strided tokens.
template <class IoT>
__global__ void compute_channel_rms_kernel(JobT<IoT> j) {
	i64 k = i64(blockIdx.x) * 256 + threadIdx.x, stride = (j.M + 255) / 256;
	float sum = 0, peak = 0;
	int count = 0;
	for (i64 m = 0; m < j.M; m += stride, ++count) {
		float v = to_float(j.X[m * j.K + k]);
		sum = fmaf(v, v, sum);
		peak = fmaxf(peak, fabsf(v));
	}
	j.col_rms[k] = sqrtf(sum / float(count));
	j.col_max[k] = peak;
}

GGF_DEV float mean_rms_below(const Job& j, float2* shared, float limit) {
	int tid = threadIdx.x;
	float2 sum = {0, 0};
	for (i64 k = tid; k < j.K; k += 256)
		if (j.col_rms[k] <= limit) sum = {sum.x + j.col_rms[k], sum.y + 1.0f};
	__syncthreads();
	shared[tid] = sum;
	for (int s = 128; s > 0; s >>= 1) {
		__syncthreads();
		if (tid < s) shared[tid] = {shared[tid].x + shared[tid + s].x, shared[tid].y + shared[tid + s].y};
	}
	__syncthreads();
	sum = shared[0];
	return sum.y > 0.0f ? sum.x / sum.y : 0;
}

// The bulk RMS skips channels above 2.5x the mean.
__global__ void select_outlier_channels_kernel(Job j) {
	__shared__ float2 shared[256];
	float bulk = mean_rms_below(j, shared, 2.5f * mean_rms_below(j, shared, INFINITY));
	if (threadIdx.x == 0) *j.outlier_count = 0;
	__syncthreads();
	for (i64 k = threadIdx.x; k < j.K; k += 256) {
		bool outlier = bulk > 0.0f && (j.col_rms[k] > 3.5f * bulk || j.col_max[k] > 9.0f * bulk);
		j.keep[k] = outlier ? 0 : 0xFFFF;
		if (!outlier) continue;
		int slot = atomicAdd(j.outlier_count, 1);
		if (slot < MAX_OUTLIERS) j.outlier_cols[slot] = int(k);
	}
}

// One block per token. UseMask zeroes the outlier channels.
template <bool UseMask, class IoT>
__global__ void quantize_x_band_v5(JobT<IoT> j) {
	__shared__ float warp_peaks[8], s_inv;
	i64 m = blockIdx.x;
	int tid = threadIdx.x;
	auto read = [&](i64 i) {
		uint4 v = load<uint4>(j.X + m * j.K + i * 8);
		if constexpr (UseMask) {
			uint4 keep = load<uint4>(j.keep + i * 8);
			v = {v.x & keep.x, v.y & keep.y, v.z & keep.z, v.w & keep.w};
		}
		return v;
	};
	using Pair = IoPair<IoT>;
	auto floats = [](Pair v) {
		if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return __bfloat1622float2(v);
		else return __half22float2(v);
	};
	auto mag = [](u32 pair) { return __habs2(bits<Pair>(pair)); };
	float peak = 0;
#pragma unroll 1
	for (i64 i = tid; i < j.K / 8; i += 256) {
		uint4 v = read(i);
		float2 f = floats(__hmax2(__hmax2(mag(v.x), mag(v.y)), __hmax2(mag(v.z), mag(v.w))));
		peak = fmaxf(peak, fmaxf(f.x, f.y));
	}
#pragma unroll
	for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, off));
	if ((tid & 31) == 0) warp_peaks[tid >> 5] = peak;
	__syncthreads();
	if (tid == 0) {
#pragma unroll
		for (int i = 1; i < 8; ++i) peak = fmaxf(peak, warp_peaks[i]);
		float scale = peak * (1.0f / 127.0f);
		j.scales_m[m] = scale;
		s_inv = scale > 0.0f ? 1.0f / scale : 0;
	}
	__syncthreads();
	float inv = s_inv;
	auto quantize = [&](u32 lo, u32 hi) {
		float2 a = floats(bits<Pair>(lo)), b = floats(bits<Pair>(hi));
		auto q = [&](float f) { return max(-127, __float2int_rn(f * inv)); };
		u32 r;
		asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(r) : "r"(q(b.y)), "r"(q(b.x)));
		asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %0;" : "+r"(r) : "r"(q(a.y)), "r"(q(a.x)));
		return r;
	};
#pragma unroll 1
	for (i64 i = tid; i < j.K / 8; i += 256) {
		uint4 v = read(i);
		*(uint2*)(j.Xq + m * j.K + i * 8) = {quantize(v.x, v.y), quantize(v.z, v.w)};
	}
}

// Y += X[:, cols] @ W[:, cols]^T in fp32. Blocks cover 64x64 outputs, threads 4x4.
template <int Type, class IoT>
__global__ void add_sparse_outlier_gguf_gemm(JobT<IoT> j) {
	__shared__ float Xs[64][MAX_OUTLIERS + 1], Ws[64][MAX_OUTLIERS + 1];
	__shared__ int s_cols[MAX_OUTLIERS];
	int count = *j.outlier_count, tid = threadIdx.x;
	if (count <= 0 || count > MAX_OUTLIERS) return;
	i64 m_base = i64(blockIdx.x) * 64, n_base = i64(blockIdx.y) * 64;
	if (tid < count) s_cols[tid] = j.outlier_cols[tid];
	__syncthreads();
	for (int idx = tid; idx < 64 * count; idx += 256) {
		int r = idx / count, c = idx - r * count, col = s_cols[c];
		i64 m = m_base + r, n = n_base + r;
		Xs[r][c] = m < j.M ? to_float(j.X[m * j.K + col]) : 0;
		Ws[r][c] = n < j.N ? decode_weight<Type>(superblock<Type>(j.W, j.K, n, col), col & 255) : 0;
	}
	__syncthreads();
	int row = (tid >> 4) * 4, col = (tid & 15) * 4;
	float acc[16] = {};
	for (int c = 0; c < count; ++c)
#pragma unroll
		for (int i = 0; i < 16; ++i) acc[i] = fmaf(Xs[row + (i >> 2)][c], Ws[col + (i & 3)][c], acc[i]);
#pragma unroll
	for (int i = 0; i < 16; ++i) {
		i64 m = m_base + row + (i >> 2), n = n_base + col + (i & 3);
		if (m < j.M && n < j.N) j.Y[m * j.N + n] = from_float<IoT>(to_float(j.Y[m * j.N + n]) + acc[i]);
	}
}

template <int Type, class OutT>
__global__ void __launch_bounds__(256, 1)
gemm_pathB_256x128_v5(i64 M_band, i64 N, i64 K, int group_m, const u8* __restrict__ W, const u8* __restrict__ W_end,
					  const u8* __restrict__ Xq_band, OutT* __restrict__ Y_band, const float* __restrict__ scales_m,
					  const float* __restrict__ scales_n) {
	gemm_tile<Type, true>(M_band, N, K, group_m, W, W_end, Xq_band, Y_band, scales_m, scales_n);
}

template <int Type, class IoT>
void launch_path_b_typed(JobT<IoT> band, cudaStream_t st) {
	unsigned tiles = prepare_tiles<Type, gemm_pathB_256x128_v5<Type, IoT>>(band, 1);
	const u8* W_end = superblock<Type>(band.W, band.K, band.N, 0);
	gemm_pathB_256x128_v5<Type><<<tiles, 256, SMEM_BYTES<Type>, st>>>(
		band.M, band.N, band.K, band.group_m, band.W, W_end, band.Xq, band.Y, band.scales_m, band.scales_n);
}

struct WorkspacePlan {
	i64 band_rows, scales, band, total;
};

inline WorkspacePlan plan_workspace(int path, i64 M, i64 N, i64 K) {
	auto align = [](i64 bytes) { return (bytes + 255) & ~i64(255); };
	i64 rows = dynamic_m_band(N, K, query_device());
	i64 scales = align((M + N) * 4), band = align(min(M, rows) * K);
	i64 outlier = path == PATH_OUTLIER_SAFE ? align(K * 10 + 4 * (1 + MAX_OUTLIERS)) : 0;
	return {rows, scales, band, scales + band + outlier};
}

inline int request_status(int path, int type, i64 M, i64 N, i64 K) {
	if (M <= 0 || N <= 0 || K <= 0 || K % 256 != 0) return BAD_SHAPE;
	if (path != PATH_FP16_TC && path != PATH_INT8_BAND && path != PATH_OUTLIER_SAFE) return BAD_PATH;
	return sb_bytes(type) == 0 ? BAD_TYPE : OK;
}

template <class IoT>
int dispatch_path_a(int type, const JobT<IoT>& j, cudaStream_t st) {
	if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return launch_path_a_bf16(type, j, st);
	else return launch_path_a(type, j, st);
}

template <int Type, class IoT>
int launch_path_b(const JobT<IoT>& j, i64 band_rows, bool outlier_safe, cudaStream_t st) {
	// The shared kernels only use packed weights and workspace, never X or Y.
	Job common{.M = j.M, .N = j.N, .K = j.K, .W = j.W, .scales_n = j.scales_n, .col_rms = j.col_rms,
			   .col_max = j.col_max, .keep = j.keep, .outlier_count = j.outlier_count, .outlier_cols = j.outlier_cols};
	int outliers = 0;
	if (outlier_safe) {
		compute_channel_rms_kernel<<<unsigned(j.K / 256), 256, 0, st>>>(j);
		select_outlier_channels_kernel<<<1, 256, 0, st>>>(common);
		cudaMemcpyAsync(&outliers, j.outlier_count, sizeof(int), cudaMemcpyDeviceToHost, st);
		cudaStreamSynchronize(st);
		if (cuda_status() != OK) return CUDA_FAILED;
		if (outliers > MAX_OUTLIERS) return dispatch_path_a(Type, j, st);
	}
	compute_weight_row_scales<Type><<<unsigned((j.N + 255) / 256), 256, 0, st>>>(common);
	for (i64 m = 0; m < j.M; m += band_rows) {
		JobT<IoT> band = j;
		band.M = min(j.M - m, band_rows);
		band.X += m * j.K;
		band.Y += m * j.N;
		band.scales_m += m;
		auto quantize = outliers > 0 ? quantize_x_band_v5<true, IoT> : quantize_x_band_v5<false, IoT>;
		quantize<<<unsigned(band.M), 256, 0, st>>>(band);
		launch_path_b_typed<Type>(band, st);
	}
	dim3 grid(unsigned((j.M + 63) / 64), unsigned((j.N + 63) / 64));
	if (outliers > 0) add_sparse_outlier_gguf_gemm<Type><<<grid, 256, 0, st>>>(j);
	return cuda_status();
}

}

using namespace ggf_v5;

extern "C" {

int ggf_v5_abi_version() { return 5; }

// SIZE_MAX if ggf_v5_launch would reject the request.
size_t ggf_v5_workspace_bytes(int path, int type, i64 M, i64 N, i64 K) {
	if (request_status(path, type, M, N, K) != OK) return SIZE_MAX;
	return path == PATH_FP16_TC ? 0 : plan_workspace(path, M, N, K).total;
}

int ggf_v5_query_l2_plan(i64 N, i64 K, int* l2_bytes, int* sm_count, i64* m_band, int* group_m_i8, int* group_m_f16) {
	if (N <= 0 || K <= 0) return BAD_SHAPE;
	if (!l2_bytes || !sm_count || !m_band || !group_m_i8 || !group_m_f16) return BAD_POINTER;
	Device dev = query_device();
	*l2_bytes = dev.l2_bytes;
	*sm_count = dev.sm_count;
	*m_band = dynamic_m_band(N, K, dev);
	*group_m_i8 = dynamic_group_m(K, 1, dev);
	*group_m_f16 = dynamic_group_m(K, 2, dev);
	return OK;
}

}

template <class IoT>
static int launch(int path, int type, i64 M, i64 N, i64 K, const u8* W, const IoT* X, IoT* Y, void* workspace,
				  size_t workspace_bytes, cudaStream_t st) {
	int status = request_status(path, type, M, N, K);
	if (status != OK) return status;
	if (!W || !X || !Y) return BAD_POINTER;
	// The kernels copy 16 B at a time.
	if ((uintptr_t(W) | uintptr_t(X) | uintptr_t(Y) | uintptr_t(workspace)) & 15) return BAD_POINTER;
	JobT<IoT> j = {M, N, K, W, X, Y};
	if (path == PATH_FP16_TC) return dispatch_path_a(type, j, st);
	WorkspacePlan plan = plan_workspace(path, M, N, K);
	if (!workspace || workspace_bytes < size_t(plan.total)) return BAD_WORKSPACE;
	j.scales_m = (float*)workspace;
	j.scales_n = j.scales_m + M;
	j.Xq = (u8*)workspace + plan.scales;
	j.col_rms = (float*)(j.Xq + plan.band);
	j.col_max = j.col_rms + K;
	j.keep = (uint16_t*)(j.col_max + K);
	j.outlier_count = (int*)(j.keep + K);
	j.outlier_cols = j.outlier_count + 1;
	return GGF_BY_TYPE(type, launch_path_b, IoT)(j, plan.band_rows, path == PATH_OUTLIER_SAFE, st);
}

extern "C" int ggf_v5_launch(int path, int type, i64 M, i64 N, i64 K, const u8* W, const __half* X, __half* Y,
							 void* workspace, size_t workspace_bytes, cudaStream_t st) {
	return launch(path, type, M, N, K, W, X, Y, workspace, workspace_bytes, st);
}

extern "C" int ggf_v5_launch_bf16(int path, int type, i64 M, i64 N, i64 K, const u8* W, const __nv_bfloat16* X,
								  __nv_bfloat16* Y, void* workspace, size_t workspace_bytes, cudaStream_t st) {
	return launch(path, type, M, N, K, W, X, Y, workspace, workspace_bytes, st);
}
