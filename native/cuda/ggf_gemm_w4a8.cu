// Path B: 8-bit activations against decoded weight codes, plus the launch entry point.
// Each mma yields one exact 32-weight partial sum, which integer sub-block scales multiply; d and dmin apply once per
// block. Q6_K has 16-wide sub-blocks, one per B register, so it issues two mma, each with the other register zeroed.
#include "ggf_kquant.hpp"

#ifndef GGF_SM
#error "build.sh defines GGF_SM as 86, 89 or 120"
#endif

namespace ggf {
namespace {

constexpr int kSegs = 8;   // segments per shared-memory chunk
constexpr int kWords = 8;  // 4-byte words per segment

GGF_DEVICE void mma_8bit(int32_t (&c)[4], const Quad& a, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
		: GGF_MMA_INPUTS);
}

GGF_DEVICE uint32_t weight_operand(uint32_t codes, Int8Lane) { return codes; }

#if GGF_SM >= 89
GGF_DEVICE void mma_8bit(float (&c)[4], const Quad& a, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: GGF_MMA_INPUTS);
}

GGF_DEVICE uint32_t weight_operand(uint32_t codes, Fp8Lane) {
	uint32_t word = 0;
	for (int i = 0; i < 4; ++i) word |= uint32_t{Fp8Lane::encode(float(code_at(codes, i)))} << (8 * i);
	return word;
}
#endif

__global__ void token_scales(Desc d, float act_max) {
	__shared__ float peaks[kThreads];
	const int64_t token = blockIdx.x;
	float peak = 0.0f;
	for (int64_t k = threadIdx.x; k < d.k; k += kThreads)
		peak = fmaxf(peak, fabsf(load_real(d.x, d.x_dtype, token * d.x_stride + k)));
	peaks[threadIdx.x] = peak;
	__syncthreads();
	if (threadIdx.x != 0) return;
	for (int i = 1; i < kThreads; ++i) peak = fmaxf(peak, peaks[i]);
	d.token_scales[token] = peak / act_max;
}

template <int Type, class Lane>
__global__ void gemm_w4a8(Desc d) {
	using F = Format<Type>;
	using Sum = decltype(Lane::decode(0));
	constexpr int subs = F::subs_per_segment, chunk_blocks = kSegs / F::segments;
	__shared__ uint32_t a_tile[kTile][kSegs * kWords], b_tile[kTile][kSegs * kWords];
	__shared__ Sum act_sums[kTile][kSegs];
	__shared__ float d_tile[kTile][chunk_blocks], dmin_tile[kTile];
	__shared__ int8_t scale_tile[kTile][kSegs * subs], min_tile[kTile][kSegs];

	const int tid = threadIdx.x, tile_row = tid >> 2;
	const Fragment at(tid);
	const int64_t token = int64_t{blockIdx.x} * kTile + tile_row, row = int64_t{blockIdx.y} * kTile + tile_row;
	const int64_t segments = d.k / kSegment;
	const float token_scale = token < d.m ? d.token_scales[token] : 0.0f;
	float acc[kPanels][4] = {};
	for (int64_t base = 0; base < segments; base += kSegs) {
		const int count = segments - base < kSegs ? int(segments - base) : kSegs;
		for (int s = tid & 3; s < count; s += 4) {
			Sum sum = 0;
			for (int w = 0; token < d.m && w < kWords; ++w) {
				uint32_t word = 0;
				for (int i = 0; i < 4; ++i) {
					const int64_t x_at = token * d.x_stride + (base + s) * kSegment + 4 * w + i;
					const uint8_t q = quantize<Lane>(load_real(d.x, d.x_dtype, x_at), token_scale);
					word |= uint32_t{q} << (8 * i);
					sum += Lane::decode(q);
				}
				a_tile[tile_row][s * kWords + w] = word;
			}
			act_sums[tile_row][s] = sum;
			if (row >= d.n) continue;
			const uint8_t* block = block_of<Type>(d, row, base + s);
			const int seg = s % F::segments;
			for (int w = 0; w < kWords; ++w)
				b_tile[tile_row][s * kWords + w] = weight_operand(code_word<Type>(block, seg, w), Lane{});
			for (int j = 0; j < subs; ++j)
				scale_tile[tile_row][s * subs + j] = int8_t(sub_scale<Type>(block, seg * subs + j));
			min_tile[tile_row][s] = int8_t(sub_min<Type>(block, seg));
			if (seg == 0) {
				d_tile[tile_row][s / F::segments] = block_d<Type>(block);
				dmin_tile[tile_row] = block_dmin<Type>(block);
			}
		}
		__syncthreads();

		Sum total[kPanels][4] = {}, min_total[kPanels][4] = {};
		for (int s = 0; s < count; ++s) {
			const int w = s * kWords + at.word;
			const Quad a = at.a(a_tile, w);
			for (int p = 0; p < kPanels; ++p) {
				const uint32_t b[2] = {b_tile[at.b_row(p)][w], b_tile[at.b_row(p)][w + 4]};
				for (int j = 0; j < subs; ++j) {
					Sum part[4] = {};
					mma_8bit(part, a, subs == 2 && j == 1 ? 0u : b[0], subs == 2 && j == 0 ? 0u : b[1]);
					for (int i = 0; i < 4; ++i) {
						const int y_row = at.y_row(p, i);
						if constexpr (F::segments == 1) acc[p][i] += d_tile[y_row][s] * float(part[i]);
						else total[p][i] += scale_tile[y_row][s * subs + j] * part[i];
						if constexpr (F::has_min) min_total[p][i] += min_tile[y_row][s] * act_sums[at.y_token(i)][s];
					}
				}
			}
		}
		if constexpr (F::segments != 1) {
			for (int p = 0; p < kPanels; ++p)
				for (int i = 0; i < 4; ++i) {
					const int y_row = at.y_row(p, i);
					float term = d_tile[y_row][0] * float(total[p][i]);
					if constexpr (F::has_min) term -= dmin_tile[y_row] * float(min_total[p][i]);
					acc[p][i] += term;
				}
		}
		__syncthreads();
	}
	store_tile(d, at, acc);
}

}
}

extern "C" ggf_status ggf_gemm_launch(const ggf_gemm_desc* desc, void* stream) {
	using namespace ggf;
	if (const ggf_status status = ggf_validate(desc); status != GGF_OK) return status;
	const Desc& d = *desc;
	if (GGF_SM < 89 && d.path == GGF_PATH_W4A8_FP8) return GGF_ERR_UNSUPPORTED;
	if (d.m > INT32_MAX - kTile || d.n > int64_t{65535} * kTile) return GGF_ERR_OVERFLOW;
	const dim3 grid(unsigned((d.m + kTile - 1) / kTile), unsigned((d.n + kTile - 1) / kTile));
	const cudaStream_t queue = cudaStream_t(stream);
	if (d.path == GGF_PATH_FP16_ACC) {
		launch_fp16acc(d, grid, queue);
	} else {
		const float act_max = d.path == GGF_PATH_W4A8_INT8 ? Int8Lane::act_max : Fp8Lane::act_max;
		token_scales<<<unsigned(d.m), kThreads, 0, queue>>>(d, act_max);
		if (d.path == GGF_PATH_W4A8_INT8)
			for_type(d.ggml_type, [&]<int Type>() {
				gemm_w4a8<Type, Int8Lane><<<grid, kThreads, 0, queue>>>(d);
				return GGF_OK;
			});
#if GGF_SM >= 89
		else gemm_w4a8<GGF_TYPE_Q4_K, Fp8Lane><<<grid, kThreads, 0, queue>>>(d);
#endif
	}
	return cudaGetLastError() == cudaSuccess ? GGF_OK : GGF_ERR_DEVICE;
}
