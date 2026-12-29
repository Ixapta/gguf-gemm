// Path A: fp16 operands and fp16 accumulator, flushed to fp32 every 32 weights (two mma steps).
// Any speedup over f32 accumulation is unmeasured. Longer fp16 partial sums broke the 2e-3 bound in the oracle.
#include "ggf_kquant.hpp"

namespace ggf {
namespace {

constexpr int kSegs = 4;    // segments per shared-memory chunk
constexpr int kWords = 16;  // fp16 pairs per segment

GGF_DEVICE void mma_f16(uint32_t (&c)[2], const Quad& a, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
		: "+r"(c[0]), "+r"(c[1])
		: GGF_MMA_INPUTS);
}

GGF_DEVICE uint32_t half_pair(float low, float high) {
	return float_to_half(low) | (uint32_t(float_to_half(high)) << 16);
}

template <int Type>
GGF_DEVICE void fill_weights(uint32_t* out, const uint8_t* block, int segment) {
	constexpr int subs = Format<Type>::subs_per_segment;
	for (int w = 0; w < 8; ++w) {
		const SubMap map = sub_map<Type>(block, segment * subs + w * subs / 8);
		const uint32_t codes = code_word<Type>(block, segment, w);
		out[2 * w] = half_pair(map(code_at(codes, 0)), map(code_at(codes, 1)));
		out[2 * w + 1] = half_pair(map(code_at(codes, 2)), map(code_at(codes, 3)));
	}
}

template <int Type>
__global__ void gemm_fp16acc(Desc d) {
	__shared__ uint32_t a_tile[kTile][kSegs * kWords], b_tile[kTile][kSegs * kWords];
	const int tid = threadIdx.x, tile_row = tid >> 2, seg = tid & 3;
	const Fragment at(tid);
	const int64_t token = int64_t{blockIdx.x} * kTile + tile_row, row = int64_t{blockIdx.y} * kTile + tile_row;
	const int64_t segments = d.k / kSegment;
	float acc[kPanels][4] = {};
	for (int64_t base = 0; base < segments; base += kSegs) {
		const int count = segments - base < kSegs ? int(segments - base) : kSegs;
		if (seg < count) {
			const int64_t x_at = token * d.x_stride + (base + seg) * kSegment;
			const auto x = [&](int i) { return load_real(d.x, d.x_dtype, x_at + i); };
			for (int w = 0; token < d.m && w < kWords; ++w)
				a_tile[tile_row][seg * kWords + w] = half_pair(x(2 * w), x(2 * w + 1));
			if (row < d.n)
				fill_weights<Type>(b_tile[tile_row] + seg * kWords, block_of<Type>(d, row, base + seg),
						int((base + seg) % Format<Type>::segments));
		}
		__syncthreads();
		for (int s = 0; s < count; ++s) {
			uint32_t part[kPanels][2] = {};
			for (int step = 0; step < 2; ++step) {
				const int w = s * kWords + step * 8 + at.word;
				const Quad a = at.a(a_tile, w);
				for (int p = 0; p < kPanels; ++p)
					mma_f16(part[p], a, b_tile[at.b_row(p)][w], b_tile[at.b_row(p)][w + 4]);
			}
			for (int p = 0; p < kPanels; ++p)
				for (int i = 0; i < 4; ++i)
					acc[p][i] += half_to_float(uint16_t(part[p][i >> 1] >> (16 * (i & 1))));
		}
		__syncthreads();
	}
	store_tile(d, at, acc);
}

}

void launch_fp16acc(const Desc& d, dim3 grid, cudaStream_t stream) {
	for_type(d.ggml_type, [&]<int Type>() {
		gemm_fp16acc<Type><<<grid, kThreads, 0, stream>>>(d);
		return GGF_OK;
	});
}

}
