// Block decode and activation quantization, shared by the host reference and the CUDA kernels.
// A segment is 32 consecutive weights, a word 4 of them, one per byte. One word fills one mma fragment register.
#pragma once

#include <math.h>
#include <stdint.h>

#include "ggf_gemm.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define GGF_HD __host__ __device__ inline
#define GGF_DEVICE __device__ __forceinline__
#else
#define GGF_HD inline
#endif

namespace ggf {

using Desc = ggf_gemm_desc;

inline constexpr int kSegment = 32;  // weights per segment, and the fp16 partial-sum flush interval

template <int Type>
struct Format {
	static constexpr bool has_min = Type == GGF_TYPE_Q4_K || Type == GGF_TYPE_Q5_K;
	static constexpr int segments = Type == GGF_TYPE_Q8_0 ? 1 : 8, weights = segments * kSegment,
			subs_per_segment = Type == GGF_TYPE_Q6_K ? 2 : 1, d_at = Type == GGF_TYPE_Q6_K ? 208 : 0,
			bytes = Type == GGF_TYPE_Q4_K ? 144 : Type == GGF_TYPE_Q5_K ? 176 : Type == GGF_TYPE_Q6_K ? 210 : 34;
};

template <class Fn>
ggf_status for_type(int32_t type, Fn&& fn) {
	switch (type) {
		case GGF_TYPE_Q4_K: return fn.template operator()<GGF_TYPE_Q4_K>();
		case GGF_TYPE_Q5_K: return fn.template operator()<GGF_TYPE_Q5_K>();
		case GGF_TYPE_Q6_K: return fn.template operator()<GGF_TYPE_Q6_K>();
		case GGF_TYPE_Q8_0: return fn.template operator()<GGF_TYPE_Q8_0>();
		default: return GGF_ERR_TYPE;
	}
}

GGF_HD float as_float(uint32_t bits) { return __builtin_bit_cast(float, bits); }
GGF_HD uint32_t as_bits(float value) { return __builtin_bit_cast(uint32_t, value); }

// Magnitude code of |value| in a small float format, rounded to nearest, ties to even.
template <int Mantissa, int Bias>
GGF_HD uint32_t narrow(float value) {
	constexpr int shift = 23 - Mantissa;
	const uint32_t mag = as_bits(value) & 0x7fffffffu;
	if (mag < uint32_t{128 - Bias} << 23)
		return uint32_t(rintf(as_float(mag) * as_float(uint32_t{126 + Mantissa + Bias} << 23)));
	return ((mag + (1u << (shift - 1)) - 1u + ((mag >> shift) & 1u)) >> shift) - (uint32_t{127 - Bias} << Mantissa);
}

template <int Mantissa, int Bias>
GGF_HD float widen(uint32_t code) {
	return as_float(code << (23 - Mantissa)) * as_float(uint32_t{254 - Bias} << 23);
}

GGF_HD float half_to_float(uint16_t h) {
#if defined(__CUDACC__)
	return __half2float(__ushort_as_half(h));
#else
	const uint32_t mag = h & 0x7fffu;
	return copysignf(mag < 0x7c00u ? widen<10, 15>(mag) : INFINITY, h & 0x8000u ? -1.0f : 1.0f);
#endif
}

GGF_HD uint16_t float_to_half(float value) {
#if defined(__CUDACC__)
	return __half_as_ushort(__float2half_rn(value));
#else
	const uint32_t code = narrow<10, 15>(value);  // NaN becomes infinity
	return uint16_t(((as_bits(value) >> 16) & 0x8000u) | (code < 0x7c00u ? code : 0x7c00u));
#endif
}

// Q6_K and Q8_0 blocks are only 2-byte aligned.
GGF_HD uint16_t load16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
GGF_HD uint32_t load32(const uint8_t* p) { return load16(p) | (uint32_t(load16(p + 2)) << 16); }

// Four signed 8-bit codes: weights 4*word .. 4*word+3 of a segment.
template <int Type>
GGF_HD uint32_t code_word(const uint8_t* block, int segment, int word) {
	const int at = 4 * word;
	if constexpr (Type == GGF_TYPE_Q8_0) {
		return load32(block + 2 + at);
	} else if constexpr (Type == GGF_TYPE_Q6_K) {
		const int half = segment >> 2, group = segment & 3;
		const uint32_t low = load32(block + 64 * half + 32 * (group & 1) + at) >> (4 * (group >> 1));
		const uint32_t high = load32(block + 128 + 32 * half + at) >> (2 * group);
		const uint32_t code = (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4);
		return ((code | 0x80808080u) - 0x20202020u) ^ 0x80808080u;  // subtract 32 in every byte
	} else {
		const int qs = Type == GGF_TYPE_Q5_K ? 48 : 16;
		const uint32_t low = load32(block + qs + 32 * (segment >> 1) + at) >> (4 * (segment & 1));
		if constexpr (Type == GGF_TYPE_Q4_K) return low & 0x0f0f0f0fu;
		return (low & 0x0f0f0f0fu) | (((load32(block + 16 + at) >> segment) & 0x01010101u) << 4);
	}
}

GGF_HD int code_at(uint32_t word, int byte) { return int8_t(word >> (8 * byte)); }

template <int Type>
GGF_HD int sub_scale(const uint8_t* block, int sub) {
	if constexpr (Type == GGF_TYPE_Q8_0) return 1;
	if constexpr (Type == GGF_TYPE_Q6_K) return int8_t(block[192 + sub]);
	const uint8_t* packed = block + 4;
	return sub < 4 ? packed[sub] & 63 : (packed[sub + 4] & 15) | ((packed[sub - 4] >> 6) << 4);
}

template <int Type>
GGF_HD int sub_min(const uint8_t* block, int sub) {
	if constexpr (!Format<Type>::has_min) return 0;
	const uint8_t* packed = block + 4;
	return sub < 4 ? packed[sub + 4] & 63 : (packed[sub + 4] >> 4) | ((packed[sub] >> 6) << 4);
}

template <int Type>
GGF_HD float block_d(const uint8_t* block) { return half_to_float(load16(block + Format<Type>::d_at)); }

template <int Type>
GGF_HD float block_dmin(const uint8_t* block) {
	if constexpr (!Format<Type>::has_min) return 0.0f;
	return half_to_float(load16(block + 2));
}

// weight = scale * code - offset within a sub-block. Both products are exact in fp32.
struct SubMap {
	float scale, offset;
	GGF_HD float operator()(int code) const { return scale * float(code) - offset; }
};

template <int Type>
GGF_HD SubMap sub_map(const uint8_t* block, int sub) {
	return {block_d<Type>(block) * float(sub_scale<Type>(block, sub)),
			block_dmin<Type>(block) * float(sub_min<Type>(block, sub))};
}

GGF_HD float load_real(const void* data, int32_t dtype, int64_t index) {
	return dtype == GGF_DTYPE_F32 ? static_cast<const float*>(data)[index]
			: half_to_float(static_cast<const uint16_t*>(data)[index]);
}

GGF_HD void store_real(void* data, int32_t dtype, int64_t index, float value) {
	if (dtype == GGF_DTYPE_F32) static_cast<float*>(data)[index] = value;
	else static_cast<uint16_t*>(data)[index] = float_to_half(value);
}

struct Int8Lane {
	static constexpr float act_max = 127.0f;
	GGF_HD static uint8_t encode(float v) { return uint8_t(int8_t(rintf(v))); }
	GGF_HD static int32_t decode(uint8_t byte) { return int8_t(byte); }
};
struct Fp8Lane {
	static constexpr float act_max = 448.0f;
	GGF_HD static uint8_t encode(float v) { return uint8_t(((as_bits(v) >> 24) & 0x80u) | narrow<3, 7>(v)); }
	GGF_HD static float decode(uint8_t byte) { return copysignf(widen<3, 7>(byte & 0x7fu), byte & 0x80u ? -1.0f : 1.0f); }
};

template <class Lane>
GGF_HD uint8_t quantize(float value, float token_scale) {
	if (!(token_scale > 0.0f)) return 0;
	return Lane::encode(fminf(fmaxf(value / token_scale, -Lane::act_max), Lane::act_max));
}

#if defined(__CUDACC__)
// One CTA owns 64 tokens x 64 rows and streams K through shared memory. Each of its 8 warps covers 16 tokens x 32
// rows, which are four m16n8 mma tiles. Padding rows and tokens stay unfilled: they only reach unstored outputs.
inline constexpr int kTile = 64, kThreads = 256, kPanels = 4;

struct Quad {
	uint32_t r0, r1, r2, r3;
};
#define GGF_MMA_INPUTS "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b0), "r"(b1)

struct Fragment {
	int token, row, word, column;  // first token, first row, mma word and B column of this lane in the CTA tile
	__device__ explicit Fragment(int tid)
		: token(((tid >> 5) & 3) * 16 + ((tid >> 2) & 7)), row((tid >> 7) * 32), word(tid & 3), column((tid >> 2) & 7) {}
	template <int Words>
	__device__ Quad a(const uint32_t (&tile)[kTile][Words], int w) const {
		return {tile[token][w], tile[token + 8][w], tile[token][w + 4], tile[token + 8][w + 4]};
	}
	__device__ int b_row(int panel) const { return row + 8 * panel + column; }
	__device__ int y_row(int panel, int i) const { return row + 8 * panel + 2 * word + (i & 1); }
	__device__ int y_token(int i) const { return token + 8 * (i >> 1); }
};

template <int Type>
GGF_DEVICE const uint8_t* block_of(const Desc& d, int64_t row, int64_t segment) {
	const int64_t index = row * (d.k / Format<Type>::weights) + segment / Format<Type>::segments;
	return static_cast<const uint8_t*>(d.weights) + index * Format<Type>::bytes;
}

GGF_DEVICE void store_tile(const Desc& d, const Fragment& at, const float (&acc)[kPanels][4]) {
	for (int p = 0; p < kPanels; ++p)
		for (int i = 0; i < 4; ++i) {
			const int64_t t = int64_t{blockIdx.x} * kTile + at.y_token(i);
			const int64_t n = int64_t{blockIdx.y} * kTile + at.y_row(p, i);
			if (t >= d.m || n >= d.n) continue;
			const float scale = d.path == GGF_PATH_FP16_ACC ? 1.0f : d.token_scales[t];
			store_real(d.y, d.y_dtype, t * d.y_stride + n, scale * acc[p][i]);
		}
}

void launch_fp16acc(const Desc& d, dim3 grid, cudaStream_t stream);
#endif

}
