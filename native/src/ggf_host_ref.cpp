// Scalar host GEMM with the arithmetic of the kernels. The only scratch is one decoded block on the stack.
#include <float.h>

#include <algorithm>
#include <type_traits>

#include "ggf_kquant.hpp"

namespace {

using namespace ggf;

float as_half(float value) { return half_to_float(float_to_half(value)); }

float act(const Desc& d, int64_t token, int64_t k) { return load_real(d.x, d.x_dtype, token * d.x_stride + k); }

template <int Type>
void decode(const uint8_t* block, float* out) {
	constexpr int width = kSegment / Format<Type>::subs_per_segment;
	for (int i = 0; i < Format<Type>::weights; ++i) {
		const uint32_t word = code_word<Type>(block, i / kSegment, i % kSegment / 4);
		out[i] = sub_map<Type>(block, i / width)(code_at(word, i % 4));
	}
}

// fp16 operands and fp16 partial sums, flushed to fp32 after every segment.
template <int Type>
float dot_fp16(const Desc& d, const uint8_t* block, int64_t token) {
	using F = Format<Type>;
	float acc = 0.0f, w[F::weights];
	for (int64_t k = 0; k < d.k; k += F::weights, block += F::bytes) {
		decode<Type>(block, w);
		for (int s = 0; s < F::weights; s += kSegment) {
			float partial = 0.0f;
			for (int i = s; i < s + kSegment; ++i) partial = as_half(partial + as_half(w[i]) * as_half(act(d, token, k + i)));
			acc += partial;
		}
	}
	return acc;
}

// Exact sums S and B per super-block; d and dmin are applied once per block in fp32.
template <int Type, class Lane>
float dot_w4a8(const Desc& d, const uint8_t* block, int64_t token) {
	using F = Format<Type>;
	using Sum = std::conditional_t<std::is_same_v<Lane, Int8Lane>, int32_t, double>;
	constexpr int width = kSegment / F::subs_per_segment;
	float acc = 0.0f;
	for (int64_t k = 0; k < d.k; k += F::weights, block += F::bytes) {
		Sum s = 0, b = 0;
		for (int i = 0; i < F::weights; ++i) {
			const Sum a = Lane::decode(quantize<Lane>(act(d, token, k + i), d.token_scales[token]));
			const int code = code_at(code_word<Type>(block, i / kSegment, i % kSegment / 4), i % 4);
			s += a * (sub_scale<Type>(block, i / width) * code);
			b += a * sub_min<Type>(block, i / width);
		}
		acc += block_d<Type>(block) * float(s) - block_dmin<Type>(block) * float(b);
	}
	return d.token_scales[token] * acc;
}

// Fills the caller's token scales. Returns false on a non-finite activation.
bool scan_tokens(const Desc& d) {
	const float act_max = d.path == GGF_PATH_W4A8_FP8 ? Fp8Lane::act_max : Int8Lane::act_max;
	for (int64_t t = 0; t < d.m; ++t) {
		float peak = 0.0f;
		for (int64_t k = 0; k < d.k; ++k) {
			const float v = fabsf(act(d, t, k));
			if (!(v <= FLT_MAX)) return false;
			peak = std::max(peak, v);
		}
		if (d.path != GGF_PATH_FP16_ACC) d.token_scales[t] = peak / act_max;
	}
	return true;
}

template <int Type>
ggf_status run(const Desc& d) {
	auto* dot = d.path == GGF_PATH_FP16_ACC ? dot_fp16<Type> : dot_w4a8<Type, Int8Lane>;
	if (d.path == GGF_PATH_W4A8_FP8) dot = dot_w4a8<Type, Fp8Lane>;
	const float limit = d.y_dtype == GGF_DTYPE_F32 ? FLT_MAX : 65504.0f;
	const uint8_t* row = static_cast<const uint8_t*>(d.weights);
	bool finite = true;
	for (int64_t n = 0; n < d.n; ++n, row += d.k / Format<Type>::weights * Format<Type>::bytes)
		for (int64_t t = 0; t < d.m; ++t) {
			const float value = dot(d, row, t);
			finite = finite && fabsf(value) <= limit;
			store_real(d.y, d.y_dtype, t * d.y_stride + n, value);
		}
	return finite ? GGF_OK : GGF_ERR_NUMERIC_RANGE;
}

}

extern "C" ggf_status ggf_decode_block(int32_t type, const void* block, uint64_t bytes, float* out, uint64_t count) {
	if (block == nullptr || out == nullptr) return GGF_ERR_NULL_POINTER;
	if (uintptr_t(block) % 2 != 0) return GGF_ERR_POINTER_ALIGNMENT;
	return for_type(type, [&]<int Type>() {
		if (bytes != uint64_t(Format<Type>::bytes)) return GGF_ERR_WEIGHT_BYTES;
		if (count < uint64_t(Format<Type>::weights)) return GGF_ERR_Y_BYTES;
		decode<Type>(static_cast<const uint8_t*>(block), out);
		return GGF_OK;
	});
}

extern "C" ggf_status ggf_gemm_host(const ggf_gemm_desc* desc) {
	if (const ggf_status status = ggf_validate(desc); status != GGF_OK) return status;
	if (!scan_tokens(*desc)) return GGF_ERR_NUMERIC_RANGE;
	return for_type(desc->ggml_type, [&]<int Type>() { return run<Type>(*desc); });
}
