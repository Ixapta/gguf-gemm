// Sanitizer suite. The "oob" mode reads past a heap block on purpose, to prove that the sanitizers work.
#include <assert.h>
#include <sanitizer/asan_interface.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "ggf_kquant.hpp"

// Exported by the ASan runtime; not every compiler package ships its header.
extern "C" int __sanitizer_install_malloc_and_free_hooks(void (*)(const volatile void*, size_t),
		void (*)(const volatile void*));

namespace {

size_t heap_bytes = 0;  // never reduced by a free

constexpr int64_t kM = 17, kN = 9, kK = 512, kXStride = kK + 3, kYStride = kN + 2;
constexpr size_t kYCount = (kM - 1) * kYStride + kN;
constexpr float kCanary = -1234.5f;

struct Call {
	std::vector<uint8_t> weights;
	std::vector<float> x, y, scales;
	ggf_gemm_desc d;

	Call(int32_t type, int32_t path) : x((kM - 1) * kXStride + kK), y(kYCount, kCanary), scales(kM, kCanary) {
		uint32_t state = 1;
		const auto next = [&state] { return (state = state * 1664525u + 1013904223u) >> 16; };
		ggf::for_type(type, [&]<int Type>() {
			using F = ggf::Format<Type>;
			weights.resize(kN * kK / F::weights * F::bytes);
			for (uint8_t& b : weights) b = uint8_t(next());
			for (size_t at = 0; at < weights.size(); at += F::bytes) {
				memcpy(&weights[at + F::d_at], "\x00\x14", 2);            // d = 2^-10
				if (F::has_min) memcpy(&weights[at + 2], "\x00\x20", 2);  // dmin = 2^-7
			}
			return GGF_OK;
		});
		for (float& v : x) v = float(next()) / 32768.0f - 1.0f;
		d = {sizeof d, GGF_ABI_VERSION, type, path, kM, kN, kK, weights.data(), weights.size(), x.data(), x.size() * 4,
				kXStride, y.data(), y.size() * 4, kYStride, scales.data(), scales.size() * 4, GGF_DTYPE_F32, GGF_DTYPE_F32};
	}
	bool untouched() const {
		return y == std::vector<float>(kYCount, kCanary) && scales == std::vector<float>(kM, kCanary);
	}
};

size_t run_combo(int32_t type, int32_t path) {
	Call call(type, path);
	const size_t before = heap_bytes;
	const ggf_status status = ggf_gemm_host(&call.d);
	const size_t growth = heap_bytes - before;
	const bool supported = path != GGF_PATH_W4A8_FP8 || type == GGF_TYPE_Q4_K;
	assert(status == (supported ? GGF_OK : GGF_ERR_UNSUPPORTED) && (supported || call.untouched()));
	for (size_t i = 0; supported && i < kYCount; ++i)
		assert((call.y[i] == kCanary) == (i % kYStride >= kN));
	return growth;
}

struct Rejection {
	ggf_status expected;
	void (*edit)(ggf_gemm_desc&);
};
#define REJECT(status, edit) {GGF_ERR_##status, [](ggf_gemm_desc& d) { edit; }}
constexpr Rejection kRejections[] = {
	REJECT(STRUCT_SIZE, d.struct_size -= 4), REJECT(ABI_VERSION, d.abi_version += 1), REJECT(TYPE, d.ggml_type = 2),
	REJECT(PATH, d.path = 3), REJECT(SHAPE, d.m = 0), REJECT(SHAPE, d.n = -1), REJECT(K_ALIGNMENT, d.k = 480),
	REJECT(OVERFLOW, d.n = INT64_MAX / 2), REJECT(OVERFLOW, d.m = INT64_MAX / 2),
	REJECT(OVERFLOW, d.x_stride = INT64_MAX / 2), REJECT(DTYPE, d.y_dtype = 7), REJECT(STRIDE, d.x_stride = kK - 1),
	REJECT(NULL_POINTER, d.weights = nullptr), REJECT(NULL_POINTER, d.x = nullptr),
	REJECT(NULL_POINTER, d.y = nullptr), REJECT(NULL_POINTER, d.token_scales = nullptr),
	REJECT(POINTER_ALIGNMENT, d.weights = static_cast<const char*>(d.weights) + 1),
	REJECT(WEIGHT_BYTES, d.weight_bytes -= 1), REJECT(X_BYTES, d.x_bytes -= 1), REJECT(Y_BYTES, d.y_bytes -= 1),
	REJECT(TOKEN_SCALE_BYTES, d.token_scale_bytes -= 1),
};

// Caller buffers are poisoned during the call, so any read or write of them aborts the process.
void run_rejection(const Rejection& r) {
	Call call(GGF_TYPE_Q4_K, GGF_PATH_W4A8_INT8);
	r.edit(call.d);
	const auto each = [&call](auto apply) {
		apply(call.weights.data(), call.weights.size());
		for (const auto* v : {&call.x, &call.y, &call.scales}) apply(v->data(), v->size() * 4);
	};
	each(__asan_poison_memory_region);
	const ggf_status checked = ggf_validate(&call.d), ran = ggf_gemm_host(&call.d);
	each(__asan_unpoison_memory_region);
	assert(checked == r.expected && ran == r.expected && call.untouched());
}

}

int main(int argc, char** argv) {
	if (argc > 1 && strcmp(argv[1], "oob") == 0) {
		const std::vector<uint8_t> truncated(100);
		printf("%u\n", ggf::code_word<GGF_TYPE_Q4_K>(truncated.data(), 7, 7));
		return 0;
	}
	__sanitizer_install_malloc_and_free_hooks([](const volatile void*, size_t n) { heap_bytes += n; },
			[](const volatile void*) {});
	Call call(GGF_TYPE_Q4_K, GGF_PATH_W4A8_INT8);
	assert(heap_bytes > 0);
	call.x.back() = ggf::as_float(0x7fc00000u);
	assert(ggf_gemm_host(&call.d) == GGF_ERR_NUMERIC_RANGE);
	assert(ggf_gemm_host(nullptr) == GGF_ERR_NULL_POINTER);
	size_t combos = 0, growth = 0;
	for (const int32_t type : {GGF_TYPE_Q4_K, GGF_TYPE_Q5_K, GGF_TYPE_Q6_K, GGF_TYPE_Q8_0})
		for (int32_t path = GGF_PATH_FP16_ACC; path <= GGF_PATH_W4A8_FP8; ++path, ++combos) growth += run_combo(type, path);
	for (const Rejection& r : kRejections) run_rejection(r);
	printf("combos=%zu rejections=%zu heap_growth_bytes=%zu\n", combos, sizeof kRejections / sizeof(Rejection), growth);
	return growth == 0 ? 0 : 1;
}
