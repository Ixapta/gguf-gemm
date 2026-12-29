// Validation, workspace accounting and layout export. No caller buffer is dereferenced here.
#include <stddef.h>

#include "ggf_kquant.hpp"

namespace {

int64_t dtype_bytes(int32_t dtype) { return dtype == GGF_DTYPE_F32 ? 4 : dtype == GGF_DTYPE_F16 ? 2 : 0; }

bool misaligned(const void* p, int64_t to) { return uintptr_t(p) % uintptr_t(to) != 0; }

// Bytes spanned by a rows x cols matrix. Returns false on int64 overflow.
bool span_bytes(int64_t rows, int64_t cols, int64_t stride, int64_t item, int64_t* out) {
	int64_t elements = 0;
	return !__builtin_mul_overflow(rows - 1, stride, &elements) && !__builtin_add_overflow(elements, cols, &elements) &&
			!__builtin_mul_overflow(elements, item, out);
}

ggf_status check_geometry(const ggf_gemm_desc* d, ggf_workspace* out) {
	if (d == nullptr) return GGF_ERR_NULL_POINTER;
	if (misaligned(d, alignof(ggf_gemm_desc))) return GGF_ERR_POINTER_ALIGNMENT;
	if (d->struct_size != sizeof(ggf_gemm_desc)) return GGF_ERR_STRUCT_SIZE;
	if (d->abi_version != GGF_ABI_VERSION) return GGF_ERR_ABI_VERSION;
	int64_t block_weights = 0, block_bytes = 0;
	const ggf_status known = ggf::for_type(d->ggml_type, [&]<int Type>() {
		block_weights = ggf::Format<Type>::weights;
		block_bytes = ggf::Format<Type>::bytes;
		return GGF_OK;
	});
	if (known != GGF_OK) return known;
	if (d->path < GGF_PATH_FP16_ACC || d->path > GGF_PATH_W4A8_FP8) return GGF_ERR_PATH;
	if (d->path == GGF_PATH_W4A8_FP8 && d->ggml_type != GGF_TYPE_Q4_K) return GGF_ERR_UNSUPPORTED;
	if (d->m <= 0 || d->n <= 0 || d->k <= 0) return GGF_ERR_SHAPE;
	if (d->k % block_weights != 0) return GGF_ERR_K_ALIGNMENT;
	int64_t row_bytes = 0, weight_bytes = 0, scale_bytes = 0;
	if (__builtin_mul_overflow(d->k / block_weights, block_bytes, &row_bytes) ||
		__builtin_mul_overflow(row_bytes, d->n, &weight_bytes) ||
		__builtin_mul_overflow(d->m, d->path == GGF_PATH_FP16_ACC ? int64_t{0} : int64_t{4}, &scale_bytes))
		return GGF_ERR_OVERFLOW;
	// The zeros are the contract: weights expand only in registers, on the stack or in shared memory.
	*out = {0, 0, uint64_t(scale_bytes), uint64_t(weight_bytes)};
	return GGF_OK;
}

}

extern "C" {

uint32_t ggf_abi_version(void) { return GGF_ABI_VERSION; }

uint32_t ggf_abi_layout(uint32_t* out, uint32_t capacity) {
#define AT(field) uint32_t(offsetof(ggf_gemm_desc, field))
	static constexpr uint32_t layout[] = {
		sizeof(ggf_gemm_desc), AT(struct_size), AT(abi_version), AT(ggml_type), AT(path), AT(m), AT(n), AT(k),
		AT(weights), AT(weight_bytes), AT(x), AT(x_bytes), AT(x_stride), AT(y), AT(y_bytes), AT(y_stride),
		AT(token_scales), AT(token_scale_bytes), AT(x_dtype), AT(y_dtype), sizeof(ggf_workspace)};
	constexpr uint32_t count = sizeof layout / sizeof layout[0];
	for (uint32_t i = 0; out != nullptr && i < count && i < capacity; ++i) out[i] = layout[i];
	return count;
}

ggf_status ggf_validate(const ggf_gemm_desc* d) {
	ggf_workspace need{};
	if (const ggf_status status = check_geometry(d, &need); status != GGF_OK) return status;
	const int64_t x_item = dtype_bytes(d->x_dtype), y_item = dtype_bytes(d->y_dtype);
	if (x_item == 0 || y_item == 0) return GGF_ERR_DTYPE;
	if (d->x_stride < d->k || d->y_stride < d->n) return GGF_ERR_STRIDE;
	int64_t x_span = 0, y_span = 0;
	if (!span_bytes(d->m, d->k, d->x_stride, x_item, &x_span) || !span_bytes(d->m, d->n, d->y_stride, y_item, &y_span))
		return GGF_ERR_OVERFLOW;
	const bool scaled = d->path != GGF_PATH_FP16_ACC;
	if (!d->weights || !d->x || !d->y || (scaled && !d->token_scales)) return GGF_ERR_NULL_POINTER;
	if (misaligned(d->weights, 4) || misaligned(d->x, x_item) || misaligned(d->y, y_item) ||
		(scaled && misaligned(d->token_scales, 4)))
		return GGF_ERR_POINTER_ALIGNMENT;
	if (d->weight_bytes != need.encoded_weight_bytes) return GGF_ERR_WEIGHT_BYTES;
	if (d->x_bytes < uint64_t(x_span)) return GGF_ERR_X_BYTES;
	if (d->y_bytes < uint64_t(y_span)) return GGF_ERR_Y_BYTES;
	if (scaled && d->token_scale_bytes < need.caller_token_scale_bytes) return GGF_ERR_TOKEN_SCALE_BYTES;
	return GGF_OK;
}

ggf_status ggf_workspace_query(const ggf_gemm_desc* d, ggf_workspace* out) {
	return out == nullptr ? GGF_ERR_NULL_POINTER : check_geometry(d, out);
}

}
