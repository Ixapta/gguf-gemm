/* Plain-C ABI of the fused GGUF GEMM. Y (M x N) = X (M x K) * dequant(W)^T, with W stored as N rows of K weights.
 *
 * All buffers are caller-owned. Strides count elements. Nothing here allocates. */
#ifndef GGF_GEMM_H
#define GGF_GEMM_H

#include <stdint.h>

#define GGF_ABI_VERSION 1u
#define GGF_API __attribute__((visibility("default")))
#ifdef __cplusplus
extern "C" {
#endif

enum { GGF_TYPE_Q8_0 = 8, GGF_TYPE_Q4_K = 12, GGF_TYPE_Q5_K = 13, GGF_TYPE_Q6_K = 14 };
enum { GGF_PATH_FP16_ACC = 0, GGF_PATH_W4A8_INT8 = 1, GGF_PATH_W4A8_FP8 = 2 };
enum { GGF_DTYPE_F32 = 0, GGF_DTYPE_F16 = 1 };

/* Append only: bindings rely on this order. */
typedef enum ggf_status {
	GGF_OK = 0,
	GGF_ERR_NULL_POINTER,
	GGF_ERR_STRUCT_SIZE,
	GGF_ERR_ABI_VERSION,
	GGF_ERR_TYPE,
	GGF_ERR_PATH,
	GGF_ERR_UNSUPPORTED, /* type and path do not combine on this target */
	GGF_ERR_SHAPE,
	GGF_ERR_K_ALIGNMENT,
	GGF_ERR_OVERFLOW,
	GGF_ERR_DTYPE,
	GGF_ERR_STRIDE,
	GGF_ERR_POINTER_ALIGNMENT,
	GGF_ERR_WEIGHT_BYTES,
	GGF_ERR_X_BYTES,
	GGF_ERR_Y_BYTES,
	GGF_ERR_TOKEN_SCALE_BYTES,
	GGF_ERR_NUMERIC_RANGE, /* host only: non-finite input or result, Y is unusable */
	GGF_ERR_DEVICE
} ggf_status;

typedef struct ggf_gemm_desc {
	uint32_t struct_size;
	uint32_t abi_version;
	int32_t ggml_type;
	int32_t path;
	int64_t m, n, k;
	const void* weights; /* encoded blocks, 4-byte aligned */
	uint64_t weight_bytes;
	const void* x;
	uint64_t x_bytes;
	int64_t x_stride;
	void* y;
	uint64_t y_bytes;
	int64_t y_stride;
	float* token_scales; /* at least 4*M bytes on the W4A8 paths, ignored on FP16_ACC */
	uint64_t token_scale_bytes;
	int32_t x_dtype;
	int32_t y_dtype;
} ggf_gemm_desc;

typedef struct ggf_workspace {
	uint64_t temporary_dequant_bytes, internal_device_bytes, caller_token_scale_bytes, encoded_weight_bytes;
} ggf_workspace;

GGF_API uint32_t ggf_abi_version(void);
/* Writes sizeof(ggf_gemm_desc), its field offsets, then sizeof(ggf_workspace). Returns the full count. */
GGF_API uint32_t ggf_abi_layout(uint32_t* out, uint32_t capacity);
/* Neither this nor ggf_workspace_query dereferences a caller buffer. */
GGF_API ggf_status ggf_validate(const ggf_gemm_desc* desc);
GGF_API ggf_status ggf_workspace_query(const ggf_gemm_desc* desc, ggf_workspace* out);
/* Parity probe: one block to 256 floats (32 for Q8_0). The GEMM never calls it. */
GGF_API ggf_status ggf_decode_block(int32_t type, const void* block, uint64_t bytes, float* out, uint64_t count);
GGF_API ggf_status ggf_gemm_host(const ggf_gemm_desc* desc);
/* CUDA library only. Buffers are device pointers and stream is a cudaStream_t. Returns once work is queued. */
GGF_API ggf_status ggf_gemm_launch(const ggf_gemm_desc* desc, void* stream);

#ifdef __cplusplus
}
#endif
#endif
