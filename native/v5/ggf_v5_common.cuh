// Planning, decoders and tile GEMM of both v5 paths.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 860)
#error "ggf_v5 needs sm_86 or newer"
#endif
#define GGF_DEV __device__ __forceinline__
#define GGF_CONST __host__ __device__ constexpr
#define GGF_BY_TYPE(type, f, IoT) \
	(type == TYPE_Q4_K ? f<TYPE_Q4_K, IoT> : type == TYPE_Q6_K ? f<TYPE_Q6_K, IoT> : f<TYPE_Q8_0, IoT>)

namespace ggf_v5 {

using u8 = uint8_t;
using u32 = uint32_t;
using i64 = int64_t;

constexpr int PATH_FP16_TC = 0, PATH_INT8_BAND = 2, PATH_OUTLIER_SAFE = 5;
constexpr int TYPE_Q8_0 = 8, TYPE_Q4_K = 12, TYPE_Q6_K = 14;
constexpr int MAX_OUTLIERS = 64;
enum Status { OK = 0, BAD_SHAPE = -1, BAD_TYPE = -2, BAD_WORKSPACE = -3, BAD_POINTER = -4, CUDA_FAILED = -5, BAD_PATH = -6 };

// Y[M,N] = X[M,K] @ W[N,K]^T. Pointers after Y lie in the workspace.
template <class IoT>
struct JobT {
	i64 M, N, K;
	const u8* W;
	const IoT* X;
	IoT* Y;
	u8* Xq;
	float *scales_m, *scales_n, *col_rms, *col_max;
	uint16_t* keep;  // 0 for outlier channels, else 0xFFFF
	int *outlier_count, *outlier_cols;  // cols holds up to MAX_OUTLIERS
	int group_m;
};
using Job = JobT<__half>;
using JobBf16 = JobT<__nv_bfloat16>;

template <class IoT>
using IoPair = std::conditional_t<std::is_same_v<IoT, __nv_bfloat16>, __nv_bfloat162, __half2>;

GGF_DEV float to_float(__half x) { return __half2float(x); }
GGF_DEV float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
template <class IoT>
GGF_DEV IoT from_float(float x) {
	if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return __float2bfloat16_rn(x);
	else return __float2half_rn(x);
}

// Bytes of 256 weights, encoded and staged at 16 B alignment.
GGF_CONST int sb_bytes(int type) { return type == TYPE_Q4_K ? 144 : type == TYPE_Q6_K ? 210 : type == TYPE_Q8_0 ? 272 : 0; }
GGF_CONST int staged_bytes(int type) { return type == TYPE_Q6_K ? 240 : sb_bytes(type); }
constexpr int B_OFFSET = 32768, W_OFFSET = B_OFFSET + 16384, C_STRIDE = 136;

struct Device { int l2_bytes, sm_count, id; };

// Queried again only when the thread changes its device.
inline Device query_device() {
	thread_local static int cached_dev = -1;
	thread_local static Device info = {6 << 20, 82, 0};
	int dev = 0;
	cudaGetDevice(&dev);
	if (dev != cached_dev) {
		int l2 = 0, sms = 0;
		cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
		cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
		info = {l2 > 0 ? l2 : 6 << 20, sms > 0 ? sms : 64, dev};
		cached_dev = dev;
	}
	return info;
}

// Half of L2, but at least two waves of tiles.
inline i64 dynamic_m_band(i64 N, i64 K, const Device& dev) {
	i64 half_l2 = max(dev.l2_bytes / 2, 2 << 20);
	i64 l2_rows = (half_l2 / K) & ~i64(255), grid_n = (N + 127) / 128;
	i64 sm_rows = (2 * dev.sm_count + grid_n - 1) / grid_n * 256;
	return min(max(l2_rows, sm_rows), i64(2048));
}

// Tile rows whose slice of X fits half of L2.
inline int dynamic_group_m(i64 K, int elem_bytes, const Device& dev) {
	i64 g = dev.l2_bytes / 2 / (256 * K * elem_bytes);
	return g < 1 ? 1 : g > 8 ? 8 : int(g);
}

template <class T>
GGF_DEV T load(const void* p) {
	return *(const T*)p;
}
template <class To, class From>
GGF_DEV To bits(const From& v) {
	return load<To>(&v);
}

GGF_DEV u32 smem_u32addr(const void* p) { return u32(__cvta_generic_to_shared(p)); }
GGF_DEV void cp_async16_cg(void* dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32addr(dst)), "l"(src));
}
// Fills dst with zeros when src is not valid.
GGF_DEV void cp_async16_cg_zero(void* dst, const void* src, bool valid) {
	int src_size = valid ? 16 : 0;
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32addr(dst)), "l"(src), "r"(src_size));
}
GGF_DEV void cp_async_commit() { asm volatile("cp.async.commit_group;" ::); }
GGF_DEV void cp_async_wait() { asm volatile("cp.async.wait_group 0;" ::); }
GGF_DEV void ldmatrix_x4(u32* r, const void* p) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
				 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32addr(p)));
}
#define GGF_MMA(AccT, Bf16, REG, OP) \
	GGF_DEV void mma(AccT* c, const u32* a, const u32* b, std::bool_constant<Bf16>) { \
		asm volatile(OP " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
					 : REG(c[0]), REG(c[1]), REG(c[2]), REG(c[3]) \
					 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); \
	}
GGF_MMA(float, false, "+f", "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32")
GGF_MMA(float, true, "+f", "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
GGF_MMA(int, false, "+r", "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")

template <int Type>
__host__ GGF_DEV const u8* superblock(const u8* W, i64 K, i64 row, i64 k) {
	return W + (row * (K / 256) + k / 256) * sb_bytes(Type);
}
GGF_DEV int misalign16(const void* p) { return int((uintptr_t)(p) & 15); }
// Staged Q6_K rows keep the misalignment they have in global memory.
GGF_DEV int q6k_head_off(const u8* W, i64 K, i64 row, i64 sb_k_off) {
	return misalign16(superblock<TYPE_Q6_K>(W, K, row, sb_k_off));
}
GGF_DEV float load_half(const u8* p) { return __half2float(load<__half>(p)); }

GGF_DEV void q4k_sub_sc_mn(const u8* sc_ptr, int sub, int& sc, int& mn) {
	if (sub < 4) {
		sc = sc_ptr[sub] & 63, mn = sc_ptr[sub + 4] & 63;
	} else {
		sc = (sc_ptr[sub + 4] & 15) | (sc_ptr[sub - 4] >> 6 << 4);
		mn = (sc_ptr[sub + 4] >> 4) | (sc_ptr[sub] >> 6 << 4);
	}
}

// Weight i of a superblock in global memory.
template <int Type>
GGF_DEV float decode_weight(const u8* sb, int i) {
	int seg32 = i >> 5;
	if constexpr (Type == TYPE_Q4_K) {
		int sc, mn, code = (sb[16 + (i >> 6) * 32 + (i & 31)] >> (seg32 & 1) * 4) & 15;
		q4k_sub_sc_mn(sb + 4, seg32, sc, mn);
		return load_half(sb) * float(sc) * float(code) - load_half(sb + 2) * float(mn);
	} else if constexpr (Type == TYPE_Q6_K) {
		int low = (sb[(i >> 7) * 64 + (i & 63)] >> (seg32 & 2) * 2) & 15;
		int high = (sb[128 + (i >> 7) * 32 + (i & 31)] >> (seg32 & 3) * 2) & 3;
		return load_half(sb + 208) * float(int8_t(sb[192 + (i >> 4)])) * float(low + high * 16 - 32);
	} else {
		return load_half(sb + seg32 * 34) * float(int8_t(sb[seg32 * 34 + 2 + (i & 31)]));
	}
}

template <int Type>
constexpr u32 MASK = Type == TYPE_Q4_K ? 15 : Type == TYPE_Q6_K ? 63 : 255;
template <int Type>
constexpr u32 FLIP = Type == TYPE_Q8_0 ? 128 : 0;

// Unaligned 16 B of smem. Also touches the 4 B after them.
GGF_DEV void load_u32x4(const u8* p, u32 (&w)[4]) {
	int at = misalign16(p) & 3;
	const u32* base = (const u32*)(p - at);
#pragma unroll
	for (int i = 0; i < 4; ++i) w[i] = __funnelshift_r(base[i], base[i + 1], at * 8);
}

// Sixteen staged weights: scale * ((code & MASK) ^ FLIP) + shift.
template <int Type>
GGF_DEV void load_codes(const u8* sb, int seg32, int half16, u32 (&w)[4], float& scale, float& shift) {
	if constexpr (Type == TYPE_Q4_K) {
		int sc, mn, bit = (seg32 & 1) * 4;
		q4k_sub_sc_mn(sb + 4, seg32, sc, mn);
		uint4 v = load<uint4>(sb + 16 + (seg32 >> 1) * 32 + half16 * 16);
		w[0] = v.x >> bit, w[1] = v.y >> bit, w[2] = v.z >> bit, w[3] = v.w >> bit;
		scale = load_half(sb) * float(sc), shift = -load_half(sb + 2) * float(mn);
	} else if constexpr (Type == TYPE_Q6_K) {
		u32 high[4];
		load_u32x4(sb + 64 * (seg32 >> 2) + 32 * (seg32 & 1) + half16 * 16, w);
		load_u32x4(sb + 128 + 32 * (seg32 >> 2) + half16 * 16, high);
#pragma unroll
		for (int i = 0; i < 4; ++i)
			w[i] = ((w[i] >> (seg32 & 2) * 2) & 0x0F0F0F0Fu) | (((high[i] >> (seg32 & 3) * 2) & 0x03030303u) << 4);
		scale = load_half(sb + 208) * float(int8_t(sb[192 + seg32 * 2 + half16])), shift = -32.0f * scale;
	} else {
		load_u32x4(sb + seg32 * 34 + 2 + half16 * 16, w);
		scale = load_half(sb + seg32 * 34), shift = -128.0f * scale;
	}
}

// Plants two codes in the mantissa of 1024, then subtracts it and the zero point.
template <int Type, u32 Pick>
GGF_DEV u32 codes_to_half2(u32 codes, __half2 scale, __half2 shift) {
	constexpr u32 PAIR = 0x10001, MAGIC = 0x6400 | FLIP<Type>, LUT = Type == TYPE_Q8_0 ? 0x6A : 0xEA;
	constexpr u32 ZERO = Type == TYPE_Q6_K ? 0x6420 : MAGIC;
	u32 t, v;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(t) : "r"(codes), "n"(Pick));
	asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(v) : "r"(t), "n"(MASK<Type> * PAIR), "n"(MAGIC * PAIR), "n"(LUT));
	__half2 q = __hsub2(bits<__half2>(v), bits<__half2>(ZERO * PAIR));
	return bits<u32>(Type == TYPE_Q4_K ? __hfma2(q, scale, shift) : __hmul2(q, scale));
}

template <int Type>
GGF_DEV void decode_16_to_fp16(const u8* raw_row, int head_off, int seg32, int half16, uint4& out0, uint4& out1) {
	u32 w[4];
	float scale, shift;
	load_codes<Type>(raw_row + head_off, seg32, half16, w, scale, shift);
	__half2 sc = __float2half2_rn(scale), sh = __float2half2_rn(shift);
	auto lo = [&](u32 codes) { return codes_to_half2<Type, 0x4140>(codes, sc, sh); };
	auto hi = [&](u32 codes) { return codes_to_half2<Type, 0x4342>(codes, sc, sh); };
	out0 = {lo(w[0]), hi(w[0]), lo(w[1]), hi(w[1])};
	out1 = {lo(w[2]), hi(w[2]), lo(w[3]), hi(w[3])};
}

template <int Type>
GGF_DEV void decode_16_to_bf16(const u8* raw_row, int head_off, int seg32, int half16, uint4& out0, uint4& out1) {
	u32 w[4];
	float scale, shift;
	load_codes<Type>(raw_row + head_off, seg32, half16, w, scale, shift);
	auto decode = [&](u32 code) { return fmaf(float((code & MASK<Type>) ^ FLIP<Type>), scale, shift); };
	auto pair = [&](u32 codes) {
		return bits<u32>(__float22bfloat162_rn(make_float2(decode(codes), decode(codes >> 8))));
	};
	out0 = {pair(w[0]), pair(w[0] >> 16), pair(w[1]), pair(w[1] >> 16)};
	out1 = {pair(w[2]), pair(w[2] >> 16), pair(w[3]), pair(w[3] >> 16)};
}

// (code * mul + bias) >> 8, two lanes per mad.
template <int Type>
GGF_DEV uint4 decode_16_to_s8(const u8* raw_row, int head_off, int seg32, int half16, float inv_sw) {
	u32 w[4];
	float scale, shift;
	load_codes<Type>(raw_row + head_off, seg32, half16, w, scale, shift);
	int mul = __float2int_rn(256.0f * (scale * inv_sw));
	u32 bias2 = (u32(__float2int_rn(256.0f * (shift * inv_sw)) + 128) & 0xFFFF) * 0x10001;
	auto mad = [&](u32 codes) {
		u32 r;
		asm("mad.lo.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(codes & (MASK<Type> * 0x10001)), "r"(mul), "r"(bias2));
		return r;
	};
	auto cvt = [&](u32 codes) {
		u32 r;
		codes ^= FLIP<Type> * 0x01010101;
		asm("prmt.b32 %0, %1, %2, 0x7351;" : "=r"(r) : "r"(mad(codes)), "r"(mad(codes >> 8)));
		return r;
	};
	return {cvt(w[0]), cvt(w[1]), cvt(w[2]), cvt(w[3])};
}

// Stages one superblock of 128 rows. Rows past N become zero, nothing past W_end is read.
template <int Type>
GGF_DEV void load_sb_W_async(u8* __restrict__ w_smem, const u8* __restrict__ W_global, const u8* __restrict__ W_end,
							 i64 N, i64 K, i64 n_base, i64 sb_k_off, int tid) {
	constexpr int UNITS = staged_bytes(Type) / 16;
	// Hides tid from hoisting. Row addresses kept across the K loop would cost 30 registers.
	asm volatile("" : "+r"(tid));
#pragma unroll
	for (int idx = tid; idx < 128 * UNITS; idx += 256) {
		int r = idx / UNITS, u = idx - r * UNITS;
		bool valid = n_base + r < N;
		const u8* src = superblock<Type>(W_global, K, n_base + r, sb_k_off) + u * 16;
		uint4* dst = (uint4*)w_smem + idx;
		if constexpr (Type != TYPE_Q6_K) {
			cp_async16_cg_zero(dst, src, valid);
		} else if (!valid) {
			*dst = make_uint4(0, 0, 0, 0);
		} else {
			src -= misalign16(src);
			if (src + 16 <= W_end) cp_async16_cg(dst, src);
			else
				for (int b = 0; b < 16; ++b) ((u8*)dst)[b] = src + b < W_end ? src[b] : 0;
		}
	}
}

// Full-width tiles pass through smem in two halves, so that Y sees whole uint4 stores.
template <class AccT, bool HasScales, class OutT = __half>
GGF_DEV void store_epilogue_256x128(u8* dyn_smem, AccT (&acc)[4][8][4], OutT* __restrict__ Y, i64 M, i64 N,
									i64 m_base, i64 n_base, const float* __restrict__ scales_m,
									const float* __restrict__ scales_n, int tid, int warp_m, int warp_n, int lane_id) {
	int g = lane_id >> 2, col0 = warp_n * 64 + 2 * (lane_id & 3), cols = int(min(N - n_base, i64(128)));
	const float* sn = scales_n + n_base + col0;
	float sw[8][2];
#pragma unroll
	for (int i = 0; i < 16; ++i) {
		int c = (i >> 1) * 8 + (i & 1);
		sw[i >> 1][i & 1] = !HasScales ? 1.0f : col0 + c < cols ? sn[c] : 0.0f;
	}
	auto row_scale = [&](i64 m) { return !HasScales ? 1.0f : m < M ? scales_m[m] : 0.0f; };
	auto pair = [&](const AccT* c, float sx, int ni) {
		float2 v = make_float2(float(c[0]) * (sx * sw[ni][0]), float(c[1]) * (sx * sw[ni][1]));
		if constexpr (std::is_same_v<OutT, __nv_bfloat16>) return __float22bfloat162_rn(v);
		else return __float22half2_rn(v);
	};
	if ((N & 7) == 0 && cols == 128) {
		auto C_smem = (OutT(*)[C_STRIDE])dyn_smem;
#pragma unroll
		for (int hp = 0; hp < 2; ++hp) {
			__syncthreads();
#pragma unroll
			for (int mi_loc = 0; mi_loc < 2; ++mi_loc) {
				int mi = hp * 2 + mi_loc, sr0 = warp_m * 32 + mi_loc * 16 + g;
				i64 m0 = m_base + warp_m * 64 + mi * 16 + g;
				float sx0 = row_scale(m0), sx1 = row_scale(m0 + 8);
#pragma unroll
				for (int ni = 0; ni < 8; ++ni) {
					*(IoPair<OutT>*)&C_smem[sr0][col0 + ni * 8] = pair(acc[mi][ni], sx0, ni);
					*(IoPair<OutT>*)&C_smem[sr0 + 8][col0 + ni * 8] = pair(acc[mi][ni] + 2, sx1, ni);
				}
			}
			__syncthreads();
#pragma unroll
			for (int r_it = 0; r_it < 8; ++r_it) {
				int sr = (tid >> 4) + r_it * 16, sc = (tid & 15) * 8;
				i64 gm = m_base + (sr >> 5) * 64 + hp * 32 + (sr & 31);
				if (gm < M) *(uint4*)(Y + gm * N + n_base + sc) = load<uint4>(&C_smem[sr][sc]);
			}
		}
		return;
	}
#pragma unroll
	for (int i = 0; i < 8; ++i) {
		i64 m = m_base + warp_m * 64 + i * 8 + g;
		if (m >= M) break;
		float sx = row_scale(m);
#pragma unroll
		for (int ni = 0; ni < 8; ++ni) {
			int c0 = col0 + ni * 8;
			if (c0 >= cols) break;
			auto v = pair(acc[i >> 1][ni] + (i & 1) * 2, sx, ni);
			OutT* out = Y + m * N + n_base + c0;
			if (c0 + 1 < cols && (N & 1) == 0) {
				*(IoPair<OutT>*)out = v;
			} else {
				out[0] = v.x;
				if (c0 + 1 < cols) out[1] = v.y;
			}
		}
	}
}

// Inputs past M or N are staged as zero, their outputs are never stored.
template <int Type, bool Int8, class IoT = __half>
GGF_DEV void gemm_tile(i64 M, i64 N, i64 K, int group_m, const u8* __restrict__ W, const u8* __restrict__ W_end,
					   const u8* __restrict__ X_ptr, IoT* __restrict__ Y, const float* __restrict__ scales_m,
					   const float* __restrict__ scales_n) {
	extern __shared__ __align__(16) u8 dyn_smem[];
	constexpr int BK = Int8 ? 64 : 32;
	constexpr bool Bf16 = !Int8 && std::is_same_v<IoT, __nv_bfloat16>;
	using AccT = std::conditional_t<Int8, int, float>;
	// Groups of group_m tile rows share their slice of X in L2.
	int group_tiles = group_m * int((N + 127) / 128), group = blockIdx.x / group_tiles, i = blockIdx.x % group_tiles;
	int first = group * group_m, rows = min(int((M + 255) / 256) - first, group_m);
	i64 m_base = i64(first + i % rows) * 256, n_base = i64(i / rows) * 128;
	auto A_smem = (uint4(*)[256][4])dyn_smem;
	auto B_smem = (uint4(*)[128][4])(dyn_smem + B_OFFSET);
	u8* W_raw = dyn_smem + W_OFFSET;
	int tid = threadIdx.x, lane_id = tid & 31, warp_m = tid >> 6, warp_n = (tid >> 5) & 1;
	// uint4 offsets into one stage. Chunks are swizzled by row to avoid bank conflicts in ldmatrix.
	int a_row0 = tid >> 2, a_chk = tid & 3, a_dst = a_row0 * 4 + (a_chk ^ ((a_row0 >> 1) & 3));
	int b_row = tid >> 1, b_half = tid & 1, b_dst = b_row * 4 + ((2 * b_half) ^ ((b_row >> 1) & 3));
	int swz = (lane_id >> 1) & 3, a_ld = (warp_m * 64 + (lane_id & 15)) * 4 + ((lane_id >> 4) ^ swz);
	int b_ld = (warp_n * 64 + (lane_id >> 4) * 8 + (lane_id & 7)) * 4 + (((lane_id >> 3) & 1) ^ swz);
	// Pins each offset to one register, instead of parts that are combined in the K loop.
	asm volatile("" : "+r"(a_dst), "+r"(b_dst), "+r"(a_ld), "+r"(b_ld));
	i64 gn = n_base + b_row;
	float inv_sw = Int8 && gn < N && scales_n[gn] > 0.0f ? 1.0f / scales_n[gn] : 0.0f;

	const u8* a_src = X_ptr + (m_base + a_row0) * K * (64 / BK) + a_chk * 16;
	int m_left = int(min(M - m_base, i64(256)));
	auto issue_A = [&](int stage, i64 k_off) {
#pragma unroll
		for (int i = 0; i < 4; ++i)
			cp_async16_cg_zero(A_smem[stage][i * 64] + a_dst, a_src + (i * 64 * K + k_off) * (64 / BK),
							   a_row0 + i * 64 < m_left);
	};
	auto decode_B = [&](int stage, int sub, i64 sb_k_off) {
		uint4 *c0 = B_smem[stage][0] + b_dst, *c1 = B_smem[stage][0] + (b_dst ^ 1);
		if (gn >= N) {
			*c0 = *c1 = make_uint4(0, 0, 0, 0);
			return;
		}
		const u8* raw_row = W_raw + b_row * staged_bytes(Type);
		int head_off = Type == TYPE_Q6_K ? q6k_head_off(W, K, gn, sb_k_off) : 0;
		uint4 v0, v1;
		if constexpr (Int8) {
			v0 = decode_16_to_s8<Type>(raw_row, head_off, sub * 2 + b_half, 0, inv_sw);
			v1 = decode_16_to_s8<Type>(raw_row, head_off, sub * 2 + b_half, 1, inv_sw);
		} else if constexpr (Bf16) {
			decode_16_to_bf16<Type>(raw_row, head_off, sub, b_half, v0, v1);
		} else {
			decode_16_to_fp16<Type>(raw_row, head_off, sub, b_half, v0, v1);
		}
		*c0 = v0;
		*c1 = v1;
	};

	AccT acc[4][8][4];
#pragma unroll
	for (int i = 0; i < 128; ++i) acc[i >> 5][(i >> 2) & 7][i & 3] = 0;
	issue_A(0, 0);
	load_sb_W_async<Type>(W_raw, W, W_end, N, K, n_base, 0, tid);
	cp_async_commit();
	cp_async_wait();
	__syncthreads();
	decode_B(0, 0, 0);
	__syncthreads();
	for (int kt = 0, kts = int(K / BK); kt < kts; ++kt) {
		int cur = kt & 1, nxt = cur ^ 1, nxt_sub = (kt + 1) & (256 / BK - 1);
		i64 nxt_k = i64(kt + 1) * BK;
		if (kt + 1 < kts) {
			issue_A(nxt, nxt_k);
			cp_async_commit();
		}
#pragma unroll
		for (int ks = 0; ks < 2; ++ks) {
			u32 a_reg[4][4], b_reg[4][4];
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				ldmatrix_x4(a_reg[i], A_smem[cur][i * 16] + (a_ld ^ (2 * ks)));
				ldmatrix_x4(b_reg[i], B_smem[cur][i * 16] + (b_ld ^ (2 * ks)));
			}
#pragma unroll
			for (int mi = 0; mi < 4; ++mi)
#pragma unroll
				for (int ni = 0; ni < 8; ++ni)
					mma(acc[mi][ni], a_reg[mi], b_reg[ni >> 1] + (ni & 1) * 2, std::bool_constant<Bf16>{});
		}
		if (kt + 1 == kts) break;
		if (nxt_sub == 0) {
			load_sb_W_async<Type>(W_raw, W, W_end, N, K, n_base, nxt_k, tid);
			cp_async_commit();
			cp_async_wait();
			__syncthreads();
		}
		decode_B(nxt, nxt_sub, nxt_k & ~i64(255));
		cp_async_wait();
		__syncthreads();
	}
	store_epilogue_256x128<AccT, Int8>(dyn_smem, acc, Y, M, N, m_base, n_base, scales_m, scales_n, tid, warp_m, warp_n,
									   lane_id);
}

inline int cuda_status() { return cudaGetLastError() == cudaSuccess ? OK : CUDA_FAILED; }

template <int Type>
constexpr size_t SMEM_BYTES = W_OFFSET + 128 * staged_bytes(Type) + 16;

// Sizes the smem of Kernel once per device, sets group_m and returns the number of tiles.
template <int Type, auto Kernel, class IoT>
unsigned prepare_tiles(JobT<IoT>& j, int elem_bytes) {
	thread_local static int cfg_dev = -1;
	Device dev = query_device();
	if (dev.id != cfg_dev &&
		cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SMEM_BYTES<Type>)) == cudaSuccess)
		cfg_dev = dev.id;
	j.group_m = dynamic_group_m(j.K, elem_bytes, dev);
	return unsigned((j.M + 255) / 256 * ((j.N + 127) / 128));
}

int launch_path_a(int type, const Job& j, cudaStream_t st);
int launch_path_a_bf16(int type, const JobBf16& j, cudaStream_t st);

}
