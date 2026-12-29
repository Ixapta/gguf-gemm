"""Reference oracles for the two GEMM paths.

Path A (FP16-acc): Y = dequant(W) @ X^T, shape (N, M).
Path B (GGUF_KQuant_W4A8): Y[t, n], shape (M, N), from exact per-super-block integer sums.
W is N x K in encoded blocks and X is M x K in both paths.

``path_b_reference`` uses the shared codec. ``path_b_scalar`` parses raw bytes itself with Python
numbers only; the two share input checks but no decoding or arithmetic.
"""

from __future__ import annotations

import math
import struct
from bisect import bisect_left
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from gguf_gemm.gguf_layout import (
    Buffer, GgmlType, block_scales, decode_matrix, layout_for, unpack_blocks, validate_encoded,
)

PATH_B_SPEC_NAME = "GGUF_KQuant_W4A8"
PATH_B_SPEC_VERSION = 1
PATH_A_MAX_NORM_LINF = 2e-3
PATH_A_MIN_COS_SIM = 0.99999
PATH_B_MAX_NORM_LINF = 1e-4
MAX_FLUSH_INTERVAL = 256
# In 600 seeded probes fp16 accumulation broke the 2e-3 bound in 0% of cases at 32, 1-2% at 64 and 76-90% at 256.
PATH_A_FLUSH_INTERVAL = 32
INT8_ACT_MAX = 127
E4M3_ACT_MAX = 448
INT32_MAX = 2**31 - 1


class OracleInputError(ValueError):
    """Rejected oracle input."""


class ActivationShapeError(OracleInputError):
    """Not a non-empty M x K float matrix."""


class NonFiniteActivationError(OracleInputError):
    """NaN, infinity or fp32 overflow."""


class Fp16RangeError(OracleInputError):
    """A value leaves the finite fp16 range."""


class FlushIntervalError(OracleInputError):
    """Interval outside 1..256."""


def _check_activations(x: np.ndarray, row_len: int) -> np.ndarray:
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != row_len:
        raise ActivationShapeError(f"activations have shape {x.shape}, expected (M, {row_len}) with M >= 1")
    if not np.issubdtype(x.dtype, np.floating):
        raise ActivationShapeError(f"activations must be floating point, got {x.dtype}")
    if not np.isfinite(x).all() or np.abs(x).max() > np.finfo(np.float32).max:
        raise NonFiniteActivationError("activations must be finite in fp32")
    return x.astype(np.float32)


@dataclass(frozen=True)
class ErrorReport:
    norm_linf: float
    abs_linf: float
    cos_sim: float

    @property
    def passes_path_a(self) -> bool:
        return self.norm_linf <= PATH_A_MAX_NORM_LINF and self.cos_sim >= PATH_A_MIN_COS_SIM

    @property
    def passes_path_b(self) -> bool:
        return self.norm_linf <= PATH_B_MAX_NORM_LINF


def compare_outputs(y: np.ndarray, y_ref: np.ndarray) -> ErrorReport:
    """Normalized L_inf is max|Y - Yref| / max|Yref|, defined as 0 when both are all zero."""
    if y.shape != y_ref.shape or y.size == 0:
        raise OracleInputError(f"cannot compare shapes {y.shape} and {y_ref.shape}")
    a, b = y.astype(np.float64).ravel(), y_ref.astype(np.float64).ravel()
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return ErrorReport(math.inf, math.inf, 0.0)
    abs_linf, peak = float(np.abs(a - b).max()), float(np.abs(b).max())
    if abs_linf == 0.0:
        return ErrorReport(0.0, 0.0, 1.0)
    norms = math.sqrt(a @ a) * math.sqrt(b @ b)
    cos_sim = float(a @ b) / norms if norms > 0.0 else 0.0
    return ErrorReport(abs_linf / peak if peak > 0.0 else math.inf, abs_linf, cos_sim)


def path_a_reference(weights: Buffer, ggml_type: int, n_rows: int, row_len: int, x: np.ndarray) -> np.ndarray:
    """Y = dequant(W) @ X^T with fp32 weights and float64 accumulation. Returns (N, M)."""
    w = decode_matrix(weights, ggml_type, n_rows, row_len)
    return w.astype(np.float64) @ _check_activations(x, row_len).astype(np.float64).T


def path_a_candidate(
    weights: Buffer, ggml_type: int, n_rows: int, row_len: int, x: np.ndarray, flush_interval: int
) -> np.ndarray:
    """Emulate the device: fp16 operands, fp16 partials flushed to fp32 every ``flush_interval``.

    Products are added one at a time with one fp16 rounding each. Returns (N, M) in fp32.
    """
    if not 1 <= flush_interval <= MAX_FLUSH_INTERVAL:
        raise FlushIntervalError(f"flush interval {flush_interval} is outside 1..{MAX_FLUSH_INTERVAL}")
    w = decode_matrix(weights, ggml_type, n_rows, row_len)
    acts = _check_activations(x, row_len)
    fp16_max = np.finfo(np.float16).max
    if max(np.abs(w).max(), np.abs(acts).max()) > fp16_max:
        raise Fp16RangeError("a weight or activation does not fit in fp16")

    segments = -(-row_len // flush_interval)
    pad = ((0, 0), (0, segments * flush_interval - row_len))
    w16, x16 = (np.pad(v.astype(np.float16).astype(np.float32), pad) for v in (w, acts))
    partial = np.zeros((n_rows, len(acts), segments), dtype=np.float16)
    for step in range(flush_interval):
        wide = partial.astype(np.float32) + w16[:, None, step::flush_interval] * x16[None, :, step::flush_interval]
        if np.abs(wide).max() > fp16_max:
            raise Fp16RangeError("an fp16 partial sum overflowed; use a shorter flush interval")
        partial = wide.astype(np.float16)
    total = np.zeros((n_rows, len(acts)), dtype=np.float32)
    for segment in range(segments):
        total += partial[:, :, segment].astype(np.float32)
    return total


class PathBLane(StrEnum):
    INT8 = "int8"
    FP8 = "fp8_e4m3"


class PathBStatus(StrEnum):
    OK = "ok"
    UNSUPPORTED_FP8_CODES = "unsupported_fp8_codes"


# Only Q4_K has signed codes that are all exact E4M3 values.
FP8_TYPES: frozenset[GgmlType] = frozenset({GgmlType.Q4_K})


@dataclass(frozen=True)
class PathBResult:
    """``y`` is (M, N) fp32, ``token_scales`` is (M,) fp32, ``s``/``b`` are (M, N, super-blocks).

    ``s``/``b`` are int32 (INT8) or exact float64 (FP8). Arrays are None unless ``status`` is OK.
    """

    status: PathBStatus
    y: np.ndarray | None
    token_scales: np.ndarray | None
    s: np.ndarray | None
    b: np.ndarray | None


_UNSUPPORTED = PathBResult(PathBStatus.UNSUPPORTED_FP8_CODES, None, None, None, None)


# The 127 finite non-negative E4M3 values; the index is the 7-bit magnitude code.
E4M3_VALUES: tuple[float, ...] = tuple(
    math.ldexp(code & 7, -9) if code < 8 else math.ldexp(8 + (code & 7), (code >> 3) - 10) for code in range(127)
)


def _token_scales(x: np.ndarray, act_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Return s_x and x / s_x. A token whose s_x is 0 is treated as all-zero."""
    s_x = np.abs(x).max(axis=1) / np.float32(act_max)
    scaled = np.where(s_x[:, None] > 0, x, np.float32(0)) / np.where(s_x > 0, s_x, np.float32(1))[:, None]
    return s_x, scaled


def quantize_int8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s_x, scaled = _token_scales(x, INT8_ACT_MAX)
    return s_x, np.clip(np.rint(scaled), -INT8_ACT_MAX, INT8_ACT_MAX).astype(np.int64)


def quantize_e4m3(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s_x, scaled = _token_scales(x, E4M3_ACT_MAX)
    wide = scaled.astype(np.float64)
    exponent = np.maximum(np.frexp(np.abs(wide))[1] - 1, -6)
    quantum = np.ldexp(1.0, exponent - 3)
    return s_x, np.clip(np.rint(wide / quantum) * quantum, -E4M3_ACT_MAX, E4M3_ACT_MAX)


_QUANTIZERS = {PathBLane.INT8: quantize_int8, PathBLane.FP8: quantize_e4m3}


def path_b_reference(
    weights: Buffer, ggml_type: int, n_rows: int, row_len: int, x: np.ndarray, lane: PathBLane
) -> PathBResult:
    """Vectorized Path B oracle, summing super-blocks in ascending order in fp32."""
    layout = layout_for(ggml_type)
    raw = validate_encoded(weights, ggml_type, n_rows, row_len)
    acts = _check_activations(x, row_len)
    if lane is PathBLane.FP8 and layout.ggml_type not in FP8_TYPES:
        return _UNSUPPORTED
    fields = unpack_blocks(raw, ggml_type)
    d, dmin = (values.reshape(n_rows, -1) for values in block_scales(fields))
    s_x, a = _QUANTIZERS[lane](acts)
    grid = (-1, row_len // layout.block_weights, layout.sub_blocks)
    a_sub = a.reshape(*grid, layout.sub_weights)
    # Weights keep the activation dtype: int64 on the INT8 lane, exact float64 on the FP8 lane.
    q_sub = (fields.codes - layout.code_offset).astype(a.dtype).reshape(*grid, layout.sub_weights)
    dots = np.einsum("tbjw,nbjw->tnbj", a_sub, q_sub)
    s = np.einsum("tnbj,nbj->tnb", dots, fields.scales.astype(a.dtype).reshape(grid))
    b = np.einsum("tbj,nbj->tnb", a_sub.sum(axis=3), fields.mins.astype(a.dtype).reshape(grid))
    terms = d * s.astype(np.float32) - dmin * b.astype(np.float32)
    acc = np.zeros(terms.shape[:2], dtype=np.float32)
    for block in range(terms.shape[2]):
        acc += terms[:, :, block]
    # worst_case_sums proves that the int32 narrowing is lossless for every format.
    out_dtype = np.int32 if lane is PathBLane.INT8 else np.float64
    return PathBResult(PathBStatus.OK, s_x[:, None] * acc, s_x, s.astype(out_dtype), b.astype(out_dtype))


@dataclass(frozen=True)
class WorstCaseSums:
    """Largest |S| and |B| of one super-block."""

    s_abs: int
    b_abs: int

    @property
    def fits_int32(self) -> bool:
        return max(self.s_abs, self.b_abs) <= INT32_MAX


def worst_case_sums(ggml_type: int) -> WorstCaseSums:
    layout = layout_for(ggml_type)
    code = max(abs(bound - layout.code_offset) for bound in layout.code_range)
    scale = max(abs(bound) for bound in layout.scale_range)
    act_sum = layout.block_weights * INT8_ACT_MAX
    return WorstCaseSums(act_sum * scale * code, act_sum * layout.min_range[1])


# Independent scalar oracle: struct, Python ints and Python floats only.


@dataclass(frozen=True)
class ScalarBlock:
    d: float
    dmin: float
    scales: tuple[int, ...]
    mins: tuple[int, ...]
    codes: tuple[int, ...]


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _scalar_scale_min(p: bytes) -> tuple[tuple[int, ...], tuple[int, ...]]:
    scales = [p[j] & 63 for j in range(4)]
    mins = [p[j + 4] & 63 for j in range(4)]
    for j in range(4, 8):
        scales.append((p[j + 4] & 15) | ((p[j - 4] >> 6) << 4))
        mins.append((p[j + 4] >> 4) | ((p[j] >> 6) << 4))
    return tuple(scales), tuple(mins)


def _scalar_nibbles(qs: bytes) -> tuple[int, ...]:
    return tuple((qs[i // 64 * 32 + i % 32] >> (i % 64 // 32 * 4)) & 15 for i in range(256))


def _scalar_q4(raw: bytes) -> ScalarBlock:
    d, dmin, packed, qs = struct.unpack("<ee12s128s", raw)
    return ScalarBlock(d, dmin, *_scalar_scale_min(packed), _scalar_nibbles(qs))


def _scalar_q5(raw: bytes) -> ScalarBlock:
    d, dmin, packed, qh, qs = struct.unpack("<ee12s32s128s", raw)
    codes = tuple(low + 16 * ((qh[i % 32] >> (i // 32)) & 1) for i, low in enumerate(_scalar_nibbles(qs)))
    return ScalarBlock(d, dmin, *_scalar_scale_min(packed), codes)


def _scalar_q6(raw: bytes) -> ScalarBlock:
    unpacked = struct.unpack("<128s64s16be", raw)
    ql, qh, scales, d = unpacked[0], unpacked[1], unpacked[2:18], unpacked[18]
    codes = []
    for i in range(256):
        half, group, lane = i // 128, i % 128 // 32, i % 32
        low = (ql[64 * half + 32 * (group % 2) + lane] >> (4 * (group // 2))) & 15
        codes.append(low + 16 * ((qh[32 * half + lane] >> (2 * group)) & 3) - 32)
    return ScalarBlock(d, 0.0, scales, (0,) * 16, tuple(codes))


def _scalar_q8(raw: bytes) -> ScalarBlock:
    unpacked = struct.unpack("<e32b", raw)
    return ScalarBlock(unpacked[0], 0.0, (1,), (0,), unpacked[1:])


_SCALAR_PARSERS = {
    GgmlType.Q4_K: (144, _scalar_q4), GgmlType.Q5_K: (176, _scalar_q5),
    GgmlType.Q6_K: (210, _scalar_q6), GgmlType.Q8_0: (34, _scalar_q8),
}


def scalar_decode(raw: bytes, ggml_type: GgmlType) -> list[float]:
    """Decode one block without using the shared codec."""
    block = _SCALAR_PARSERS[ggml_type][1](raw)
    width = len(block.codes) // len(block.scales)
    return [
        _f32(block.d * block.scales[i // width] * code - block.dmin * block.mins[i // width])
        for i, code in enumerate(block.codes)
    ]


def _scalar_int8(ratio: float) -> int:
    return max(-127, min(127, round(ratio)))


def _scalar_e4m3(ratio: float) -> float:
    table = E4M3_VALUES
    size = min(abs(ratio), table[-1])
    upper = bisect_left(table, size)
    lower = max(upper - 1, 0)
    below, above = size - table[lower], table[upper] - size
    nearest = upper if above < below or (above == below and upper % 2 == 0) else lower
    return math.copysign(table[nearest], ratio)


_SCALAR_LANES = {PathBLane.INT8: (127, _scalar_int8, np.int32), PathBLane.FP8: (448, _scalar_e4m3, np.float64)}


def path_b_scalar(
    weights: bytes, ggml_type: GgmlType, n_rows: int, row_len: int, x: np.ndarray, lane: PathBLane
) -> PathBResult:
    """Scalar loop Path B oracle, meant for small M and N."""
    validate_encoded(weights, ggml_type, n_rows, row_len)
    tokens = _check_activations(x, row_len).tolist()
    if lane is PathBLane.FP8 and ggml_type is not GgmlType.Q4_K:
        return _UNSUPPORTED
    act_max, quantize, out_dtype = _SCALAR_LANES[lane]
    size, parse = _SCALAR_PARSERS[ggml_type]
    parsed = [parse(weights[at : at + size]) for at in range(0, len(weights), size)]
    per_row = len(parsed) // n_rows
    y_all, scale_all, s_all, b_all = [], [], [], []
    for token in tokens:
        s_x = _f32(max(abs(value) for value in token) / act_max)
        acts = [quantize(_f32(value / s_x)) for value in token] if s_x > 0 else [0] * row_len
        scale_all.append(s_x)
        for row in range(n_rows):
            acc = 0.0
            for index in range(per_row):
                block = parsed[row * per_row + index]
                count = len(block.codes)
                width = count // len(block.scales)
                window = acts[index * count : (index + 1) * count]
                s_sum = b_sum = 0
                for j, (scale, minimum) in enumerate(zip(block.scales, block.mins, strict=True)):
                    part = window[j * width : (j + 1) * width]
                    codes = block.codes[j * width : (j + 1) * width]
                    s_sum += scale * sum(q * a for q, a in zip(codes, part, strict=True))
                    b_sum += minimum * sum(part)
                term = _f32(_f32(block.d * _f32(s_sum)) - _f32(block.dmin * _f32(b_sum)))
                acc = _f32(acc + term)
                s_all.append(s_sum)
                b_all.append(b_sum)
            y_all.append(_f32(s_x * acc))
    y = np.array(y_all, dtype=np.float32).reshape(-1, n_rows)
    s, b = (np.array(sums, dtype=out_dtype).reshape(-1, n_rows, per_row) for sums in (s_all, b_all))
    return PathBResult(PathBStatus.OK, y, np.array(scale_all, dtype=np.float32), s, b)
