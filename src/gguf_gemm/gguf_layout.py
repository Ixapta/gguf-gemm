"""Bit-accurate codec for ggml Q4_K, Q5_K, Q6_K and Q8_0 blocks, plus mixed-file dispatch.

All multi-byte fields are little-endian. Integer fields are handled in their stored form:
Q6_K codes stay in 0..63 and the offset of 32 is applied only when decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np

type Buffer = bytes | bytearray | memoryview | np.ndarray
type Parts = dict[str, np.ndarray]


class GgufLayoutError(ValueError):
    """Rejected layout input."""


class UnsupportedTypeError(GgufLayoutError):
    """No layout for the ggml type id."""


class BufferSizeError(GgufLayoutError):
    """Buffer length differs from the shape."""


class TruncatedBufferError(BufferSizeError):
    """Buffer is too short."""


class MisalignedRowError(GgufLayoutError):
    """Row is not a whole number of blocks."""


class FieldRangeError(GgufLayoutError):
    """Wrong field shape or bit width."""


class NonFiniteScaleError(GgufLayoutError):
    """A block scale is infinite or NaN."""


class GgmlType(IntEnum):
    F32 = 0
    F16 = 1
    Q8_0 = 8
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14


@dataclass(frozen=True)
class FieldSpec:
    name: str
    offset: int
    size: int


@dataclass(frozen=True)
class BlockLayout:
    ggml_type: GgmlType
    block_bytes: int
    block_weights: int
    sub_blocks: int
    fields: tuple[FieldSpec, ...]
    code_range: tuple[int, int]
    code_offset: int
    scale_range: tuple[int, int]
    min_range: tuple[int, int]

    @property
    def sub_weights(self) -> int:
        return self.block_weights // self.sub_blocks

    @property
    def has_min(self) -> bool:
        return self.min_range[1] > 0


def _fields(**offset_and_size: tuple[int, int]) -> tuple[FieldSpec, ...]:
    return tuple(FieldSpec(name, *span) for name, span in offset_and_size.items())


LAYOUTS: dict[GgmlType, BlockLayout] = {
    layout.ggml_type: layout
    for layout in (
        BlockLayout(
            GgmlType.Q4_K, 144, 256, 8, _fields(d=(0, 2), dmin=(2, 2), scales=(4, 12), qs=(16, 128)),
            code_range=(0, 15), code_offset=0, scale_range=(0, 63), min_range=(0, 63),
        ),
        BlockLayout(
            GgmlType.Q5_K, 176, 256, 8, _fields(d=(0, 2), dmin=(2, 2), scales=(4, 12), qh=(16, 32), qs=(48, 128)),
            code_range=(0, 31), code_offset=0, scale_range=(0, 63), min_range=(0, 63),
        ),
        BlockLayout(
            GgmlType.Q6_K, 210, 256, 16, _fields(ql=(0, 128), qh=(128, 64), scales=(192, 16), d=(208, 2)),
            code_range=(0, 63), code_offset=32, scale_range=(-128, 127), min_range=(0, 0),
        ),
        BlockLayout(
            GgmlType.Q8_0, 34, 32, 1, _fields(d=(0, 2), qs=(2, 32)),
            code_range=(-128, 127), code_offset=0, scale_range=(1, 1), min_range=(0, 0),
        ),
    )
}
UNQUANTIZED_DTYPES: dict[GgmlType, str] = {GgmlType.F32: "<f4", GgmlType.F16: "<f2"}


@dataclass(frozen=True)
class BlockFields:
    """Stored fields of ``n`` blocks: raw fp16 bits (n,), scales/mins (n, sub_blocks), codes (n, block_weights).

    Formats without a min term carry zeros in ``dmin_bits`` and ``mins``; Q8_0 carries a unit scale.
    """

    ggml_type: GgmlType
    d_bits: np.ndarray
    dmin_bits: np.ndarray
    scales: np.ndarray
    mins: np.ndarray
    codes: np.ndarray


def layout_for(ggml_type: int) -> BlockLayout:
    if ggml_type not in LAYOUTS:
        raise UnsupportedTypeError(f"ggml type {int(ggml_type)} has no block layout")
    return LAYOUTS[GgmlType(ggml_type)]


def block_scales(fields: BlockFields) -> tuple[np.ndarray, np.ndarray]:
    d, dmin = (v.astype("<u2").view("<f2").astype(np.float32) for v in (fields.d_bits, fields.dmin_bits))
    if not (np.isfinite(d).all() and np.isfinite(dmin).all()):
        raise NonFiniteScaleError("block scale d or dmin is not finite")
    return d, dmin


def as_bytes(data: Buffer) -> np.ndarray:
    if isinstance(data, np.ndarray):
        if data.dtype != np.uint8:
            raise BufferSizeError(f"encoded arrays must be uint8, got {data.dtype}")
        return np.ascontiguousarray(data).reshape(-1)
    return np.frombuffer(data, dtype=np.uint8)


def row_blocks(ggml_type: int, row_len: int) -> int:
    width = layout_for(ggml_type).block_weights
    if row_len <= 0 or row_len % width:
        raise MisalignedRowError(f"row length {row_len} is not a positive multiple of {width}")
    return row_len // width


def encoded_bytes(ggml_type: int, n_rows: int, row_len: int) -> int:
    if n_rows <= 0:
        raise BufferSizeError(f"row count must be positive, got {n_rows}")
    return n_rows * row_blocks(ggml_type, row_len) * layout_for(ggml_type).block_bytes


def check_length(actual: int, expected: int) -> None:
    if actual < expected:
        raise TruncatedBufferError(f"buffer has {actual} bytes, shape needs {expected}")
    if actual > expected:
        raise BufferSizeError(f"buffer has {actual} bytes, shape needs only {expected}")


def validate_encoded(data: Buffer, ggml_type: int, n_rows: int, row_len: int) -> np.ndarray:
    expected = encoded_bytes(ggml_type, n_rows, row_len)
    raw = as_bytes(data)
    check_length(raw.size, expected)
    return raw


def validate_gguf_v3(data: Buffer) -> tuple[memoryview, GgmlType, int, int]:
    """Validate a little-endian GGUF v3 file containing one quantized matrix and no key-value pairs.

    The tensor name is an opaque label of 1 to 64 bytes. The offset is relative to
    the next 32-byte boundary after the descriptor. Return a zero-copy payload view,
    type, N and K in the argument order of ``decode_matrix``, excluding any padding.
    """
    if not isinstance(data, (bytes, bytearray, memoryview, np.ndarray)):
        raise BufferSizeError("expected a GGUF byte buffer")
    if isinstance(data, np.ndarray) and data.dtype != np.uint8:
        raise BufferSizeError("GGUF arrays must be uint8")
    raw = memoryview(data)
    if not raw.c_contiguous or raw.itemsize != 1:
        raise BufferSizeError("GGUF requires a contiguous byte buffer")
    if raw.nbytes < 24:
        raise TruncatedBufferError("incomplete 24-byte GGUF prefix")
    raw = raw.cast("B")
    cursor = 0

    def take(size: int) -> memoryview:
        nonlocal cursor
        if size > len(raw) - cursor:
            raise TruncatedBufferError(f"missing {size}-byte GGUF field at byte {cursor}")
        start = cursor
        cursor += size
        return raw[start:cursor]

    def uint(size: int) -> int:
        return int.from_bytes(take(size), "little")

    if take(4) != b"GGUF":
        raise GgufLayoutError("bad GGUF magic")
    if uint(4) != 3:
        raise GgufLayoutError("expected GGUF version 3")
    if uint(8) != 1 or uint(8) != 0:
        raise GgufLayoutError("expected one tensor and zero key-value pairs")
    name_size = uint(8)
    if not 1 <= name_size <= 64:
        raise FieldRangeError("tensor name must have 1 to 64 bytes")
    take(name_size)
    if uint(4) != 2:
        raise GgufLayoutError("expected a rank-2 tensor")
    k, n = uint(8), uint(8)
    layout = layout_for(uint(4))
    offset = uint(8)

    limit = (1 << 63) - 1
    if not (0 < k <= limit and 0 < n <= limit):
        raise BufferSizeError("GGUF dimensions must be positive signed 64-bit integers")
    blocks = row_blocks(layout.ggml_type, k)
    if n > limit // k or n > limit // layout.block_bytes // blocks:
        raise BufferSizeError("GGUF element or byte count exceeds signed 64-bit range")
    size = encoded_bytes(layout.ggml_type, n, k)
    base = (cursor + 31) & ~31
    if offset % 32 or offset > limit - base - size:
        raise BufferSizeError("unaligned or overflowing GGUF tensor offset")
    start = base + offset
    if size > len(raw) - start:
        raise TruncatedBufferError("GGUF tensor extends beyond the file")
    payload = raw[start : start + size]
    validate_encoded(payload, layout.ggml_type, n, k)
    return payload, layout.ggml_type, n, k


def _unpack_scale_min(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = packed.astype(np.int32)
    head, mid, tail = p[:, 0:4], p[:, 4:8], p[:, 8:12]
    scales = np.concatenate([head & 63, (tail & 15) | ((head >> 6) << 4)], axis=1)
    mins = np.concatenate([mid & 63, (tail >> 4) | ((mid >> 6) << 4)], axis=1)
    return scales, mins


def _pack_scale_min(scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    lo_s, hi_s, lo_m, hi_m = scales[:, :4], scales[:, 4:], mins[:, :4], mins[:, 4:]
    tail = (hi_s & 15) | ((hi_m & 15) << 4)
    return np.concatenate([lo_s | ((hi_s >> 4) << 6), lo_m | ((hi_m >> 4) << 6), tail], axis=1)


def _unpack_nibbles(qs: np.ndarray) -> np.ndarray:
    chunks = qs.reshape(-1, 4, 32).astype(np.int32)
    return np.stack([chunks & 15, chunks >> 4], axis=2)


def _unpack_q4(p: Parts) -> tuple[np.ndarray, ...]:
    return *_unpack_scale_min(p["scales"]), _unpack_nibbles(p["qs"])


def _pack_q4(f: BlockFields) -> Parts:
    grouped = f.codes.reshape(-1, 4, 2, 32) & 15
    return {"scales": _pack_scale_min(f.scales, f.mins), "qs": grouped[:, :, 0] | (grouped[:, :, 1] << 4)}


# Chunk n keeps its low-nibble fifth bits in qh bit 2n and its high-nibble ones in bit 2n+1.
_FIFTH_BIT = np.arange(8, dtype=np.int32).reshape(1, 4, 2, 1)
# Q6_K: four 32-weight groups per 128-weight half take their upper two bits at these shifts.
_UPPER_BITS = np.array([0, 2, 4, 6], dtype=np.int32).reshape(1, 1, 4, 1)


def _unpack_q5(p: Parts) -> tuple[np.ndarray, ...]:
    high = p["qh"].astype(np.int32).reshape(-1, 1, 1, 32)
    return *_unpack_scale_min(p["scales"]), _unpack_nibbles(p["qs"]) | (((high >> _FIFTH_BIT) & 1) << 4)


def _pack_q5(f: BlockFields) -> Parts:
    fifth = (f.codes.reshape(-1, 4, 2, 32) >> 4) << _FIFTH_BIT
    return {**_pack_q4(f), "qh": fifth.sum(axis=(1, 2))}


def _unpack_q6(p: Parts) -> tuple[np.ndarray, ...]:
    low = p["ql"].astype(np.int32).reshape(-1, 2, 2, 32)
    high = p["qh"].astype(np.int32).reshape(-1, 2, 1, 32)
    scales = p["scales"].astype(np.int8).astype(np.int32)
    codes = np.concatenate([low & 15, low >> 4], axis=2) | (((high >> _UPPER_BITS) & 3) << 4)
    return scales, np.zeros_like(scales), codes


def _pack_q6(f: BlockFields) -> Parts:
    codes = f.codes.reshape(-1, 2, 4, 32)
    low = (codes[:, :, :2] & 15) | ((codes[:, :, 2:] & 15) << 4)
    return {"ql": low, "qh": ((codes >> 4) << _UPPER_BITS).sum(axis=2), "scales": f.scales}


def _unpack_q8(p: Parts) -> tuple[np.ndarray, ...]:
    ones = np.ones((len(p["qs"]), 1), dtype=np.int32)
    return ones, np.zeros_like(ones), p["qs"].astype(np.int8).astype(np.int32)


def _pack_q8(f: BlockFields) -> Parts:
    return {"qs": f.codes}


_CODECS = {
    GgmlType.Q4_K: (_unpack_q4, _pack_q4), GgmlType.Q5_K: (_unpack_q5, _pack_q5),
    GgmlType.Q6_K: (_unpack_q6, _pack_q6), GgmlType.Q8_0: (_unpack_q8, _pack_q8),
}


def _check_field(name: str, values: np.ndarray, shape: tuple[int, ...], bounds: tuple[int, int]) -> None:
    if values.shape != shape or not np.issubdtype(values.dtype, np.integer):
        raise FieldRangeError(f"{name} is {values.dtype}{values.shape}, expected integers of shape {shape}")
    if values.min() < bounds[0] or values.max() > bounds[1]:
        raise FieldRangeError(f"{name} leaves the range {bounds[0]}..{bounds[1]}")


def pack_blocks(fields: BlockFields) -> bytes:
    layout = layout_for(fields.ggml_type)
    n = len(fields.d_bits)
    if n == 0:
        raise FieldRangeError("at least one block is required")
    _check_field("d_bits", fields.d_bits, (n,), (0, 0xFFFF))
    _check_field("dmin_bits", fields.dmin_bits, (n,), (0, 0xFFFF * layout.has_min))
    _check_field("scales", fields.scales, (n, layout.sub_blocks), layout.scale_range)
    _check_field("mins", fields.mins, (n, layout.sub_blocks), layout.min_range)
    _check_field("codes", fields.codes, (n, layout.block_weights), layout.code_range)
    parts = {
        "d": fields.d_bits.astype("<u2").view(np.uint8), "dmin": fields.dmin_bits.astype("<u2").view(np.uint8),
        **_CODECS[layout.ggml_type][1](fields),
    }
    return np.concatenate([parts[f.name].reshape(n, f.size).astype(np.uint8) for f in layout.fields], axis=1).tobytes()


def unpack_blocks(data: Buffer, ggml_type: int) -> BlockFields:
    layout = layout_for(ggml_type)
    raw = as_bytes(data)
    if raw.size == 0 or raw.size % layout.block_bytes:
        raise TruncatedBufferError(f"{raw.size} bytes is not a positive multiple of {layout.block_bytes}")
    blocks = raw.reshape(-1, layout.block_bytes)
    parts = {f.name: blocks[:, f.offset : f.offset + f.size] for f in layout.fields}
    scales, mins, codes = _CODECS[layout.ggml_type][0](parts)
    d_bits, dmin_bits = (
        parts.get(name, np.zeros((len(blocks), 2), np.uint8)).copy().view("<u2").reshape(-1) for name in ("d", "dmin")
    )
    return BlockFields(layout.ggml_type, d_bits, dmin_bits, scales, mins, codes.reshape(-1, layout.block_weights))


def decode_blocks(data: Buffer, ggml_type: int) -> np.ndarray:
    """Decode whole blocks to float32 weights of shape (n_blocks, block_weights).

    d*sc*q and dmin*mn are exact in fp32, so only the final subtraction can round.
    """
    layout = layout_for(ggml_type)
    fields = unpack_blocks(data, ggml_type)
    d, dmin = block_scales(fields)
    codes = (fields.codes - layout.code_offset).reshape(len(d), layout.sub_blocks, -1).astype(np.float32)
    weights = (d[:, None] * fields.scales.astype(np.float32))[:, :, None] * codes
    if layout.has_min:
        weights -= (dmin[:, None] * fields.mins.astype(np.float32))[:, :, None]
    return weights.reshape(len(d), layout.block_weights)


def decode_matrix(data: Buffer, ggml_type: int, n_rows: int, row_len: int) -> np.ndarray:
    raw = validate_encoded(data, ggml_type, n_rows, row_len)
    return decode_blocks(raw, ggml_type).reshape(n_rows, row_len)


def seeded_fields(ggml_type: int, n_blocks: int, seed: int) -> BlockFields:
    """Deterministic valid fields with fp16-normal scales. This is not a quantizer."""
    layout = layout_for(ggml_type)
    rng = np.random.default_rng([seed, int(ggml_type)])
    d = rng.uniform(2.0**-11, 2.0**-10, n_blocks)
    dmin = layout.has_min * d * layout.code_range[1] / 2 * rng.uniform(0.8, 1.2, n_blocks)
    draws = (
        rng.integers(low, high + 1, (n_blocks, width), dtype=np.int32)
        for (low, high), width in (
            (layout.scale_range, layout.sub_blocks), (layout.min_range, layout.sub_blocks),
            (layout.code_range, layout.block_weights),
        )
    )
    return BlockFields(layout.ggml_type, *(v.astype("<f2").view("<u2") for v in (d, dmin)), *draws)


def seeded_matrix(ggml_type: int, n_rows: int, row_len: int, seed: int) -> bytes:
    return pack_blocks(seeded_fields(ggml_type, n_rows * row_blocks(ggml_type, row_len), seed))


class FileMix(StrEnum):
    """File-level mixes. They name a recipe, never a block format."""

    Q4_K_M = "Q4_K_M"
    Q5_K_M = "Q5_K_M"


class TensorRole(StrEnum):
    ATTN_QKV = "attn_qkv"
    ATTN_PROJ = "attn_proj"
    FFN_UP = "ffn_up"
    FFN_DOWN = "ffn_down"
    NORM = "norm"
    BIAS = "bias"


# Synthetic assignment for tests only: base type, Q6_K promotions, unquantized 1-D tensors.
_MIX_BASE = {FileMix.Q4_K_M: GgmlType.Q4_K, FileMix.Q5_K_M: GgmlType.Q5_K}
_ROLE_OVERRIDES = {
    TensorRole.ATTN_QKV: GgmlType.Q6_K, TensorRole.FFN_DOWN: GgmlType.Q6_K,
    TensorRole.NORM: GgmlType.F32, TensorRole.BIAS: GgmlType.F16,
}
SYNTHETIC_MIX_POLICY: dict[tuple[FileMix, TensorRole], GgmlType] = {
    (mix, role): _ROLE_OVERRIDES.get(role, base) for mix, base in _MIX_BASE.items() for role in TensorRole
}


@dataclass(frozen=True)
class TensorRecord:
    """``stored_type`` is the type id read from the file header."""

    name: str
    role: TensorRole
    stored_type: int
    n_rows: int
    row_len: int
    data: bytes


@dataclass(frozen=True)
class DispatchDecision:
    ggml_type: GgmlType
    policy_type: GgmlType


def resolve_dispatch(tensor: TensorRecord, mix: FileMix) -> DispatchDecision:
    """Dispatch on the stored type; the mix is only a prediction."""
    if tensor.stored_type not in LAYOUTS and tensor.stored_type not in UNQUANTIZED_DTYPES:
        raise UnsupportedTypeError(f"tensor stores unsupported ggml type {tensor.stored_type}")
    return DispatchDecision(GgmlType(tensor.stored_type), SYNTHETIC_MIX_POLICY[mix, tensor.role])


def decode_tensor(tensor: TensorRecord, mix: FileMix) -> np.ndarray:
    stored = resolve_dispatch(tensor, mix).ggml_type
    if stored in LAYOUTS:
        return decode_matrix(tensor.data, stored, tensor.n_rows, tensor.row_len)
    dtype = np.dtype(UNQUANTIZED_DTYPES[stored])
    if tensor.n_rows <= 0 or tensor.row_len <= 0:
        raise MisalignedRowError(f"shape {tensor.n_rows}x{tensor.row_len} is not positive")
    check_length(len(tensor.data), tensor.n_rows * tensor.row_len * dtype.itemsize)
    return np.frombuffer(tensor.data, dtype=dtype).astype(np.float32).reshape(tensor.n_rows, tensor.row_len)
