"""ctypes binding of the native host library. Every buffer is owned by the caller."""

import ctypes
from ctypes import CDLL, POINTER, c_int32, c_int64, c_uint32, c_uint64, c_void_p
from enum import IntEnum
from pathlib import Path

import numpy as np

from gguf_gemm.gguf_layout import GgmlType, layout_for

ABI_VERSION = 1
# Both enums follow the order in ggf_gemm.h.
NativePath = IntEnum("NativePath", "FP16_ACC W4A8_INT8 W4A8_FP8", start=0)
NativeStatus = IntEnum(
    "NativeStatus",
    "OK NULL_POINTER STRUCT_SIZE ABI_VERSION TYPE PATH UNSUPPORTED SHAPE K_ALIGNMENT OVERFLOW DTYPE STRIDE "
    "POINTER_ALIGNMENT WEIGHT_BYTES X_BYTES Y_BYTES TOKEN_SCALE_BYTES NUMERIC_RANGE DEVICE",
    start=0,
)


class AbiMismatchError(RuntimeError):
    """The library was built from another revision of the C header."""


class BufferContractError(ValueError):
    """A buffer cannot be described by the C descriptor."""


class NativeStatusError(RuntimeError):
    """A native call returned this status."""


class GemmDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_uint32), ("abi_version", c_uint32), ("ggml_type", c_int32), ("path", c_int32),
        ("m", c_int64), ("n", c_int64), ("k", c_int64), ("weights", c_void_p), ("weight_bytes", c_uint64),
        ("x", c_void_p), ("x_bytes", c_uint64), ("x_stride", c_int64), ("y", c_void_p), ("y_bytes", c_uint64),
        ("y_stride", c_int64), ("token_scales", c_void_p), ("token_scale_bytes", c_uint64),
        ("x_dtype", c_int32), ("y_dtype", c_int32),
    ]


class Workspace(ctypes.Structure):
    _fields_ = [
        (f"{name}_bytes", c_uint64)
        for name in ("temporary_dequant", "internal_device", "caller_token_scale", "encoded_weight")
    ]


def python_layout() -> list[int]:
    offsets = [getattr(GemmDesc, name).offset for name, _ in GemmDesc._fields_]
    return [ctypes.sizeof(GemmDesc), *offsets, ctypes.sizeof(Workspace)]


def exported_layout(library: CDLL) -> list[int]:
    out = (c_uint32 * 64)()
    return out[: library.ggf_abi_layout(out, len(out))]


def load_library(path: Path) -> CDLL:
    """Load the host library, refusing one whose version or struct layout differs from this module."""
    library, desc = CDLL(str(path)), POINTER(GemmDesc)
    for name, result, arguments in (
        ("ggf_abi_version", c_uint32, []),
        ("ggf_abi_layout", c_uint32, [POINTER(c_uint32), c_uint32]),
        ("ggf_workspace_query", c_int32, [desc, POINTER(Workspace)]),
        ("ggf_decode_block", c_int32, [c_int32, c_void_p, c_uint64, c_void_p, c_uint64]),
        ("ggf_gemm_host", c_int32, [desc]),
    ):
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    if library.ggf_abi_version() != ABI_VERSION or exported_layout(library) != python_layout():
        raise AbiMismatchError(f"{path} has another ABI version or struct layout")
    return library


def _check(status: int, *accepted: NativeStatus) -> NativeStatus:
    if status not in (NativeStatus.OK, *accepted):
        raise NativeStatusError(NativeStatus(status).name)
    return NativeStatus(status)


def _desc(path: NativePath, ggml_type: int, m: int, n: int, k: int) -> GemmDesc:
    return GemmDesc(ctypes.sizeof(GemmDesc), ABI_VERSION, ggml_type, path, m, n, k)


def query_workspace(library: CDLL, path: NativePath, ggml_type: int, m: int, n: int, k: int) -> Workspace:
    out = Workspace()
    _check(library.ggf_workspace_query(_desc(path, ggml_type, m, n, k), out))
    return out


def decode_block(library: CDLL, ggml_type: GgmlType, block: bytes) -> np.ndarray:
    out = np.empty(layout_for(ggml_type).block_weights, dtype=np.float32)
    _check(library.ggf_decode_block(ggml_type, block, len(block), out.ctypes.data, out.size))
    return out


_DTYPES = {np.dtype(np.float32): 0, np.dtype(np.float16): 1}


def gemm_host(
    library: CDLL, path: NativePath, ggml_type: int, weights: np.ndarray, x: np.ndarray, y: np.ndarray,
    token_scales: np.ndarray,
) -> NativeStatus:
    """Write y (M, N) = x (M, K) @ dequant(weights).T. FP16_ACC ignores token_scales.

    Returns OK, or NUMERIC_RANGE when y is unusable, and raises for any other status. The library keeps no pointer.
    """
    for name, array, ndim, dtypes in (
        ("weights", weights, 1, (np.uint8,)), ("x", x, 2, _DTYPES), ("y", y, 2, _DTYPES),
        ("token_scales", token_scales, 1, (np.float32,)),
    ):
        if array.ndim != ndim or array.dtype not in dtypes or not array.flags.c_contiguous:
            raise BufferContractError(f"{name} has the wrong rank or dtype, or is not C-contiguous")
    if len(x) != len(y) or not (y.flags.writeable and token_scales.flags.writeable):
        raise BufferContractError("x and y need equal row counts, and y and token_scales must be writable")
    desc = _desc(path, ggml_type, len(x), y.shape[1], x.shape[1])
    desc.weights, desc.weight_bytes = weights.ctypes.data, weights.nbytes
    desc.x, desc.x_bytes, desc.x_stride, desc.x_dtype = x.ctypes.data, x.nbytes, x.shape[1], _DTYPES[x.dtype]
    desc.y, desc.y_bytes, desc.y_stride, desc.y_dtype = y.ctypes.data, y.nbytes, y.shape[1], _DTYPES[y.dtype]
    desc.token_scales, desc.token_scale_bytes = token_scales.ctypes.data, token_scales.nbytes
    return _check(library.ggf_gemm_host(desc), NativeStatus.NUMERIC_RANGE)
