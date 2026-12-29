"""L2 plans, NumPy reference, build gate and ABI loader of the v5 CUDA engine."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path

import numpy as np

from gguf_gemm.gguf_layout import Buffer, block_scales, decode_matrix, layout_for, unpack_blocks
from gguf_gemm.oracle import quantize_int8

V5_ABI_VERSION = 5
EXPECTED_V5_KERNEL_COUNT = 28
MAX_V5_REGISTERS = 212  # Kernels above it lost up to 15% throughput on sm_86 and sm_89.


def _resolve_native_root(module_file: Path | str | None = None) -> Path:
    """Prefer the native/ that wheels put into the package to the one of a checkout."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    packaged = origin.parent / "native"
    checkout = origin.parents[2] / "native" if len(origin.parents) > 2 else packaged
    if any((packaged / name).is_file() for name in ("v5/build_v5.sh", "v5/build/libggf_v5.so", "build.sh")):
        return packaged
    return packaged if packaged.is_dir() and not checkout.is_dir() else checkout


NATIVE_V5_DIR = _resolve_native_root() / "v5"
V5_TARGETS = ("sm_86", "sm_89", "sm_90", "sm_120")
# Kernel instantiations of each unit.
V5_UNITS = {
    "ggf_v5_path_a": {"gemm_pathA_256x128_v5": 3, "gemm_bf16A_256x128_v5": 3},
    "ggf_v5_path_b": {
        "compute_weight_row_scales": 3, "compute_channel_rms_kernel": 2, "select_outlier_channels_kernel": 1,
        "quantize_x_band_v5": 4, "add_sparse_outlier_gguf_gemm": 6, "gemm_pathB_256x128_v5": 6,
    },
}
_STAGING = ("ldmatrix.sync.aligned.m8n8.x4.shared.b16", "cp.async.cg.shared.global", "prmt.b32")
V5_REQUIRED_PTX = {
    "ggf_v5_path_a": (*_STAGING, "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32", "lop3.b32"),
    "ggf_v5_path_b": (*_STAGING, "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", "mad.lo.s32"),
}
_PROPERTIES = re.compile(r"properties for (\S+)\s+(\d+) bytes stack\D+(\d+) bytes spill\D+(\d+) bytes spill")
_REGISTERS = re.compile(r"properties for (\S+)(?:(?!properties for ).)*?Used (\d+) registers", re.DOTALL)


class V5Path(StrEnum):
    PATH_A_FP16 = auto()
    PATH_B_INT8 = auto()
    PATH_B_INT8_OUTLIER_SAFE = auto()


V5_PATH_IDS = {V5Path.PATH_A_FP16: 0, V5Path.PATH_B_INT8: 2, V5Path.PATH_B_INT8_OUTLIER_SAFE: 5}


class V5GateStatus(StrEnum):
    PASSED = auto()
    FAILED = auto()
    TOOLCHAIN_ABSENT = auto()


class V5BuildMode(StrEnum):
    CUBIN_AUDIT = "cubin"
    SHARED_LIB = "shared"


class OutlierRouteMode(StrEnum):
    CLEAN_INT8 = auto()
    SPARSE_OUTLIER_SPLIT = auto()
    DENSE_FALLBACK_PATH_A = auto()


class V5Fault(StrEnum):
    BAD_SHAPE = auto()
    BAD_ALIGNMENT = auto()
    BAD_ARCH = auto()
    BAD_OPT_LEVEL = auto()
    FAST_MATH_FORBIDDEN = auto()
    LIBRARY_UNAVAILABLE = auto()
    ABI_MISMATCH = auto()


class V5BridgeError(RuntimeError):
    def __init__(self, fault: V5Fault, detail: str) -> None:
        super().__init__(f"{fault}: {detail}")
        self.fault = fault


@dataclass(frozen=True)
class L2Plan:
    m_band: int
    group_m_i8: int
    group_m_f16: int


@dataclass(frozen=True)
class OutlierScanResult:
    route: OutlierRouteMode
    columns: np.ndarray
    bulk_rms: float


@dataclass(frozen=True)
class V5GateReport:
    status: V5GateStatus
    kernels: dict[str, tuple[int, ...]]  # stack, spill store, spill load
    ptx_sha256: dict[str, str]
    problems: tuple[str, ...]


def _check_shape(k: int, *sizes: int) -> None:
    if min(k, *sizes) <= 0:
        raise V5BridgeError(V5Fault.BAD_SHAPE, f"{(*sizes, k)} must be positive")
    if k % 256:
        raise V5BridgeError(V5Fault.BAD_ALIGNMENT, f"K={k} is not a multiple of 256")


def compute_dynamic_l2_plan(n: int, k: int, l2_bytes: int, sm_count: int) -> L2Plan:
    """Mirror of ggf_v5_query_l2_plan."""
    _check_shape(k, n, l2_bytes, sm_count)
    l2_rows = max(l2_bytes // 2, 2 << 20) // k // 256 * 256
    sm_rows = math.ceil(2 * sm_count / math.ceil(n / 128)) * 256
    groups = (min(max(l2_bytes // 2 // (256 * k * elem), 1), 8) for elem in (1, 2))
    return L2Plan(min(max(l2_rows, sm_rows), 2048), *groups)


def compute_v5_workspace_bytes(path: V5Path, m: int, n: int, k: int, l2_bytes: int, sm_count: int) -> int:
    """Scales, a band of quantized X and outlier tables, never decoded weights."""
    _check_shape(k, m)
    band_rows = min(m, compute_dynamic_l2_plan(n, k, l2_bytes, sm_count).m_band)
    outlier_tables = 10 * k + 260 if path is V5Path.PATH_B_INT8_OUTLIER_SAFE else 0
    parts = () if path is V5Path.PATH_A_FP16 else (4 * (m + n), band_rows * k, outlier_tables)
    return sum((part + 255) // 256 * 256 for part in parts)


def detect_outlier_channels_np(
    x: np.ndarray, rms_threshold: float = 3.5, max_threshold: float = 9.0, max_outlier_cols: int = 64
) -> OutlierScanResult:
    """Flag channels far above the bulk RMS of up to 256 sampled tokens."""
    if x.ndim != 2 or x.size == 0:
        raise V5BridgeError(V5Fault.BAD_SHAPE, f"x has shape {x.shape}")
    sample = x[:: math.ceil(len(x) / 256)].astype(np.float16).astype(np.float32)
    rms, peak = np.sqrt(np.mean(sample**2, axis=0)), np.abs(sample).max(axis=0)
    bulk = float(rms[rms <= 2.5 * rms.mean()].mean())
    columns = np.flatnonzero((rms > rms_threshold * bulk) | (peak > max_threshold * bulk))
    route = OutlierRouteMode.SPARSE_OUTLIER_SPLIT if len(columns) else OutlierRouteMode.CLEAN_INT8
    if len(columns) > max_outlier_cols:
        route = OutlierRouteMode.DENSE_FALLBACK_PATH_A
    return OutlierScanResult(route, columns, bulk)


def _weight_row_scales(weights: Buffer, ggml_type: int, n: int) -> np.ndarray:
    layout, fields = layout_for(ggml_type), unpack_blocks(weights, ggml_type)
    d, dmin = block_scales(fields)
    scale, shift = d[:, None] * fields.scales, dmin[:, None] * fields.mins
    ends = [np.abs((code - layout.code_offset) * scale - shift) for code in layout.code_range]
    return (np.maximum(*ends).reshape(n, -1).max(axis=1) / 127).astype(np.float32)


def v5_gemm_reference_np(path: V5Path, ggml_type: int, weights: Buffer, x: np.ndarray, n: int, k: int) -> np.ndarray:
    """fp16 Y[M,N] = X[M,K] @ W[N,K]^T, rounded like the chosen path."""
    if x.ndim != 2 or x.shape[1] != k:
        raise V5BridgeError(V5Fault.BAD_SHAPE, f"x has shape {x.shape}, expected (M, {k})")
    _check_shape(k, n, len(x))
    x, w = x.astype(np.float16).astype(np.float32), decode_matrix(weights, ggml_type, n, k)
    residual = np.float32(0)
    if path is V5Path.PATH_B_INT8_OUTLIER_SAFE:
        scan = detect_outlier_channels_np(x)
        if scan.route is OutlierRouteMode.DENSE_FALLBACK_PATH_A:
            path = V5Path.PATH_A_FP16
        else:
            residual = x[:, scan.columns] @ w[:, scan.columns].T
            x[:, scan.columns] = 0
    if path is V5Path.PATH_A_FP16:
        return (x @ w.astype(np.float16).astype(np.float32).T).astype(np.float16)
    (x_scales, x_q), w_scales = quantize_int8(x), _weight_row_scales(weights, ggml_type, n)
    w_q = np.rint(w / np.maximum(w_scales, np.finfo(np.float32).tiny)[:, None])
    return (x_q @ w_q.T.astype(np.float64) * np.outer(x_scales, w_scales) + residual).astype(np.float16)


def assemble_v5_nvcc_argv(
    source_path: Path, output_path: Path, target: str, opt_level: int, toolchain: Path, extra_flags: Sequence[str] = ()
) -> list[str]:
    if target not in V5_TARGETS:
        raise V5BridgeError(V5Fault.BAD_ARCH, f"{target} is not one of {V5_TARGETS}")
    if opt_level not in range(4):
        raise V5BridgeError(V5Fault.BAD_OPT_LEVEL, f"{opt_level} is outside 0..3")
    if re.search(r"fast|ftz|prec-", " ".join(extra_flags)):
        raise V5BridgeError(V5Fault.FAST_MATH_FORBIDDEN, " ".join(extra_flags))
    audit = f"--verbose,--opt-level={opt_level},--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error"
    return [
        str(toolchain / "nvcc"), "--cubin", "--keep", f"--keep-dir={output_path.parent}", f"--optimize={opt_level}",
        "-std=c++20", f"-arch={target}", f"--ptxas-options={audit}", *extra_flags,
        str(source_path), "-o", str(output_path),
    ]


def parse_ptxas_registers(log: str) -> dict[str, int]:
    return {name: int(count) for name, count in _REGISTERS.findall(log)}


def audit_ptxas_log(
    log: str, families: Mapping[str, int], max_registers: int = MAX_V5_REGISTERS
) -> tuple[dict[str, tuple[int, ...]], list[str]]:
    """Return kernel footprints and deviations from ``families`` at zero bytes and at most ``max_registers``."""
    kernels = {name: tuple(map(int, sizes)) for name, *sizes in _PROPERTIES.findall(log)}
    problems = [f"{name}: stack/spill bytes {sizes}" for name, sizes in kernels.items() if any(sizes)]
    problems += [
        f"{name}: {regs} registers exceeds {max_registers}"
        for name, regs in parse_ptxas_registers(log).items() if regs > max_registers
    ]
    found = Counter(next((f for f in families if f"{len(f)}{f}" in name), name) for name in kernels)
    if found != Counter(families):
        problems.append(f"expected kernels {dict(families)}, found {dict(found)}")
    return kernels, problems


def audit_ptx(ptx: str, required: Sequence[str], *, family: str = "gemm_path") -> list[str]:
    bodies = [body for body in ptx.split(".entry ")[1:] if family in body.partition("(")[0]]
    return [f"a GEMM kernel lacks {op}" for op in required if not bodies or not all(op in body for body in bodies)]


def run_v5_build_gate(
    output_dir: Path, target: str = "sm_86", opt_level: int = 3, toolchain: Path = Path("/usr/local/cuda/bin")
) -> V5GateReport:
    if not os.access(toolchain / "nvcc", os.X_OK):
        return V5GateReport(V5GateStatus.TOOLCHAIN_ABSENT, {}, {}, (f"no nvcc in {toolchain}",))
    # NVCC_*_FLAGS would add flags.
    env = {name: value for name, value in os.environ.items() if not name.startswith("NVCC_")}
    jobs = {}
    for unit in V5_UNITS:
        cubin = output_dir / unit / f"{unit}.cubin"
        argv = assemble_v5_nvcc_argv(NATIVE_V5_DIR / f"{unit}.cu", cubin, target, opt_level, toolchain)
        cubin.parent.mkdir(parents=True, exist_ok=True)
        jobs[unit] = subprocess.Popen(argv, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    logs = {unit: job.communicate()[0] for unit, job in jobs.items()}
    kernels, digests, problems = {}, {}, []
    for unit, job in jobs.items():
        if job.returncode:
            problems.append(f"{unit}: nvcc exited with {job.returncode}\n{logs[unit]}")
            continue
        footprints, found = audit_ptxas_log(logs[unit], V5_UNITS[unit])
        ptx = re.sub(r"//.*", "", (output_dir / unit / f"{unit}.ptx").read_text())
        kernels |= footprints
        problems += found + audit_ptx(ptx, V5_REQUIRED_PTX[unit])
        if unit == "ggf_v5_path_a":
            problems += audit_ptx(ptx, ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",), family="gemm_bf16A")
        digests[unit] = hashlib.sha256("\n".join(ptx.split()).encode()).hexdigest()
    status = V5GateStatus.FAILED if problems else V5GateStatus.PASSED
    return V5GateReport(status, kernels, digests, tuple(problems))


_I32, _I64, _PTR, _SIZE = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p, ctypes.c_size_t
_REQUEST = (_I32, _I32, _I64, _I64, _I64)
_SIGNATURES = {
    "ggf_v5_abi_version": (_I32, ()),
    "ggf_v5_workspace_bytes": (_SIZE, _REQUEST),
    "ggf_v5_query_l2_plan": (_I32, (_I64, _I64, *map(ctypes.POINTER, (_I32, _I32, _I64, _I32, _I32)))),
    "ggf_v5_launch": (_I32, (*_REQUEST, *[_PTR] * 4, _SIZE, _PTR)),
    "ggf_v5_launch_bf16": (_I32, (*_REQUEST, *[_PTR] * 4, _SIZE, _PTR)),
}


def load_v5_library(library_path: Path | None = None) -> ctypes.CDLL:
    library_path = library_path or NATIVE_V5_DIR / "build" / "libggf_v5.so"
    if not library_path.is_file():
        detail = f"no {library_path}. Build it with: {NATIVE_V5_DIR}/build_v5.sh"
        raise V5BridgeError(V5Fault.LIBRARY_UNAVAILABLE, detail)
    library = ctypes.CDLL(str(library_path))
    for symbol, signature in _SIGNATURES.items():
        function = getattr(library, symbol)
        function.restype, function.argtypes = signature
    if library.ggf_v5_abi_version() != V5_ABI_VERSION:
        raise V5BridgeError(V5Fault.ABI_MISMATCH, f"{library_path} is not ABI version {V5_ABI_VERSION}")
    return library
