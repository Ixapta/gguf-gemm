"""Baseline descriptors, measurement records and the device speed claim gate.

Host probes time small numpy pipelines and can never support a device claim.
"""

from __future__ import annotations

import os
import platform
import re
import statistics
import time
import tracemalloc
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from gguf_gemm.gguf_layout import GgmlType, decode_blocks, decode_matrix, layout_for, seeded_matrix
from gguf_gemm.workspace import WorkspacePipeline

UNPINNED = "UNPINNED"
UNCONFIRMED = "UNCONFIRMED"
MIN_SAMPLES = 5


class MeasurementError(ValueError):
    """A record or probe request is malformed."""


class Origin(StrEnum):
    MEASURED_DEVICE = "measured_device"
    MEASURED_HOST_PROBE = "measured_host_probe"
    ANALYTIC_MODEL = "analytic_model"


def check_commit(commit: str) -> None:
    if commit != UNPINNED and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise MeasurementError("a commit is either UNPINNED or 40 lowercase hex digits")


@dataclass(frozen=True)
class BaselineDescriptor:
    """A competing implementation. ``license`` is UNCONFIRMED when upstream was not checked."""

    name: str
    license: str
    pipeline_stages: tuple[str, ...]
    workspace_pipeline: WorkspacePipeline
    pinned_commit: str
    note: str

    def __post_init__(self) -> None:
        check_commit(self.pinned_commit)
        if not (self.name and self.license and self.pipeline_stages):
            raise MeasurementError("a baseline needs a name, a license value and pipeline stages")


_RECALLED = "license and stages recorded from general knowledge; confirm at the commit that gets pinned"

BASELINES: tuple[BaselineDescriptor, ...] = (
    BaselineDescriptor(
        "city96/ComfyUI-GGUF", "Apache-2.0",
        ("unpack codes and scales with eager tensor ops", "materialize dequantized weight", "framework linear GEMM"),
        WorkspacePipeline.EAGER_DEQUANT, UNPINNED, _RECALLED,
    ),
    BaselineDescriptor(
        "blepping/ComfyUI-GGUF PR #336", "Apache-2.0",
        ("Triton kernel dequant to BF16", "materialize dequantized weight", "cuBLAS BF16 GEMM"),
        WorkspacePipeline.KERNEL_DEQUANT, UNPINNED, _RECALLED,
    ),
    BaselineDescriptor(
        "ComfyUI-GGUF-Next", UNCONFIRMED,
        ("dequantize weight", "materialize dequantized weight", "framework linear GEMM"),
        WorkspacePipeline.EAGER_DEQUANT, UNPINNED,
        "license unknown and stages assumed from the parent project; confirm both before use",
    ),
    BaselineDescriptor(
        "ggml-cpp mmq", "MIT",
        ("requantize activations to 8-bit blocks", "integer block dot products", "scale and accumulate in fp32"),
        WorkspacePipeline.QUANTIZED_ACTIVATIONS, UNPINNED, _RECALLED,
    ),
)


@dataclass(frozen=True)
class EnvironmentFingerprint:
    """Coarse identity without host or user names."""

    system: str
    machine: str
    python: str
    numpy: str
    cpu_count: int
    device: str


def host_fingerprint() -> EnvironmentFingerprint:
    return EnvironmentFingerprint(
        platform.system(), platform.machine(), platform.python_version(), np.__version__, os.cpu_count() or 0, "cpu"
    )


@dataclass(frozen=True)
class MeasurementRecord:
    subject: str
    workload: str
    source_commit: str
    samples_ns: tuple[int, ...]
    peak_bytes: int
    warmup_count: int
    environment: EnvironmentFingerprint
    origin: Origin

    def __post_init__(self) -> None:
        check_commit(self.source_commit)
        if len(self.samples_ns) < MIN_SAMPLES or min(self.samples_ns) <= 0:
            raise MeasurementError(f"a record needs at least {MIN_SAMPLES} positive nanosecond samples")
        if min(self.peak_bytes, self.warmup_count) < 0:
            raise MeasurementError("peak bytes and warmup count cannot be negative")


@dataclass(frozen=True)
class SampleComparison:
    """``ratio`` is baseline median over candidate median, so above 1 the candidate is faster."""

    ratio: float
    win: bool


def compare_samples(baseline: MeasurementRecord, candidate: MeasurementRecord) -> SampleComparison:
    """A win needs separated quartiles."""
    base, cand = baseline.samples_ns, candidate.samples_ns
    ratio = statistics.median(base) / statistics.median(cand)
    separated = statistics.quantiles(cand, n=4)[2] < statistics.quantiles(base, n=4)[0]
    return SampleComparison(ratio, ratio > 1.0 and separated)


class ClaimVerdict(StrEnum):
    WIN = "win"
    NO_WIN = "no_win"
    REFUSED = "refused"


class RefusalReason(StrEnum):
    NON_DEVICE_ORIGIN = "non_device_origin"
    UNPINNED_COMMIT = "unpinned_commit"
    ENVIRONMENT_MISMATCH = "environment_mismatch"
    WORKLOAD_MISMATCH = "workload_mismatch"


@dataclass(frozen=True)
class ClaimDecision:
    verdict: ClaimVerdict
    reasons: tuple[RefusalReason, ...]
    comparison: SampleComparison | None


def evaluate_device_claim(baseline: MeasurementRecord, candidate: MeasurementRecord) -> ClaimDecision:
    """Any refusal reason withholds the ratio altogether."""
    pair = (baseline, candidate)
    checks = (
        (RefusalReason.NON_DEVICE_ORIGIN, any(record.origin is not Origin.MEASURED_DEVICE for record in pair)),
        (RefusalReason.UNPINNED_COMMIT, any(record.source_commit == UNPINNED for record in pair)),
        (RefusalReason.ENVIRONMENT_MISMATCH, baseline.environment != candidate.environment),
        (RefusalReason.WORKLOAD_MISMATCH, baseline.workload != candidate.workload),
    )
    reasons = tuple(reason for reason, violated in checks if violated)
    if reasons:
        return ClaimDecision(ClaimVerdict.REFUSED, reasons, None)
    comparison = compare_samples(baseline, candidate)
    return ClaimDecision(ClaimVerdict.WIN if comparison.win else ClaimVerdict.NO_WIN, (), comparison)


class HostPipeline(StrEnum):
    DEQUANT_THEN_GEMM = "dequant_then_gemm"
    FUSED_STREAMING = "fused_streaming"


@dataclass(frozen=True)
class ProbeConfig:
    ggml_type: GgmlType
    m: int
    n: int
    k: int
    sample_count: int
    warmup_count: int
    seed: int

    @property
    def materialized_bytes(self) -> int:
        return 4 * self.n * self.k  # the full fp32 weight buffer


def _dequant_then_gemm(weights: bytes, x: np.ndarray, cfg: ProbeConfig) -> np.ndarray:
    return decode_matrix(weights, cfg.ggml_type, cfg.n, cfg.k) @ x.T


def _fused_streaming(weights: bytes, x: np.ndarray, cfg: ProbeConfig) -> np.ndarray:
    layout = layout_for(cfg.ggml_type)
    grid = np.frombuffer(weights, dtype=np.uint8).reshape(cfg.n, -1, layout.block_bytes)
    width = layout.block_weights
    out = np.zeros((cfg.n, cfg.m), dtype=np.float32)
    for column in range(grid.shape[1]):
        out += decode_blocks(grid[:, column], cfg.ggml_type) @ x[:, column * width : (column + 1) * width].T
    return out


HOST_PIPELINES = {HostPipeline.DEQUANT_THEN_GEMM: _dequant_then_gemm, HostPipeline.FUSED_STREAMING: _fused_streaming}


def run_host_probe(pipeline: HostPipeline, cfg: ProbeConfig) -> MeasurementRecord:
    """Time a CPU pipeline, then trace its peak in a separate run."""
    if tracemalloc.is_tracing():
        raise MeasurementError("tracemalloc is already active; timings would be distorted")
    weights = seeded_matrix(cfg.ggml_type, cfg.n, cfg.k, cfg.seed)
    x = np.random.default_rng(cfg.seed).standard_normal((cfg.m, cfg.k), dtype=np.float32)
    run = HOST_PIPELINES[pipeline]
    for _ in range(cfg.warmup_count):
        run(weights, x, cfg)
    samples = []
    for _ in range(cfg.sample_count):
        start = time.perf_counter_ns()
        run(weights, x, cfg)
        samples.append(time.perf_counter_ns() - start)
    tracemalloc.start()
    run(weights, x, cfg)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    workload = f"{cfg.ggml_type.name} M={cfg.m} N={cfg.n} K={cfg.k} seed={cfg.seed}"
    return MeasurementRecord(
        f"host:{pipeline}", workload, UNPINNED, tuple(samples), peak, cfg.warmup_count,
        host_fingerprint(), Origin.MEASURED_HOST_PROBE,
    )
