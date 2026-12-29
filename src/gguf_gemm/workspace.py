"""Analytic per-shape workspace accounting. These are computed byte counts, not measurements."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from gguf_gemm.gguf_layout import GgmlType, encoded_bytes
from gguf_gemm.shape_catalog import ProjectionShape

TOKEN_SCALE_BYTES = 4
Q8_1_BLOCK_WEIGHTS = 32
Q8_1_BLOCK_BYTES = 36


class WorkspacePipeline(StrEnum):
    FUSED_FP16_ACC = "fused_fp16_acc"
    FUSED_W4A8 = "fused_w4a8"
    EAGER_DEQUANT = "eager_dequant"
    KERNEL_DEQUANT = "kernel_dequant"
    QUANTIZED_ACTIVATIONS = "quantized_activations"


@dataclass(frozen=True)
class PipelineCost:
    dequant_per_weight: int  # 16-bit dequantized weight buffer handed to the GEMM
    framework_per_weight: int  # uint8 code tensor alive while an eager framework scales it
    framework_per_act_block: int  # activations requantized to 36-byte blocks of 32 values
    token_scale_vectors: int  # caller-owned fp32 vectors of length M


PIPELINE_COSTS: dict[WorkspacePipeline, PipelineCost] = {
    WorkspacePipeline.FUSED_FP16_ACC: PipelineCost(0, 0, 0, 0),
    WorkspacePipeline.FUSED_W4A8: PipelineCost(0, 0, 0, 1),
    WorkspacePipeline.EAGER_DEQUANT: PipelineCost(2, 1, 0, 0),
    WorkspacePipeline.KERNEL_DEQUANT: PipelineCost(2, 0, 0, 0),
    WorkspacePipeline.QUANTIZED_ACTIVATIONS: PipelineCost(0, 0, Q8_1_BLOCK_BYTES, 0),
}


@dataclass(frozen=True)
class WorkspaceReport:
    shape: ProjectionShape
    ggml_type: GgmlType
    pipeline: WorkspacePipeline
    encoded_weight_bytes: int
    temporary_dequant_bytes: int
    framework_intermediate_bytes: int
    caller_token_scale_bytes: int

    @property
    def temporary_bytes(self) -> int:
        """Bytes the pipeline allocates itself; the caller-owned scale vector is excluded."""
        return self.temporary_dequant_bytes + self.framework_intermediate_bytes


def account_workspace(shape: ProjectionShape, ggml_type: int, pipeline: WorkspacePipeline) -> WorkspaceReport:
    encoded = encoded_bytes(ggml_type, shape.n, shape.k)
    cost = PIPELINE_COSTS[pipeline]
    weights = shape.n * shape.k
    act_blocks = shape.m * (shape.k // Q8_1_BLOCK_WEIGHTS)
    return WorkspaceReport(
        shape, GgmlType(ggml_type), pipeline, encoded,
        temporary_dequant_bytes=weights * cost.dequant_per_weight,
        framework_intermediate_bytes=weights * cost.framework_per_weight + act_blocks * cost.framework_per_act_block,
        caller_token_scale_bytes=TOKEN_SCALE_BYTES * shape.m * cost.token_scale_vectors,
    )
