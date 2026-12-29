"""Data-only catalog of large-M DiT projection shapes.

Every row is FAMILY_DERIVED because no published model config was read for this table.
M values are workload sizes chosen inside 4096..65536, not config values.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from gguf_gemm.gguf_layout import LAYOUTS

M_MIN = 4096
M_MAX = 65536


class CatalogError(ValueError):
    """A catalog row breaks a structural rule."""


class Provenance(StrEnum):
    CONFIG_VERIFIED = "config_verified"
    FAMILY_DERIVED = "family_derived"


class ModelFamily(StrEnum):
    WAN_2_2_A14B = "Wan 2.2 A14B"
    HUNYUAN_VIDEO_1_5 = "HunyuanVideo-1.5"
    LTX_2 = "LTX-2"
    LTX_2_5 = "LTX-2.5"
    FLUX_2 = "Flux.2"
    ALIBABA_MMDIT_IMAGE_2_1 = "AlibabaMMDiT-Image 2.1"


class ProjectionKind(StrEnum):
    ATTENTION = "attention"
    FFN = "ffn"
    FUSED_SINGLE_STREAM = "fused_single_stream"


@dataclass(frozen=True)
class ProjectionShape:
    """One linear layer: weight N x K (out x in) applied to M tokens."""

    model: ModelFamily
    projection: str
    kind: ProjectionKind
    m: int
    n: int
    k: int
    source_ref: str
    provenance: Provenance


_ATTN, _FFN, _FUSED = ProjectionKind.ATTENTION, ProjectionKind.FFN, ProjectionKind.FUSED_SINGLE_STREAM


def _dense(dim: int, ffn: int) -> tuple[tuple[str, ProjectionKind, int, int], ...]:
    return (
        ("attn_qkv", _ATTN, dim, dim), ("attn_proj", _ATTN, dim, dim),
        ("ffn_up", _FFN, ffn, dim), ("ffn_down", _FFN, dim, ffn),
    )


# model, M, origin of the values, then (projection, kind, N, K) rows.
_FAMILIES = (
    (ModelFamily.WAN_2_2_A14B, 32768, "goal ggf-01 value 5120/13824", _dense(5120, 13824)),
    (ModelFamily.HUNYUAN_VIDEO_1_5, 65536, "goal ggf-01 value 2048/8192", _dense(2048, 8192)),
    (ModelFamily.LTX_2, 16384, "goal ggf-01 value 4096/16384", _dense(4096, 16384)),
    (ModelFamily.LTX_2_5, 24576, "assumed equal to LTX-2, goal ggf-01 gives no value", _dense(4096, 16384)),
    (ModelFamily.FLUX_2, 4096, "goal ggf-01 value 6144; FFN split 55296 = 3x6144 + 2x18432 is inferred", (
        ("attn_qkv", _ATTN, 6144, 6144), ("attn_proj", _ATTN, 6144, 6144),
        ("ffn_up", _FFN, 36864, 6144), ("ffn_down", _FFN, 6144, 18432),
        ("single_qkv_mlp", _FUSED, 55296, 6144), ("single_out", _FUSED, 6144, 24576),
    )),
    (ModelFamily.ALIBABA_MMDIT_IMAGE_2_1, 4096, "goal ggf-01 image-family value 3072/12288", _dense(3072, 12288)),
)
SHAPE_CATALOG: tuple[ProjectionShape, ...] = tuple(
    ProjectionShape(
        model, name, kind, m, n, k, f"{origin}; confirm in the {model} transformer config", Provenance.FAMILY_DERIVED
    )
    for model, m, origin, rows in _FAMILIES
    for name, kind, n, k in rows
)


def validate_catalog(rows: tuple[ProjectionShape, ...]) -> None:
    widest = max(layout.block_weights for layout in LAYOUTS.values())
    for row in rows:
        label = f"{row.model} {row.projection}"
        if not M_MIN <= row.m <= M_MAX:
            raise CatalogError(f"{label}: M={row.m} is outside {M_MIN}..{M_MAX}")
        if row.n <= 0 or row.k <= 0 or row.k % widest:
            raise CatalogError(f"{label}: N={row.n}, K={row.k} must be positive with K a multiple of {widest}")
        if not row.source_ref.strip():
            raise CatalogError(f"{label}: source reference is empty")
    for model in ModelFamily:
        kinds = {row.kind for row in rows if row.model is model}
        if not {ProjectionKind.ATTENTION, ProjectionKind.FFN} <= kinds:
            raise CatalogError(f"{model}: needs both attention and FFN rows")


def find_shape(model: ModelFamily, projection: str) -> ProjectionShape:
    matches = [row for row in SHAPE_CATALOG if row.model is model and row.projection == projection]
    if len(matches) != 1:
        raise CatalogError(f"{model} has {len(matches)} rows named {projection}")
    return matches[0]
