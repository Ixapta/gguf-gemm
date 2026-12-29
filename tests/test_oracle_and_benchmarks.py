from __future__ import annotations

import ast
import json
import math
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import gguf_gemm as pkg
from gguf_gemm import gguf_layout as gl
from gguf_gemm import oracle as orc
from gguf_gemm import shape_catalog as sc
from gguf_gemm import bench_contract as sh
from gguf_gemm import workspace as ws

Q4, Q5, Q6, Q8 = TYPES = (gl.GgmlType.Q4_K, gl.GgmlType.Q5_K, gl.GgmlType.Q6_K, gl.GgmlType.Q8_0)
INT8, FP8 = orc.PathBLane.INT8, orc.PathBLane.FP8


def activations(m: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((m, k), dtype=np.float32)


# Derived by hand from the ggml bit layout, never produced by pack_blocks. Expected weights are
# (value, repeat) runs. Q4_K/Q5_K: d=1.0, dmin=0.5, sc=[1,2,3,4,17,34,51,12], mn=[5,6,7,8,33,18,9,60].
KQ_HEAD = "003c0038" + "4182c304" + "854607c8" + "112293cc"
KQ_CODES = "f0" + "21" * 30 + "0f" + "43" * 32 + "65" * 32 + "9a" + "87" * 31
GOLDEN = (
    (Q4, KQ_HEAD + KQ_CODES, (
        (-2.5, 1), (-1.5, 30), (12.5, 1), (27, 1), (1, 30), (-3, 1), (5.5, 32), (12, 32),
        (68.5, 32), (195, 32), (505.5, 1), (352.5, 31), (78, 1), (66, 31),
    )),
    # qh bytes 0..7 each set one bit: fifth bits land on weights 0, 33, 66, 99, 132, 165, 198, 231.
    (Q5, KQ_HEAD + "0102040810204080" + "00" * 24 + KQ_CODES, (
        (13.5, 1), (-1.5, 30), (12.5, 1), (27, 1), (33, 1), (1, 29), (-3, 1), (5.5, 2), (53.5, 1), (5.5, 29),
        (12, 3), (76, 1), (12, 28), (68.5, 4), (340.5, 1), (68.5, 27), (195, 5), (739, 1), (195, 26),
        (505.5, 1), (352.5, 5), (1168.5, 1), (352.5, 25), (78, 1), (66, 6), (258, 1), (66, 24),
    )),
    # d=0.25, sc=[1,2,-1,4,8,-2,127,-128,3,5,-4,6,7,-3,16,10]; qh=e4 gives high bits 0,1,2,3 to groups 0..3.
    (Q6, "f0" + "21" * 31 + "43" * 32 + "65" * 32 + "87" * 32 + "e4" * 32 + "1b" * 31 + "c0"
     + "0102ff0408fe7f800305fc0607fd100a" + "0034", (
        (-8, 1), (-7.75, 15), (-15.5, 16), (3.25, 16), (-13, 16), (30, 1), (4, 15), (-1, 16), (635, 16), (-640, 16),
        (15.75, 16), (26.25, 15), (-33.75, 1), (-7, 16), (10.5, 15), (-37.5, 1), (-17.5, 16), (7.5, 15), (19.5, 1),
        (-96, 16), (-60, 15), (60, 1),
    )),
    # d=0x3555=1365/4096, codes 0, 1, -1, 127, -128, then 2.
    (Q8, "5535" + "0001ff7f80" + "02" * 27, (
        (0, 1), (0.333251953125, 1), (-0.333251953125, 1), (42.322998046875, 1), (-42.65625, 1), (0.66650390625, 27),
    )),
)


@pytest.mark.parametrize(("kind", "text", "runs"), GOLDEN)
def test_golden_vectors_decode_bit_exactly(kind, text, runs) -> None:
    raw = bytes.fromhex(text)
    expected = np.repeat([value for value, _ in runs], [count for _, count in runs]).astype(np.float32).tobytes()
    assert gl.decode_blocks(raw, kind).tobytes() == expected
    assert np.array(orc.scalar_decode(raw, kind), dtype=np.float32).tobytes() == expected
    assert gl.pack_blocks(gl.unpack_blocks(raw, kind)) == raw


def constant_fields(kind: gl.GgmlType, end: int) -> gl.BlockFields:
    """One block with every field at the low (0) or high (1) end of its range."""
    lay = gl.LAYOUTS[kind]
    return gl.BlockFields(
        kind, np.full(1, 0xFFFF * end), np.full(1, 0xFFFF * end * (lay.min_range[1] > 0)),
        np.full((1, lay.sub_blocks), lay.scale_range[end]), np.full((1, lay.sub_blocks), lay.min_range[end]),
        np.full((1, lay.block_weights), lay.code_range[end]),
    )


@pytest.mark.parametrize(("kind", "size", "count"), [(Q4, 144, 256), (Q5, 176, 256), (Q6, 210, 256), (Q8, 34, 32)])
def test_block_sizes_and_round_trip(kind, size, count) -> None:
    lay = gl.LAYOUTS[kind]
    assert (lay.block_bytes, lay.block_weights, sum(f.size for f in lay.fields)) == (size, count, size)
    low, high = constant_fields(kind, 0), constant_fields(kind, 1)
    bits = np.random.default_rng(5).integers(0, 0x10000, (2, 64))
    seeded = replace(gl.seeded_fields(kind, 64, 5), d_bits=bits[0], dmin_bits=bits[1] * (lay.min_range[1] > 0))
    zeros = replace(low, scales=np.maximum(low.scales, 0), codes=np.maximum(low.codes, 0))
    for fields in (seeded, low, high, zeros):
        raw = gl.pack_blocks(fields)
        back = gl.unpack_blocks(raw, kind)
        assert len(raw) == size * len(fields.d_bits)
        for name in ("d_bits", "dmin_bits", "scales", "mins", "codes"):
            np.testing.assert_array_equal(getattr(back, name), getattr(fields, name))
    assert gl.pack_blocks(zeros) == bytes(size)


@pytest.mark.parametrize("k", sorted({row.k for row in sc.SHAPE_CATALOG}))
@pytest.mark.parametrize("kind", TYPES)
def test_oracles_agree_at_full_catalog_k(kind, k) -> None:
    raw, x = gl.seeded_matrix(kind, 6, k, k), activations(8, k, k)
    reference = orc.path_a_reference(raw, kind, 6, k, x)
    report = orc.compare_outputs(orc.path_a_candidate(raw, kind, 6, k, x, orc.PATH_A_FLUSH_INTERVAL), reference)
    assert reference.dtype == np.float64 and reference.shape == (6, 8)
    assert report.passes_path_a, report

    small = gl.seeded_matrix(kind, 2, k, k + 1)
    for lane, dtype in ((INT8, np.int32), (FP8, np.float64)):
        fast = orc.path_b_reference(small, kind, 2, k, x[:2], lane)
        slow = orc.path_b_scalar(small, kind, 2, k, x[:2], lane)
        supported = lane is INT8 or kind is Q4
        expected = orc.PathBStatus.OK if supported else orc.PathBStatus.UNSUPPORTED_FP8_CODES
        assert fast.status is slow.status is expected and (fast.y is not None) == supported
        if supported:
            assert fast.y.shape == (2, 2) and orc.compare_outputs(fast.y, slow.y).passes_path_b
            assert fast.s.dtype == fast.b.dtype == dtype
            np.testing.assert_array_equal(fast.s, slow.s)
            np.testing.assert_array_equal(fast.b, slow.b)


@pytest.mark.parametrize(
    ("kind", "s_abs", "b_abs"), [(Q4, 30723840, 2048256), (Q5, 63495936, 2048256), (Q6, 133169152, 0), (Q8, 520192, 0)]
)
def test_worst_case_sums_are_reached_and_fit_int32(kind, s_abs, b_abs) -> None:
    bound = orc.worst_case_sums(kind)
    assert (bound.s_abs, bound.b_abs, bound.fits_int32) == (s_abs, b_abs, True)
    lay, unit = gl.LAYOUTS[kind], {"d_bits": np.array([0x3C00]), "dmin_bits": np.array([0])}
    peaks = []
    for end in (0, 1):
        raw = gl.pack_blocks(replace(constant_fields(kind, end), **unit))
        result = orc.path_b_reference(raw, kind, 1, lay.block_weights, np.ones((1, lay.block_weights)), INT8)
        peaks.append((abs(int(result.s[0, 0, 0])), abs(int(result.b[0, 0, 0]))))
    assert max(peaks) == (s_abs, b_abs)


def test_activation_quantizers_and_zero_tokens() -> None:
    for kind, lay in gl.LAYOUTS.items():
        codes = {abs(code - lay.code_offset) for code in range(lay.code_range[0], lay.code_range[1] + 1)}
        assert (codes <= set(orc.E4M3_VALUES)) == (kind in orc.FP8_TYPES) == (kind is Q4)
    halves = np.array([[127, 0.5, 1.5, 2.5, -0.5, -1.5, -127]], dtype=np.float32)
    assert orc.quantize_int8(halves)[1].tolist() == [[127, 0, 2, 2, 0, -2, -127]]
    # 17 and 19 tie between E4M3 neighbours; 2^-10 ties between 0 and the smallest subnormal.
    ties = np.array([[448, 17, 19, 15, -430, 2**-10, 3 * 2**-10]], dtype=np.float32)
    assert orc.quantize_e4m3(ties)[1].tolist() == [[448, 16, 20, 15, -416, 0, 2**-8]]
    x = activations(3, 512, 1)
    x[1] = 0
    for kind, lane in [(kind, INT8) for kind in TYPES] + [(Q4, FP8)]:
        for run in (orc.path_b_reference, orc.path_b_scalar):
            result = run(gl.seeded_matrix(kind, 2, 512, 3), kind, 2, 512, x, lane)
            assert result.token_scales[1] == 0 and not result.y[1].any() and result.y[0].all()


RAW, X_OK = gl.seeded_matrix(Q4, 2, 256, 0), activations(2, 256, 0)
RUNNERS = (
    (orc.path_a_reference, ()), (orc.path_a_candidate, (64,)),
    (orc.path_b_reference, (INT8,)), (orc.path_b_scalar, (INT8,)),
)
BAD_INPUTS = (
    (gl.TruncatedBufferError, RAW[:-1], 256, X_OK),
    (gl.BufferSizeError, RAW + b"\0", 256, X_OK),
    (gl.MisalignedRowError, RAW, 250, X_OK[:, :250]),
    (orc.ActivationShapeError, RAW, 256, X_OK[:, :128]),
    (orc.NonFiniteActivationError, RAW, 256, np.where(X_OK == X_OK[1, 7], np.nan, X_OK)),
    (orc.NonFiniteActivationError, RAW, 256, np.where(X_OK == X_OK[0, 3], -np.inf, X_OK)),
)
REJECTIONS = [
    (error, partial(run, raw, Q4, 2, k, x, *tail)) for error, raw, k, x in BAD_INPUTS for run, tail in RUNNERS
] + [
    (gl.TruncatedBufferError, lambda: gl.decode_blocks(RAW[:100], Q4)),
    (gl.UnsupportedTypeError, lambda: gl.decode_blocks(RAW, 2)),
    (gl.NonFiniteScaleError, lambda: gl.decode_blocks(b"\xff" * 144, Q4)),
    (gl.FieldRangeError, lambda: gl.pack_blocks(replace(constant_fields(Q4, 1), codes=np.full((1, 256), 16)))),
    (orc.FlushIntervalError, lambda: orc.path_a_candidate(RAW, Q4, 2, 256, X_OK, 257)),
    (orc.Fp16RangeError, lambda: orc.path_a_candidate(RAW, Q4, 2, 256, X_OK * 1e6, 256)),
    (sc.CatalogError, lambda: sc.validate_catalog((replace(sc.SHAPE_CATALOG[0], m=4095),))),
    (sc.CatalogError, lambda: sc.validate_catalog(sc.SHAPE_CATALOG[:4])),
    (sh.MeasurementError, lambda: replace(sh.BASELINES[0], pinned_commit="main")),
]


def test_invalid_inputs_raise_specific_errors() -> None:
    for error, call in REJECTIONS:
        with pytest.raises(error) as caught:
            call()
        assert caught.type is error


def test_mixed_file_dispatch_follows_stored_type() -> None:
    for (mix, role), policy_type in gl.SYNTHETIC_MIX_POLICY.items():
        for stored in TYPES:
            raw = gl.seeded_matrix(stored, 2, 256, 9)
            tensor = gl.TensorRecord("blk.0", role, int(stored), 2, 256, raw)
            decision = gl.resolve_dispatch(tensor, mix)
            assert (decision.ggml_type, decision.policy_type) == (stored, policy_type)
            np.testing.assert_array_equal(gl.decode_tensor(tensor, mix), gl.decode_matrix(raw, stored, 2, 256))
    bias = gl.TensorRecord("bias", gl.TensorRole.BIAS, 1, 1, 3, bytes.fromhex("003c00c00038"))
    assert gl.decode_tensor(bias, gl.FileMix.Q4_K_M).tolist() == [[1.0, -2.0, 0.5]]
    with pytest.raises(gl.MisalignedRowError):
        gl.decode_tensor(replace(bias, stored_type=int(Q4)), gl.FileMix.Q4_K_M)


def test_catalog_rows_and_provenance() -> None:
    sc.validate_catalog(sc.SHAPE_CATALOG)
    assert {row.model for row in sc.SHAPE_CATALOG} == set(sc.ModelFamily) and len(sc.ModelFamily) == 6
    assert all(row.k % 256 == 0 and 4096 <= row.m <= 65536 and row.source_ref for row in sc.SHAPE_CATALOG)
    assert {row.provenance for row in sc.SHAPE_CATALOG} == {sc.Provenance.FAMILY_DERIVED}


@pytest.mark.parametrize(
    ("model", "projection", "kind", "encoded", "dequant", "scales", "act_blocks"),
    [
        (sc.ModelFamily.WAN_2_2_A14B, "ffn_up", Q5, 48_660_480, 141_557_760, 131_072, 188_743_680),
        (sc.ModelFamily.HUNYUAN_VIDEO_1_5, "ffn_up", Q8, 17_825_792, 33_554_432, 262_144, 150_994_944),
        (sc.ModelFamily.FLUX_2, "single_qkv_mlp", Q4, 191_102_976, 679_477_248, 16_384, 28_311_552),
        (sc.ModelFamily.FLUX_2, "single_out", Q6, 123_863_040, 301_989_888, 16_384, 113_246_208),
    ],
)
def test_workspace_matches_hand_counts(model, projection, kind, encoded, dequant, scales, act_blocks) -> None:
    pipe = ws.WorkspacePipeline
    for pipeline, expected in (
        (pipe.FUSED_FP16_ACC, (0, 0, 0)), (pipe.FUSED_W4A8, (0, 0, scales)), (pipe.KERNEL_DEQUANT, (dequant, 0, 0)),
        (pipe.EAGER_DEQUANT, (dequant, dequant // 2, 0)), (pipe.QUANTIZED_ACTIVATIONS, (0, act_blocks, 0)),
    ):
        r = ws.account_workspace(sc.find_shape(model, projection), kind, pipeline)
        parts = (r.temporary_dequant_bytes, r.framework_intermediate_bytes, r.caller_token_scale_bytes)
        assert (r.encoded_weight_bytes, parts, r.temporary_bytes) == (encoded, expected, sum(expected[:2]))


def test_host_probe_is_a_real_measurement() -> None:
    cfg = sh.ProbeConfig(Q4, m=16, n=64, k=4096, sample_count=9, warmup_count=2, seed=1)
    base, fused = (sh.run_host_probe(pipeline, cfg) for pipeline in sh.HostPipeline)
    for record in (base, fused):
        assert record.origin is sh.Origin.MEASURED_HOST_PROBE and record.warmup_count == 2
        assert len(record.samples_ns) == 9 and len(set(record.samples_ns)) > 1
    assert base.peak_bytes >= cfg.materialized_bytes == 1_048_576 > fused.peak_bytes > 0
    raw, x = gl.seeded_matrix(Q4, 64, 4096, 1), activations(16, 4096, 1)
    outputs = [run(raw, x, cfg) for run in sh.HOST_PIPELINES.values()]
    assert orc.compare_outputs(outputs[1], outputs[0]).norm_linf < 1e-5


def test_saved_evidence_replays(tmp_path) -> None:
    """Saved ground truth must hold up against the independent implementations."""
    shape, x = (Q4, 2, 512), activations(2, 512, 4)
    raw = gl.seeded_matrix(*shape, 4)
    b = orc.path_b_reference(raw, *shape, x, INT8)
    arrays = {"w": gl.decode_blocks(raw, Q4), "y_a": orc.path_a_reference(raw, *shape, x), "s": b.s, "b": b.b}
    np.savez(tmp_path / "oracle.npz", raw=np.frombuffer(raw, np.uint8), x=x, **arrays)
    with np.load(tmp_path / "oracle.npz") as archive:
        saved = dict(archive)
    raw, x = saved["raw"].tobytes(), saved["x"]
    slow = orc.path_b_scalar(raw, *shape, x, INT8)
    assert np.array_equal(slow.s, saved["s"]) and np.array_equal(slow.b, saved["b"])
    assert saved["w"][0].tolist() == orc.scalar_decode(raw[:144], Q4)
    assert orc.compare_outputs(orc.path_a_candidate(raw, *shape, x, 32), saved["y_a"]).passes_path_a

    probe = sh.run_host_probe(sh.HostPipeline.FUSED_STREAMING, sh.ProbeConfig(Q4, 2, 2, 512, 5, 1, 4))
    report = ws.account_workspace(sc.SHAPE_CATALOG[0], Q4, ws.WorkspacePipeline.FUSED_W4A8)
    path = tmp_path / "records.json"
    path.write_text(json.dumps([asdict(probe), asdict(report)]), encoding="utf-8")
    record, counts = json.loads(path.read_text(encoding="utf-8"))
    assert (record["origin"], tuple(record["samples_ns"])) == ("measured_host_probe", probe.samples_ns)
    assert (counts["temporary_dequant_bytes"], counts["caller_token_scale_bytes"]) == (0, 131_072)


def test_device_claims_need_device_origin_and_pins() -> None:
    assert len(sh.BASELINES) == 4 and {b.pinned_commit for b in sh.BASELINES} == {sh.UNPINNED}
    assert all(b.license and len(b.pipeline_stages) >= 3 for b in sh.BASELINES)
    slow = sh.MeasurementRecord(
        "base", "w", "a" * 40, (200, 210, 205, 220, 215), 0, 1, sh.host_fingerprint(), sh.Origin.MEASURED_DEVICE
    )
    fast = replace(slow, source_commit="b" * 40, samples_ns=(100, 101, 99, 103, 102))
    accepted = sh.evaluate_device_claim(slow, fast)
    assert accepted.verdict is sh.ClaimVerdict.WIN and accepted.comparison.ratio == 210 / 101
    same = sh.evaluate_device_claim(slow, slow)
    assert (same.verdict, same.comparison) == (sh.ClaimVerdict.NO_WIN, sh.SampleComparison(1.0, False))
    why = sh.RefusalReason
    for changes, reason in (
        ({"origin": sh.Origin.ANALYTIC_MODEL}, why.NON_DEVICE_ORIGIN),
        ({"origin": sh.Origin.MEASURED_HOST_PROBE}, why.NON_DEVICE_ORIGIN),
        ({"source_commit": sh.UNPINNED}, why.UNPINNED_COMMIT),
        ({"workload": "other"}, why.WORKLOAD_MISMATCH),
        ({"environment": replace(slow.environment, device="other")}, why.ENVIRONMENT_MISMATCH),
    ):
        for pair in ((replace(slow, **changes), fast), (slow, replace(fast, **changes))):
            assert sh.evaluate_device_claim(*pair) == sh.ClaimDecision(sh.ClaimVerdict.REFUSED, (reason,), None)


def edit_fields(edit: Callable[[gl.BlockFields], dict], raw: bytes, kind: gl.GgmlType) -> bytes:
    fields = gl.unpack_blocks(raw, kind)
    return gl.pack_blocks(replace(fields, **edit(fields)))


def edit_bytes(name: str, edit: Callable[[np.ndarray], np.ndarray], raw: bytes, kind: gl.GgmlType) -> bytes:
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, gl.LAYOUTS[kind].block_bytes).copy()
    spec = {field.name: field for field in gl.LAYOUTS[kind].fields}[name]
    part = blocks[:, spec.offset : spec.offset + spec.size]
    part[:] = edit(part)
    return blocks.tobytes()


CORRUPTIONS = {
    "swapped_scale_min": (partial(edit_fields, lambda f: {"scales": f.mins, "mins": f.scales}), (Q4, Q5)),
    "permuted_scales": (partial(edit_fields, lambda f: {"scales": np.roll(f.scales, 1, axis=1)}), (Q4, Q5, Q6)),
    "reversed_nibbles": (partial(edit_bytes, "qs", lambda b: (b >> 4) | (b << 4)), (Q4, Q5)),
    "reversed_nibbles_ql": (partial(edit_bytes, "ql", lambda b: (b >> 4) | (b << 4)), (Q6,)),
    "dropped_min": (partial(edit_bytes, "dmin", np.zeros_like), (Q4, Q5)),
}


@pytest.mark.parametrize(("corrupt", "kinds"), CORRUPTIONS.values(), ids=CORRUPTIONS)
def test_corruptions_fail_both_oracles(corrupt, kinds) -> None:
    x = activations(4, 4096, 2)
    for kind in kinds:
        raw = gl.seeded_matrix(kind, 4, 4096, 2)
        ref_a = orc.path_a_reference(raw, kind, 4, 4096, x)
        ref_b = orc.path_b_scalar(raw, kind, 4, 4096, x, INT8).y
        for data, expected in ((raw, True), (corrupt(raw, kind), False)):
            y_a = orc.path_a_candidate(data, kind, 4, 4096, x, orc.PATH_A_FLUSH_INTERVAL)
            report_a = orc.compare_outputs(y_a, ref_a)
            report_b = orc.compare_outputs(orc.path_b_reference(data, kind, 4, 4096, x, INT8).y, ref_b)
            assert (report_a.passes_path_a, report_b.passes_path_b) == (expected, expected)


def test_error_metric_edge_cases() -> None:
    zero, one = np.zeros((1, 2)), np.array([[1.0, -4.0]])
    assert orc.compare_outputs(zero, zero) == orc.ErrorReport(0.0, 0.0, 1.0)
    scaled = orc.compare_outputs(one * 1.5, one)
    assert (scaled.norm_linf, scaled.abs_linf) == (0.5, 2.0)
    assert orc.compare_outputs(one, zero).norm_linf == math.inf == orc.compare_outputs(one * np.nan, one).norm_linf


def test_package_exports_and_import_surface() -> None:
    assert pkg.__version__ == "0.1.0" and all(hasattr(pkg, name) for name in pkg.__all__)
    allowed = set(sys.stdlib_module_names) | {"numpy", pkg.__name__}
    for path in Path(pkg.__file__).parent.glob("*.py"):
        nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
        roots = {alias.name.split(".")[0] for node in nodes if isinstance(node, ast.Import) for alias in node.names}
        roots |= {node.module.split(".")[0] for node in nodes if isinstance(node, ast.ImportFrom)}
        assert roots <= allowed and not any(isinstance(node, ast.Try) for node in nodes)
