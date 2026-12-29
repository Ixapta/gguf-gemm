import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_oracle_and_benchmarks import GOLDEN, TYPES, activations

import gguf_gemm as pkg
from gguf_gemm import comfy_dropin as cd, gguf_layout as gl, native_abi as na, oracle as orc
from gguf_gemm import native_verify as nv, shape_catalog as sc

Q4 = gl.GgmlType.Q4_K
FP16, INT8, FP8 = na.NativePath
LANES = {INT8: orc.PathBLane.INT8, FP8: orc.PathBLane.FP8}
COMBOS = [(kind, path) for path in (FP16, INT8) for kind in TYPES] + [(Q4, FP8)]
CATALOG_K = sorted({row.k for row in sc.SHAPE_CATALOG})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return nv.build_and_inspect(nv.NATIVE_DIR, tmp_path_factory.mktemp("native"), nv.default_nvcc_search())


@pytest.fixture(scope="module")
def library(built):
    return na.load_library(built.host_library)


def test_build_leaves_sources_alone_and_binaries_are_clean(built):
    assert built.source_digests[0] == built.source_digests[1]
    assert built.problems == ()
    present = built.toolchain is nv.ToolchainState.PRESENT
    assert [(item.target, item.problems) for item in built.cuda] == [(name, ()) for name in nv.CUDA_TARGETS] * present
    assert built.not_performed == nv.CUDA_CHECKS * (not present)


def test_absent_toolchain_is_missing_evidence(tmp_path):
    report = nv.build_and_inspect(nv.NATIVE_DIR, tmp_path, "")
    assert (report.toolchain, report.cuda, report.not_performed) == (nv.ToolchainState.ABSENT, (), nv.CUDA_CHECKS)
    assert not list(tmp_path.glob("*cuda*"))


def test_sanitizer_suite_passes_and_catches_the_planted_fault(built):
    suite = nv.run_sanitizer(built.sanitizer, nv.SanitizerMode.SUITE)
    assert (suite.returncode, suite.stderr) == (0, "")
    assert suite.stdout == "combos=12 rejections=21 heap_growth_bytes=0\n"
    fault = nv.run_sanitizer(built.sanitizer, nv.SanitizerMode.OUT_OF_BOUNDS)
    assert fault.returncode != 0 and "heap-buffer-overflow" in fault.stderr


def test_layout_and_workspace_over_the_catalog(library):
    assert len(na.python_layout()) == 21 and na.exported_layout(library) == na.python_layout()
    for row in sc.SHAPE_CATALOG:
        for kind, path in COMBOS:
            space = na.query_workspace(library, path, kind, row.m, row.n, row.k)
            scale_bytes = 0 if path is FP16 else 4 * row.m
            assert [getattr(space, name) for name, _ in space._fields_] == [
                0, 0, scale_bytes, gl.encoded_bytes(kind, row.n, row.k)
            ]


@pytest.mark.parametrize(("kind", "text", "runs"), GOLDEN)
def test_decode_is_bit_exact(library, kind, text, runs):
    size = gl.LAYOUTS[kind].block_bytes
    golden = np.repeat([value for value, _ in runs], [count for _, count in runs]).astype(np.float32)
    assert na.decode_block(library, kind, bytes.fromhex(text)).tobytes() == golden.tobytes()
    raw = gl.seeded_matrix(kind, 1, 256 * 64, 3)
    native = [na.decode_block(library, kind, raw[at : at + size]) for at in range(0, len(raw), size)]
    assert np.concatenate(native).tobytes() == gl.decode_blocks(raw, kind).tobytes()


def parity(library, kind, path, k):
    """(within the gate, same rounding as the oracle)."""
    raw, x = gl.seeded_matrix(kind, 9, k, k), activations(17, k, k)
    y, token_scales = np.empty((17, 9), np.float32), np.empty(17, np.float32)
    assert na.gemm_host(library, path, kind, np.frombuffer(raw, np.uint8), x, y, token_scales) is na.NativeStatus.OK
    if path is FP16:
        report = orc.compare_outputs(y, orc.path_a_reference(raw, kind, 9, k, x).T)
        twin = orc.path_a_candidate(raw, kind, 9, k, x, orc.PATH_A_FLUSH_INTERVAL).T
        return report.passes_path_a, np.array_equal(y, twin)
    oracle = orc.path_b_reference(raw, kind, 9, k, x, LANES[path])
    return orc.compare_outputs(y, oracle.y).passes_path_b, np.array_equal(token_scales, np.ravel(oracle.token_scales))


@pytest.mark.parametrize(("kind", "path"), COMBOS)
def test_host_gemm_matches_the_oracles(library, kind, path):
    assert {k: parity(library, kind, path, k) for k in CATALOG_K} == dict.fromkeys(CATALOG_K, (True, True))


MUTATIONS = {
    "dropped min term": ("return half_to_float(load16(block + 2));", "return 0.0f * load16(block + 2);"),
    "swapped nibbles": (">> (4 * (segment & 1));", ">> (4 * (~segment & 1));"),
    "wrong sub-block scale": ("sub_scale<Type>(block, sub))", "sub_scale<Type>(block, sub ^ 1))"),
}


@pytest.mark.parametrize(("old", "new"), MUTATIONS.values(), ids=MUTATIONS)
def test_mutations_break_parity(tmp_path, old, new):
    native = shutil.copytree(nv.NATIVE_DIR, tmp_path / "native", copy_function=shutil.copyfile)
    header = native / "include" / "ggf_kquant.hpp"
    text = header.read_text()
    assert text.count(old) == 1
    header.write_text(text.replace(old, new))
    nv.build_targets(native, tmp_path / "out", ("host",), "nvcc-unused")
    mutant = na.load_library(tmp_path / "out" / "libggf_host.so")
    assert not parity(mutant, Q4, FP16, 512)[0]


def test_binding_rejects_bad_buffers(library):
    raw, x, y = np.zeros(144, np.uint8), np.ones((2, 256), np.float32), np.full((2, 1), 7, np.float32)
    scales = np.zeros(2, np.float32)
    for bad in (x[:, ::-1], x.astype(np.float64), x[:1]):
        with pytest.raises(na.BufferContractError):
            na.gemm_host(library, INT8, Q4, raw, bad, y, scales)
    with pytest.raises(na.NativeStatusError, match="TOKEN_SCALE_BYTES"):
        na.gemm_host(library, INT8, Q4, raw, x, y, scales[:1])
    assert (y == 7).all()


class FakeTensor:
    def __init__(self, array, **extra):
        self.array, self.shape, self.dtype = array, array.shape, f"torch.{array.dtype}"
        self.device = SimpleNamespace(type="cpu")
        vars(self).update(extra)

    def is_contiguous(self):
        return self.array.flags.c_contiguous

    def detach(self):
        return self

    def numpy(self):
        return self.array

    def new_empty(self, shape):
        return FakeTensor(np.empty(shape, self.array.dtype))


class Layer:
    def __init__(self, **extra):
        raw = np.frombuffer(gl.seeded_matrix(Q4, 3, 512, 1), np.uint8)
        self.weight = FakeTensor(raw, **{"tensor_type": 12, "tensor_shape": (3, 512), "patches": [], **extra})
        self.bias = FakeTensor(np.arange(3, dtype=np.float32))

    def forward_ggml_cast_weights(self, *args, **kwargs):
        return self, args, kwargs


ORIGINAL = Layer.forward_ggml_cast_weights
ACTS = activations(8, 512, 2).reshape(2, 4, 512)
X = FakeTensor(ACTS)
DELEGATED = {
    "PATCHED_WEIGHT": ({"patches": ["lora"]}, X),
    "UNSUPPORTED_TYPE": ({"tensor_type": 2}, X),
    "SHAPE": ({"tensor_shape": (3, 256)}, X),
    "K_ALIGNMENT": ({"tensor_shape": (3, 500)}, FakeTensor(ACTS[..., :500].copy())),
    "NON_CONTIGUOUS": ({}, FakeTensor(ACTS[:, ::2])),
    "UNSUPPORTED_DTYPE": ({}, FakeTensor(ACTS, dtype="torch.bfloat16")),
    "DEVICE": ({}, FakeTensor(ACTS, device=SimpleNamespace(type="cuda"))),
}


@pytest.fixture
def engine(library):
    engine = cd.HostEngine(library, FP16)
    cd.install_dropin(Layer, engine)
    yield engine
    cd.uninstall_dropin(Layer)
    assert Layer.forward_ggml_cast_weights is ORIGINAL


@pytest.mark.parametrize("reason", DELEGATED)
def test_dropin_delegates_unchanged(engine, reason):
    extra, x = DELEGATED[reason]
    layer = Layer(**extra)
    assert cd.decide_route(layer, x, engine) == f"DELEGATE_{reason}"
    assert layer.forward_ggml_cast_weights(x) == (layer, (x,), {})


def test_dropin_fuses_a_valid_layer(engine):
    layer, x, nan = Layer(), X, FakeTensor(ACTS * np.float32(np.nan))
    assert cd.decide_route(layer, x, engine) == "FUSED"
    assert cd.decide_route(layer, x, None) == "DELEGATE_NO_NATIVE_LIBRARY"
    out = layer.forward_ggml_cast_weights(x).array
    reference = orc.path_a_reference(layer.weight.array, Q4, 3, 512, ACTS.reshape(8, 512)).T + np.arange(3)
    assert out.shape == (2, 4, 3) and orc.compare_outputs(out.reshape(8, 3), reference).passes_path_a
    half = layer.forward_ggml_cast_weights(FakeTensor(ACTS.astype(np.float16))).array
    assert half.dtype == np.float16 and orc.compare_outputs(half.reshape(8, 3), reference).passes_path_a
    assert layer.forward_ggml_cast_weights(nan) == (layer, (nan,), {})
    assert layer.forward_ggml_cast_weights(x, 1, flag=x) == (layer, (x, 1), {"flag": x})
    with pytest.raises(cd.DropinStateError):
        cd.install_dropin(Layer, engine)
    with pytest.raises(cd.DropinStateError):
        cd.uninstall_dropin(type("Plain", (Layer,), {}))


def test_no_device_code_is_reachable_from_python(library):
    text = "".join(path.read_text() for path in Path(pkg.__file__).parent.glob("*.py"))
    assert "ggf_gemm_launch" not in text and not hasattr(library, "ggf_gemm_launch")
    assert "libcuda" not in Path("/proc/self/maps").read_text()
