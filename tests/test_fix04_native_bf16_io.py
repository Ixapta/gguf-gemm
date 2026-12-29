"""Offline v5 ABI, BF16 overflow and dispatch regressions."""

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gguf_gemm import gguf_layout as gl, torch_api as api, v5_cuda_bridge as v5
from test_fix03_bf16_overflow_guard import (
    BF16, F16, F32, FAKE_TORCH, K, N, Q4, Q6, Q8, FakeTensor, FakeV5Library, activations, assert_accurate,
    layer, memory, to_storage,
)


def test_bf16_abi(tmp_path):
    i, q, p = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p
    args = (i, i, q, q, q, p, p, p, p, ctypes.c_size_t, p)
    assert v5._SIGNATURES["ggf_v5_launch_bf16"] == (i, args)
    if Path("/usr/local/cuda/bin/nvcc").is_file():
        build = subprocess.run(["env", f"OUT_DIR={tmp_path}", v5.NATIVE_V5_DIR / "build_v5.sh"],
                               check=True, capture_output=True, text=True)
        families = v5.V5_UNITS["ggf_v5_path_a"] | v5.V5_UNITS["ggf_v5_path_b"]
        kernels, problems = v5.audit_ptxas_log(build.stderr, families)
        assert not problems
        assert len(kernels) == len(v5.parse_ptxas_registers(build.stderr)) == v5.EXPECTED_V5_KERNEL_COUNT == 28
        probe = (
            "import ctypes, sys; from pathlib import Path; "
            "from gguf_gemm import v5_cuda_bridge as v5; "
            "i, q, p = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p; "
            "args = (i, i, q, q, q, p, p, p, p, ctypes.c_size_t, p); "
            "lib = v5.load_v5_library(Path(sys.argv[1])); "
            "assert lib.ggf_v5_abi_version() == 5 and hasattr(lib, 'ggf_v5_launch_bf16'); "
            "launch = lib.ggf_v5_launch_bf16; "
            "assert (launch.restype, launch.argtypes) == (i, args); "
            f"assert launch(0, {int(Q4)}, 1, {N}, {K - 1}, None, None, None, None, 0, None) == -1; "
            f"assert launch(0, {int(Q4)}, 1, {N}, {K}, None, None, None, None, 0, None) == -4; "
            f"assert launch(0, {int(Q4)}, 1, {N}, {K}, 16, 18, 32, None, 0, None) == -4; "
            f"assert launch(5, {int(Q4)}, 1, {N}, {K}, 16, 32, 48, None, 0, None) == -3"
        )
        subprocess.run([sys.executable, "-B", "-c", probe, str(tmp_path / "libggf_v5.so")],
                       check=True, env=dict(os.environ, PYTHONPATH=str(Path(v5.__file__).resolve().parents[1])))


def bf16_bits(values):
    return (to_storage(values, BF16).view(np.uint32) >> 16).astype(np.uint16)


def widen(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


class CountingFakeTensor(FakeTensor):
    """Expose two-byte elements to the ABI and fail on the first prescale or rescale operation."""

    def __init__(self, values, dtype):
        self.dtype = dtype
        self.storage = bf16_bits(values) if dtype == BF16 else to_storage(values, dtype)
        self.shape = self.storage.shape

    @property
    def data(self):
        return widen(self.storage) if self.dtype == BF16 else self.storage

    def data_ptr(self):
        return self.storage.ctypes.data

    def reshape(self, *shape):
        return CountingFakeTensor(self.data.reshape(*shape), self.dtype)

    def to(self, dtype):
        assert self.dtype == dtype == F16
        return self

    def forbidden(self, *args):
        raise AssertionError("unexpected activation reduction or scaling")

    abs = max = __mul__ = __truediv__ = forbidden


class FakeV5Bf16Library(FakeV5Library):
    def __init__(self, status=0):
        super().__init__(status=status)
        self.calls = []

    def ggf_v5_launch(self, *args):
        self.calls.append((F16, args[0]))
        return super().ggf_v5_launch(*args)

    def ggf_v5_launch_bf16(self, path, kind, m, n, k, weight, acts, y, scratch, size, stream):
        self.calls.append((BF16, path))
        assert size >= 64 and stream == 7 and not any(p % 16 for p in (weight, acts, y, scratch))
        x = widen(memory(acts, (m, k), np.uint16))
        packed = memory(weight, gl.encoded_bytes(kind, n, k), np.uint8)
        w = gl.decode_matrix(packed, kind, n, k)
        memory(y, (m, n), np.uint16)[...] = bf16_bits(x @ w.T)
        return self.status


class Engine(api.V5Engine):
    def _run_native(self, *args):
        torch = SimpleNamespace(**vars(FAKE_TORCH))
        torch.empty = lambda shape, dtype, device: (
            CountingFakeTensor(np.zeros(shape), dtype) if dtype == BF16 else FakeTensor(np.zeros(shape), dtype)
        )
        return super()._run_native(*args, torch_mod=torch)


def engine(status=0):
    return Engine(api.OutlierSafeConfig(), api.ExecutionBackend.CUDA_V5_NATIVE, FakeV5Bf16Library(status))


@pytest.mark.parametrize(("kind", "path"), [(Q4, 5), (Q6, 2), (Q8, 0)])
def test_large_bf16_output_without_casts(kind, path):
    target, eng = layer(kind), engine()
    # Unit weights give a dot product of 14.25 * 4992, rounding to 71168 in BF16.
    fields = gl.unpack_blocks(target.weight.data, kind)
    fields.d_bits.fill(np.float16(1).view(np.uint16))
    fields.scales.fill(1)
    fields.mins.fill(0)
    fields.codes.fill(gl.layout_for(kind).code_offset + 1)
    target.weight.data[:] = np.frombuffer(gl.pack_blocks(fields), np.uint8)
    row = np.zeros(K)
    row[:14], row[14] = 4992, 1248
    x = CountingFakeTensor([[row, -row]], BF16)
    route = api.LayerRoute.V5_INT8_BAND if path == 2 else eng.route(target, x)
    y = eng.run(route, target, x)
    assert eng.library.calls == [(BF16, path)]
    assert np.abs(x.data).max() == 4992 and y.dtype == BF16
    assert np.isfinite(y.data).all() and np.abs(y.data).max() == 71168 > 65504
    reference = x.data.astype(np.float64) @ gl.decode_matrix(target.weight.data, kind, N, K).T
    np.testing.assert_allclose(y.data, reference, rtol=1 / 256)


def test_fp16_direct_and_fp32_prescaled():
    eng, target = engine(), layer()
    x = CountingFakeTensor(activations(F16, 100).data, F16)
    y = eng.run(eng.route(target, x), target, x)
    np.testing.assert_array_equal(eng.library.acts, x.data.reshape(-1, K))
    assert_accurate(y, x, target)
    x = activations(F32, 1e6)
    assert_accurate(eng.run(eng.route(target, x), target, x), x, target)
    assert np.abs(eng.library.acts).max() == 16384
    assert eng.library.calls == [(F16, 0), (F16, 0)]


def test_bf16_launch_error():
    eng, target, x = engine(-5), layer(), CountingFakeTensor(np.ones((1, K)), BF16)
    with pytest.raises(api.PatchError, match="ggf_v5_launch_bf16.*returned -5"):
        eng.run(eng.route(target, x), target, x)
