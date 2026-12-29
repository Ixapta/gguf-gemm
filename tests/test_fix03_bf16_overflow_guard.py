"""BF16 and FP32 activations beyond the fp16 range, on a NumPy stand-in for torch and the CUDA library."""

import ctypes
import json
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from comfyui_nodes import gguf_dit_gemm_nodes as nodes
from gguf_gemm import gguf_layout as gl, torch_api as api
from test_pkg_comfyui_and_torch_api import EXACT, LORA, NUMPY, Q4, Q6, Q8, SAFE, Linear, ModelPatcher, tokens, tree

F16, BF16, F32, U8 = "torch.float16", "torch.bfloat16", "torch.float32", "torch.uint8"
STORAGE = {F16: np.float16, BF16: np.float32, F32: np.float32, U8: np.uint8}
GPU = SimpleNamespace(type="cuda")
N, K = 16, 512


def to_storage(values, dtype):
    """BF16 is kept as fp32 with a rounded mantissa."""
    with np.errstate(over="ignore"):
        data = np.array(values, STORAGE[dtype])
    if dtype == BF16:
        bits = data.view(np.uint32)
        data = ((bits + 0x7FFF + (bits >> 16 & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)
    return data


class FakeTensor:
    device = GPU

    def __init__(self, values, dtype):
        self.data, self.dtype = to_storage(values, dtype), dtype
        self.shape = self.data.shape

    def item(self, *args):
        raise AssertionError("the host waited for the GPU")

    __bool__ = __float__ = __int__ = __array__ = tolist = cpu = numpy = item

    def __len__(self):
        return len(self.data)

    def _binary(self, other, compute):
        if not isinstance(other, FakeTensor):
            return FakeTensor(compute(self.data, other), self.dtype)
        # As in torch, a scalar tensor does not widen the dtype of the other operand.
        dtypes = {t.dtype for t in (self, other) if t.shape} or {self.dtype, other.dtype}
        assert len(dtypes) == 1
        return FakeTensor(compute(self.data, other.data), dtypes.pop())

    def __add__(self, other):
        return self._binary(other, np.add)

    def __mul__(self, other):
        return self._binary(other, np.multiply)

    def __truediv__(self, other):
        return self._binary(other, np.divide)

    def to(self, *targets):
        dtype = next((t for t in targets if t is not GPU), self.dtype)
        return self if dtype == self.dtype else FakeTensor(self.data, dtype)

    def reshape(self, *shape):
        return FakeTensor(self.data.reshape(*shape), self.dtype)

    def copy_(self, other):
        self.data[...] = other.data
        return self

    def detach(self):
        return self

    def as_subclass(self, cls):
        assert cls is FakeTensor
        return self

    def abs(self):
        return FakeTensor(np.abs(self.data), self.dtype)

    def max(self):
        return FakeTensor(self.data.max(), self.dtype)

    def numel(self):
        return self.data.size

    def is_contiguous(self):
        return self.data.flags.c_contiguous

    def data_ptr(self):
        return self.data.ctypes.data


FAKE_TORCH = SimpleNamespace(
    float16=F16, bfloat16=BF16, float32=F32, uint8=U8,
    clamp=lambda t, min: FakeTensor(np.maximum(t.data, min), t.dtype),  # propagates NaN like torch
    isfinite=lambda t: np.isfinite(t.data),
    ones_like=lambda t: FakeTensor(np.ones_like(t.data), t.dtype),
    where=lambda mask, a, b: FakeTensor(np.where(mask, a.data, b.data), a.dtype),
    empty=lambda shape, dtype, device: FakeTensor(np.zeros(shape), dtype),
    empty_like=lambda t: FakeTensor(np.zeros_like(t.data), t.dtype),
    cuda=SimpleNamespace(
        device=lambda device: nullcontext(), current_stream=lambda: SimpleNamespace(cuda_stream=7),
    ),
)


def memory(pointer, shape, dtype):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.frombuffer((ctypes.c_char * size).from_address(pointer), dtype).reshape(shape)


class FakeV5Library:
    """Accumulates in fp32 and stores fp16, like Path A."""

    def __init__(self, finite=True, status=0):
        self.finite, self.status = finite, status

    def ggf_v5_workspace_bytes(self, path, kind, m, n, k):
        return 64

    def ggf_v5_launch(self, path, kind, m, n, k, weight, acts, y, scratch, scratch_bytes, stream):
        assert scratch_bytes >= 64 and stream == 7 and not any(p % 16 for p in (weight, acts, y))
        self.acts = memory(acts, (m, k), np.float16).copy()
        if self.finite:
            assert np.isfinite(self.acts).all() and np.abs(self.acts).max() <= 16384.5
        packed = memory(weight, gl.encoded_bytes(kind, n, k), np.uint8)
        with np.errstate(over="ignore", invalid="ignore"):
            self.y = (self.acts.astype(np.float32) @ gl.decode_matrix(packed, kind, n, k).T).astype(np.float16)
        memory(y, (m, n), np.float16)[...] = self.y
        return self.status


class Engine(api.V5Engine):
    def _run_native(self, *args):
        return super()._run_native(*args, torch_mod=FAKE_TORCH)


def engine(**library):
    return Engine(api.OutlierSafeConfig(), api.ExecutionBackend.CUDA_V5_NATIVE, FakeV5Library(**library))


def layer(kind=Q8, bias=None):
    weight = FakeTensor(np.frombuffer(gl.seeded_matrix(kind, N, K, 5), np.uint8), U8)
    weight.tensor_type, weight.tensor_shape = kind, (N, K)
    return SimpleNamespace(weight=weight, bias=bias, in_features=K, out_features=N)


def activations(dtype, outlier=None):
    x = np.random.default_rng(3).standard_normal((2, 3, K)).astype(np.float32)
    if outlier:
        x[0, 0, 5], x[0, 1, 9], x[1, 0, 300] = outlier, -outlier, outlier / 3
    x[1, 2] = 0  # this token returns the bias
    return FakeTensor(x, dtype)


def assert_accurate(y, x, target, bias=0.0):
    weight = gl.decode_matrix(target.weight.data, target.weight.tensor_type, N, K).astype(np.float64)
    acts = x.data.astype(np.float64)
    bound = (np.abs(acts) @ np.abs(weight).T + np.abs(bias)) / 128
    # The whole tensor has one scale, so next to a huge outlier small values round to steps of 2^-24 * scale.
    step = 2.0**-24 * max(np.abs(acts).max() / 16384, 1)
    bound += step * (np.abs(weight).sum(axis=1) + 1)
    assert (y.shape, y.dtype) == ((2, 3, N), x.dtype) and np.isfinite(y.data).all()
    assert (np.abs(y.data - (acts @ weight.T + bias)) <= bound).all()


@pytest.mark.parametrize("kind", [Q4, Q8])
@pytest.mark.parametrize("dtype", [BF16, F32])
@pytest.mark.parametrize("outlier", [1e5, 1e6, 1e20])
def test_outliers_stay_finite_and_the_bias_is_not_scaled(kind, dtype, outlier):
    x, plain, v5 = activations(dtype, outlier), layer(kind), engine()
    y = v5._run_native(0, int(kind), plain.weight, x, N, K).reshape(2, 3, N)
    assert np.abs(v5.library.acts).max() > 16000
    assert_accurate(y, x, plain)
    for size in (0.5, 3e4):
        bias = FakeTensor(np.linspace(-size, size, N), F32)
        target = layer(kind, bias)
        biased = v5.run(v5.route(target, x), target, x)
        assert np.array_equal(biased.data, (y + bias.to(dtype)).data)
        assert np.array_equal(biased.data[1, 2], bias.to(dtype).data)
        assert_accurate(biased, x, target, bias.data)


@pytest.mark.parametrize("dtype", [BF16, F32])
@pytest.mark.parametrize("peak", [100.0, 16384.0])
def test_in_range_activations_are_not_scaled(dtype, peak):
    x, target, v5 = activations(dtype, peak), layer(), engine()
    scaled, scale = api._prescale_for_fp16(FAKE_TORCH, x)
    assert (scaled.dtype, scale.dtype, scale.shape, scale.data) == (F16, F32, (), 1.0)
    y = v5.run(EXACT, target, x)
    assert np.array_equal(v5.library.acts, x.data.astype(np.float16).reshape(-1, K))
    assert np.array_equal(y.data, to_storage(v5.library.y, dtype).reshape(y.shape))


def test_fp16_and_empty_activations_skip_the_scale():
    x, v5 = activations(F16, 100.0), engine()
    scaled, scale = api._prescale_for_fp16(FAKE_TORCH, x)
    assert scaled is x and scale is None
    assert np.array_equal(v5.run(EXACT, layer(), x).data, v5.library.y.reshape(2, 3, N))
    scaled, scale = api._prescale_for_fp16(FAKE_TORCH, FakeTensor(np.zeros((0, K)), BF16))
    assert (scaled.dtype, scaled.shape, scale) == (F16, (0, K), None)


@pytest.mark.parametrize("dtype", [BF16, F32])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_activations_stay_visible(dtype, bad):
    x, v5 = activations(dtype), engine(finite=False)
    x.data[0, 1, 7] = bad
    _, scale = api._prescale_for_fp16(FAKE_TORCH, x)
    y = v5.run(EXACT, layer(), x).data.reshape(-1, N)
    assert scale.data == 1.0 and np.array_equal(v5.library.acts[1, 7], bad, equal_nan=True)
    assert not np.isfinite(y[1]).any() and np.isfinite(np.delete(y, 1, axis=0)).all()


def test_failed_launch_is_reported():
    with pytest.raises(api.PatchError, match="returned -5"):
        engine(status=-5).run(EXACT, layer(), activations(BF16, 1e6))


def test_handles_share_native_route_counts():
    counts, v5, x = Counter(), engine(), activations(BF16, 1e6)
    for kind in (Q4, Q6, Q8):
        target = layer(kind)
        y = api.GgmlOpsPatchHandle(v5, None, route_counts=counts).forward(target, x)
        assert_accurate(y, x, target)
    assert counts == {SAFE: 2, EXACT: 1}


def test_patcher_shares_one_live_counter():
    def patch():
        layers = {"a.q": Linear(Q4), "a.k": Linear(Q8), "b.q": Linear(Q6), "b.v": Linear(Q4)}
        model = ModelPatcher(tree(layers), {"b.v.weight": ["lora"]})
        patched, text = nodes.IxiGGUFDiTGEMMPatcher().patch_model(model, backend_mode=NUMPY)
        assert not hasattr(model, "ixapta_gguf_route_counts")
        return patched, text, layers.values()

    (patched, text, layers), (other, other_text, _) = patch(), patch()
    counts = patched.ixapta_gguf_route_counts
    assert type(counts) is Counter and not counts
    patched.load()
    for _ in range(2):
        for target in layers:
            target(tokens(4, K))
    assert patched.ixapta_gguf_route_counts is counts and counts == {SAFE: 4, EXACT: 2, LORA: 2}
    assert not other.ixapta_gguf_route_counts and text == other_text
    assert text == json.dumps({
        "backend": "numpy_reference",
        "layers": {"a.k": EXACT, "a.q": SAFE, "b.q": SAFE, "b.v": LORA},
        "preset": "outlier_safe_default",
        "routes": {LORA: 1, SAFE: 2, EXACT: 1},
    }, indent=2, sort_keys=True)
