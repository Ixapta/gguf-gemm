"""v5 GEMM for the GGUF linear layers of diffusers and ComfyUI-GGUF models. Imports torch only on use.

CUDA v5 reads and writes FP16 and BF16 directly. FP32 inputs and BF16 inputs on legacy libraries use
on-device prescaling and FP32 rescaling. Intermediate outputs on that route must still fit FP16.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum, auto
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from gguf_gemm import v5_cuda_bridge as v5
from gguf_gemm.comfy_dropin import FORWARD
from gguf_gemm.gguf_layout import GgmlType, check_length, encoded_bytes


class RoutingPreset(StrEnum):
    OUTLIER_SAFE_DEFAULT = auto()
    STRICT_EXACT_FP16 = auto()
    FAST_INT8_ALL = auto()


class LayerRoute(StrEnum):
    V5_OUTLIER_SAFE = auto()
    V5_PATH_A_FP16 = auto()
    V5_INT8_BAND = auto()
    FALLBACK_LORA_PATCHED = auto()
    FALLBACK_UNSUPPORTED_QUANT = auto()
    FALLBACK_MISALIGNED_K = auto()
    FALLBACK_NON_CONTIGUOUS = auto()
    FALLBACK_UNSUPPORTED_DTYPE = auto()
    FALLBACK_NO_NATIVE_LIB = auto()


class ExecutionBackend(StrEnum):
    CUDA_V5_NATIVE = auto()
    NUMPY_REFERENCE = auto()


class UnalignedLayerPolicy(StrEnum):
    DELEGATE_ORIGINAL = auto()
    REJECT = auto()  # raise if a quantized linear layer would be delegated


class PatchError(RuntimeError):
    """Rejected config, model or patch state, or a failed launch."""


_SAFE, _EXACT, _BAND = LayerRoute.V5_OUTLIER_SAFE, LayerRoute.V5_PATH_A_FP16, LayerRoute.V5_INT8_BAND
V5_ROUTES = {
    _SAFE: v5.V5Path.PATH_B_INT8_OUTLIER_SAFE, _EXACT: v5.V5Path.PATH_A_FP16, _BAND: v5.V5Path.PATH_B_INT8,
}
_QUANTS = (GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0)
_PRESET_ROUTES = {
    RoutingPreset.OUTLIER_SAFE_DEFAULT: dict(zip(_QUANTS, (_SAFE, _SAFE, _EXACT))),
    RoutingPreset.STRICT_EXACT_FP16: dict.fromkeys(_QUANTS, _EXACT),
    RoutingPreset.FAST_INT8_ALL: dict.fromkeys(_QUANTS, _SAFE),
}
_NUMPY = ExecutionBackend.NUMPY_REFERENCE
_UNQUANTIZED = (None, 0, 1, 30)  # no ggml type, F32, F16, BF16
_DTYPES = ("float16", "bfloat16", "float32")
_LAYER_PATCHES = ("weight_function", "bias_function", "weight_lowvram_function", "bias_lowvram_function")
_KERNEL_THRESHOLDS = (3.5, 9.0, 64)  # compiled into the kernels
_FP16_SAFE_CEILING = 16384.0  # leaves outputs 4x headroom below the fp16 maximum of 65504


@dataclass(frozen=True)
class OutlierSafeConfig:
    """Calls with fewer than ``min_tokens_m`` tokens take the exact Path A."""

    preset: RoutingPreset = RoutingPreset.OUTLIER_SAFE_DEFAULT
    rms_threshold: float = 3.5
    max_threshold: float = 9.0
    max_outlier_cols: int = 64
    min_tokens_m: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.preset, RoutingPreset):
            raise PatchError(f"preset {self.preset!r} is not a RoutingPreset")
        for value, kinds, low, high in (
            (self.rms_threshold, (int, float), 1e-3, 1e6), (self.max_threshold, (int, float), 1e-3, 1e6),
            (self.max_outlier_cols, (int,), 0, 64), (self.min_tokens_m, (int,), 1, 2**31),
        ):
            if type(value) not in kinds or not low <= value <= high:
                raise PatchError(f"{value!r} is not a number in {low}..{high}: {self}")

    @property
    def thresholds(self) -> tuple:
        return self.rms_threshold, self.max_threshold, self.max_outlier_cols


def select_v5_route(
    ggml_type: int | None, k: int, has_lora_patches: bool, is_contiguous: bool, dtype_name: str,
    config: OutlierSafeConfig, backend_ready: bool,
) -> LayerRoute:
    """The v5 path, or the first reason to run the original layer."""
    routes = _PRESET_ROUTES[config.preset]
    for route, applies in (
        (LayerRoute.FALLBACK_LORA_PATCHED, has_lora_patches),
        (LayerRoute.FALLBACK_UNSUPPORTED_QUANT, ggml_type not in routes),
        (LayerRoute.FALLBACK_MISALIGNED_K, k <= 0 or k % 256),
        (LayerRoute.FALLBACK_NON_CONTIGUOUS, not is_contiguous),
        (LayerRoute.FALLBACK_UNSUPPORTED_DTYPE, dtype_name.removeprefix("torch.") not in _DTYPES),
        (LayerRoute.FALLBACK_NO_NATIVE_LIB, not backend_ready),
    ):
        if applies:
            return route
    return routes[ggml_type]


def has_active_patches(layer) -> bool:
    tensors = [getattr(getattr(layer, name, None), "patches", None) for name in ("weight", "bias")]
    return any(tensors) or any(getattr(layer, name, None) for name in _LAYER_PATCHES)


def is_linear(module) -> bool:
    """Embeddings have a 2D weight too, but no in_features."""
    return hasattr(module, "weight") and hasattr(module, "in_features")


def _layer_spec(layer):
    """(ggml type, N, K). ComfyUI-GGUF names them tensor_*, diffusers quant_*."""
    weight, shape = layer.weight, (layer.out_features, layer.in_features)
    ggml_type = getattr(weight, "tensor_type", getattr(weight, "quant_type", None))
    shape = getattr(weight, "tensor_shape", getattr(weight, "quant_shape", shape))
    return getattr(layer, "ggml_type", ggml_type), *shape


def _to_numpy(tensor):
    if isinstance(tensor, np.ndarray):
        return np.asarray(tensor)
    tensor = tensor.detach().cpu()
    return (tensor.float() if str(tensor.dtype) == "torch.bfloat16" else tensor).numpy()


def _prescale_for_fp16(torch_mod, x):
    """(x / scale in fp16, scale). The scale is None for fp16 inputs and 1 for inputs within the ceiling.

    It stays on the device: reading it here would stall the stream in every layer.
    """
    x_det = x.detach()
    if x_det.dtype not in (torch_mod.bfloat16, torch_mod.float32) or x_det.numel() == 0:
        return x_det.to(torch_mod.float16), None
    amax = x_det.abs().max().to(torch_mod.float32)
    raw_scale = torch_mod.clamp(amax / _FP16_SAFE_CEILING, min=1.0)
    # Dividing by an infinite scale would turn finite values into zeros and hide the Inf or NaN.
    scale = torch_mod.where(torch_mod.isfinite(raw_scale), raw_scale, torch_mod.ones_like(raw_scale))
    scaled = (x_det.to(torch_mod.float32) / scale).to(torch_mod.float16)
    return scaled, scale


@dataclass(frozen=True)
class V5Engine:
    """All layers share ``scratch``, one buffer per CUDA stream."""

    config: OutlierSafeConfig
    backend: ExecutionBackend
    library: Any  # None: every layer falls back
    scratch: dict = field(default_factory=dict)

    def route(self, layer, x=None) -> LayerRoute:
        """Without ``x``, assume an activation that the backend supports."""
        ggml_type, _, k = _layer_spec(layer)
        dtypes = {str(t.dtype).removeprefix("torch.") for t in (x, getattr(layer, "bias", None)) if t is not None}
        dtype = next(iter(dtypes.difference(_DTYPES)), "float16")
        tensors = (layer.weight,) if x is None else (layer.weight, x)
        contiguous = all(t.flags.c_contiguous if isinstance(t, np.ndarray) else t.is_contiguous() for t in tensors)
        ready = self.backend is _NUMPY
        if self.library is not None:
            ready = x is None or getattr(x.device, "type", "cpu") == "cuda"
        route = select_v5_route(ggml_type, k, has_active_patches(layer), contiguous, dtype, self.config, ready)
        if route is _SAFE and x is not None and math.prod(x.shape[:-1]) < self.config.min_tokens_m:
            return _EXACT
        return route

    def run(self, route: LayerRoute, layer, x):
        ggml_type, n, k = _layer_spec(layer)
        if x.shape[-1] != k:
            raise v5.V5BridgeError(v5.V5Fault.BAD_SHAPE, f"x has shape {tuple(x.shape)}, expected (..., {k})")
        shape, bias = (*x.shape[:-1], n), getattr(layer, "bias", None)
        if self.backend is ExecutionBackend.CUDA_V5_NATIVE:
            y = self._run_native(v5.V5_PATH_IDS[V5_ROUTES[route]], int(ggml_type), layer.weight, x, n, k)
            # A GGMLTensor bias would make the output one.
            return (y if bias is None else y + bias.to(x.device, x.dtype).as_subclass(type(y))).reshape(shape)
        acts, packed = _to_numpy(x).reshape(-1, k), _to_numpy(layer.weight)
        y = self._run_numpy(route, ggml_type, packed, acts, n, k).astype(np.float32).reshape(shape)
        if bias is not None:
            y += _to_numpy(bias)
        return y.astype(x.dtype) if isinstance(x, np.ndarray) else x.new_tensor(y)

    def _run_numpy(self, route, ggml_type, packed, x, n, k):
        def gemm(route, acts):
            return v5.v5_gemm_reference_np(V5_ROUTES[route], ggml_type, packed, acts, n, k)

        if route is not _SAFE or self.config.thresholds == _KERNEL_THRESHOLDS:
            return gemm(route, x)
        scan = v5.detect_outlier_channels_np(x, *self.config.thresholds)
        if scan.route is v5.OutlierRouteMode.DENSE_FALLBACK_PATH_A:
            return gemm(_EXACT, x)
        hot = np.zeros_like(x)
        hot[:, scan.columns] = x[:, scan.columns]
        return gemm(_BAND, x - hot) + gemm(_EXACT, hot)

    def _run_native(self, path_id, ggml_type, weight, x, n, k, *, torch_mod=None):
        torch = import_module("torch") if torch_mod is None else torch_mod
        check_length(weight.numel(), encoded_bytes(ggml_type, n, k))
        native_bf16 = x.dtype == torch.bfloat16 and hasattr(self.library, "ggf_v5_launch_bf16")
        acts, act_scale = (x.detach(), None) if native_bf16 else _prescale_for_fp16(torch, x)
        tensors = acts.reshape(-1, k), weight.detach().to(x.device)
        # The kernels need 16 B alignment, which a slice may lack. GGMLTensor.clone does not copy.
        acts, packed = (t if t.data_ptr() % 16 == 0 else torch.empty_like(t).copy_(t) for t in tensors)
        request = (path_id, ggml_type, len(acts), n, k)
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream().cuda_stream
            y = torch.empty((len(acts), n), dtype=acts.dtype, device=x.device)
            need, key = self.library.ggf_v5_workspace_bytes(*request), (str(x.device), stream)
            scratch = self.scratch.get(key)
            if scratch is None or scratch.numel() < need:
                scratch = self.scratch[key] = torch.empty(need, dtype=torch.uint8, device=x.device)
            pointers = [t.data_ptr() for t in (packed, acts, y, scratch)]
            if native_bf16:
                status = self.library.ggf_v5_launch_bf16(*request, *pointers, scratch.numel(), stream)
                if status != 0:
                    raise PatchError(f"ggf_v5_launch_bf16{request} returned {status}")
                return y
            status = self.library.ggf_v5_launch(*request, *pointers, scratch.numel(), stream)
        if status != 0:
            raise PatchError(f"ggf_v5_launch{request} returned {status}")
        if act_scale is not None:
            y = y.to(torch.float32) * act_scale  # in fp32, before the caller adds the bias
        return y.to(x.dtype)


def open_engine(config: OutlierSafeConfig, backend: ExecutionBackend, native_library: Any = None) -> V5Engine:
    """``native_library`` is a loaded library or a Path."""
    if backend is _NUMPY:
        return V5Engine(config, backend, None)
    if config.thresholds != _KERNEL_THRESHOLDS:
        raise PatchError(f"the CUDA kernels only support thresholds {_KERNEL_THRESHOLDS}")
    if native_library is None:
        packaged = Path(__file__).parent / "native" / "v5"  # only in wheels
        native_library = (packaged if packaged.is_dir() else v5.NATIVE_V5_DIR) / "build" / "libggf_v5.so"
    if isinstance(native_library, Path):
        native_library = v5.load_v5_library(native_library) if native_library.is_file() else None
    return V5Engine(config, backend, native_library)


class IxiGGUFLinear:
    """Linear layer over packed GGUF bytes. ``original`` takes the calls that v5 cannot run."""

    def __init__(
        self, weight: Any, ggml_type: int, in_features: int, out_features: int, bias: Any = None,
        engine: V5Engine | None = None, original: Any = None,
    ) -> None:
        self.weight, self.bias, self.ggml_type = weight, bias, ggml_type
        self.in_features, self.out_features = in_features, out_features
        self.engine = engine or open_engine(OutlierSafeConfig(), _NUMPY)
        self._original = (original,)  # a tuple hides it from torch

    def forward(self, x):
        original = self._original[0]
        route = LayerRoute.FALLBACK_LORA_PATCHED if has_active_patches(original) else self.engine.route(self, x)
        if route in V5_ROUTES:
            return self.engine.run(route, self, x)
        if original is None:
            raise PatchError(f"{route}, and there is no original layer")
        for name in ("weight", "bias", *_LAYER_PATCHES):  # may have been set here after patching
            if hasattr(self, name):
                setattr(original, name, getattr(self, name))
        return original(x)

    __call__ = forward


@cache
def _torch_linear_class():
    torch = import_module("torch")

    class IxiGGUFLinearModule(torch.nn.Module, IxiGGUFLinear):
        forward = IxiGGUFLinear.forward

        def __init__(self, *args):
            super().__init__()
            IxiGGUFLinear.__init__(self, *args)

    return IxiGGUFLinearModule


@dataclass(frozen=True)
class DiTPatchReport:
    patched_paths: dict[str, LayerRoute]
    delegated_paths: dict[str, LayerRoute]


@dataclass(frozen=True)
class DiTPatchHandle:
    report: DiTPatchReport
    sites: list[tuple]  # parent, child name, original, replacement


def _iter_children(module):
    raw = getattr(module, "_modules", None)
    if isinstance(raw, Mapping):
        return [(name, child) for name, child in raw.items() if child is not None]
    return list(module.named_children())


def _walk(module, prefix, seen):
    seen.add(id(module))
    for name, child in _iter_children(module):
        yield module, name, prefix + name, child
        if id(child) not in seen and (
            isinstance(getattr(child, "_modules", None), Mapping) or hasattr(child, "named_children")
        ):
            yield from _walk(child, f"{prefix}{name}.", seen)


def patch_gguf_dit(
    model: Any, config: OutlierSafeConfig = OutlierSafeConfig(), backend: ExecutionBackend = _NUMPY,
    unaligned_policy: UnalignedLayerPolicy = UnalignedLayerPolicy.DELEGATE_ORIGINAL,
    target_suffixes: list[str] | None = None,
) -> DiTPatchHandle:
    """Replace the eligible GGUF linear layers below ``model``. Nothing changes if this raises."""
    engine, patched, delegated, sites, built = open_engine(config, backend), {}, {}, [], {}
    for parent, name, path, child in _walk(model, "", set()):
        if isinstance(child, IxiGGUFLinear):
            raise PatchError(f"{path} is already patched")
        wanted = target_suffixes is None or any(f".{path}".endswith(f".{s}") for s in target_suffixes)
        if not (wanted and is_linear(child)):
            continue
        route, (ggml_type, n, k) = engine.route(child), _layer_spec(child)
        if route not in V5_ROUTES:
            if unaligned_policy is UnalignedLayerPolicy.REJECT and ggml_type not in _UNQUANTIZED:
                raise PatchError(f"{path}: {route}")
            delegated[path] = route
            continue
        if id(child) not in built:  # Tied layers stay tied.
            linear = _torch_linear_class() if hasattr(child, "register_buffer") else IxiGGUFLinear
            built[id(child)] = linear(child.weight, ggml_type, k, n, getattr(child, "bias", None), engine, child)
        patched[path] = route
        sites.append((parent, name, child, built[id(child)]))
    if not sites:
        raise PatchError(f"no eligible layers, delegated: {delegated}")
    for parent, name, _, replacement in sites:
        setattr(parent, name, replacement)
    return DiTPatchHandle(DiTPatchReport(patched, delegated), sites)


def unpatch_gguf_dit(handle: DiTPatchHandle) -> None:
    if not handle.sites:
        raise PatchError("the handle was already restored")
    if any(getattr(parent, name) is not replacement for parent, name, _, replacement in handle.sites):
        raise PatchError("a layer was replaced after patching")
    for parent, name, original, _ in handle.sites:
        setattr(parent, name, original)
    handle.sites.clear()


@dataclass(frozen=True)
class GgmlOpsPatchHandle:
    engine: V5Engine
    original: Any
    route_counts: Counter = field(default_factory=Counter)

    def forward(self, layer, x):
        route = self.engine.route(layer, x)
        self.route_counts[route] += 1
        return self.engine.run(route, layer, x) if route in V5_ROUTES else self.original(layer, x)


def patch_comfyui_ggml_ops(
    ggml_linear_cls: type, config: OutlierSafeConfig = OutlierSafeConfig(), backend: ExecutionBackend = _NUMPY,
    native_library: Any = None,
) -> GgmlOpsPatchHandle:
    """Route GGMLOps.Linear through v5 in every model that uses the class."""
    original = getattr(ggml_linear_cls, FORWARD)
    if hasattr(original, "ixapta_v5_previous"):
        raise PatchError(f"{ggml_linear_cls.__name__} is already patched")
    handle = GgmlOpsPatchHandle(open_engine(config, backend, native_library), original)

    def forward(layer, x):
        return handle.forward(layer, x)

    forward.ixapta_v5_previous = vars(ggml_linear_cls).get(FORWARD)  # None when the method is inherited
    setattr(ggml_linear_cls, FORWARD, forward)
    return handle


def unpatch_comfyui_ggml_ops(ggml_linear_cls: type) -> None:
    installed = vars(ggml_linear_cls).get(FORWARD)
    if not hasattr(installed, "ixapta_v5_previous"):
        raise PatchError(f"{ggml_linear_cls.__name__} is not patched")
    delattr(ggml_linear_cls, FORWARD)
    if installed.ixapta_v5_previous is not None:
        setattr(ggml_linear_cls, FORWARD, installed.ixapta_v5_previous)
