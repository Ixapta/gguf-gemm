"""Duck-typed adapter for ComfyUI-GGUF linear layers, without importing torch or ComfyUI.

A quantized weight there is a uint8 tensor with ``tensor_type``, ``tensor_shape`` (N, K) and ``patches``.
Unsupported calls go to the original method unchanged.
"""

from ctypes import CDLL
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from gguf_gemm.gguf_layout import LAYOUTS, GgmlType
from gguf_gemm.native_abi import NativePath, NativeStatus, gemm_host

FORWARD = "forward_ggml_cast_weights"
_FLOATS = ("torch.float32", "torch.float16")
_LAYER_PATCHES = ("weight_function", "bias_function", "weight_lowvram_function", "bias_lowvram_function")
_ROUTES = (
    "FUSED DELEGATE_NO_NATIVE_LIBRARY DELEGATE_PATCHED_WEIGHT DELEGATE_UNSUPPORTED_TYPE DELEGATE_SHAPE "
    "DELEGATE_K_ALIGNMENT DELEGATE_NON_CONTIGUOUS DELEGATE_UNSUPPORTED_DTYPE DELEGATE_DEVICE"
)
# PATCHED_WEIGHT includes active LoRA patches.
RouteDecision = StrEnum("RouteDecision", [(name, name) for name in _ROUTES.split()])


class DropinStateError(RuntimeError):
    """install_dropin ran twice, or uninstall_dropin ran without an install."""


@dataclass(frozen=True)
class HostEngine:
    """Runs the native host reference on CPU tensors."""

    library: CDLL
    path: NativePath

    def supports(self, ggml_type: int | None) -> bool:
        return ggml_type in LAYOUTS and (self.path is not NativePath.W4A8_FP8 or ggml_type == GgmlType.Q4_K)


def decide_route(layer: Any, x: Any, engine: HostEngine | None) -> RouteDecision:
    """FUSED, or the first reason why the original forward has to run."""
    weight, bias = layer.weight, layer.bias
    patches = [getattr(tensor, "patches", None) for tensor in (weight, bias)]
    if engine is None:
        return RouteDecision.DELEGATE_NO_NATIVE_LIBRARY
    if any(patches) or any(getattr(layer, name, None) for name in _LAYER_PATCHES):
        return RouteDecision.DELEGATE_PATCHED_WEIGHT
    if not engine.supports(getattr(weight, "tensor_type", None)):
        return RouteDecision.DELEGATE_UNSUPPORTED_TYPE
    shape = tuple(weight.tensor_shape)
    if len(shape) != 2 or len(x.shape) < 2 or x.shape[-1] != shape[1] or 0 in x.shape:
        return RouteDecision.DELEGATE_SHAPE
    if shape[1] % LAYOUTS[GgmlType(weight.tensor_type)].block_weights:
        return RouteDecision.DELEGATE_K_ALIGNMENT
    if not (x.is_contiguous() and weight.is_contiguous()):
        return RouteDecision.DELEGATE_NON_CONTIGUOUS
    if any(str(tensor.dtype) not in _FLOATS for tensor in (x, bias) if tensor is not None):
        return RouteDecision.DELEGATE_UNSUPPORTED_DTYPE
    if any(tensor.device.type != "cpu" for tensor in (x, weight, bias) if tensor is not None):
        return RouteDecision.DELEGATE_DEVICE
    return RouteDecision.FUSED


def _run_fused(layer: Any, x: Any, engine: HostEngine) -> tuple[NativeStatus, Any]:
    weight = layer.weight
    n, k = weight.tensor_shape
    out = x.new_empty((*x.shape[:-1], n))
    acts, y = x.detach().numpy().reshape(-1, k), out.numpy().reshape(-1, n)
    encoded, token_scales = weight.detach().numpy().reshape(-1), np.empty(len(acts), np.float32)
    status = gemm_host(engine.library, engine.path, weight.tensor_type, encoded, acts, y, token_scales)
    if layer.bias is not None:
        y += layer.bias.detach().numpy().astype(y.dtype)
    return status, out


def install_dropin(layer_cls: type, engine: HostEngine | None) -> None:
    """Route ``layer_cls`` through the engine until uninstall_dropin."""
    original = getattr(layer_cls, FORWARD)
    if hasattr(original, "ggf_original"):
        raise DropinStateError(f"{layer_cls.__name__} already has the drop-in")

    def forward(layer: Any, *args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and not kwargs and decide_route(layer, args[0], engine) is RouteDecision.FUSED:
            status, out = _run_fused(layer, args[0], engine)
            if status is NativeStatus.OK:
                return out
        return original(layer, *args, **kwargs)

    forward.ggf_original = vars(layer_cls).get(FORWARD)  # None when the method is inherited
    setattr(layer_cls, FORWARD, forward)


def uninstall_dropin(layer_cls: type) -> None:
    installed = vars(layer_cls).get(FORWARD)
    if not hasattr(installed, "ggf_original"):
        raise DropinStateError(f"{layer_cls.__name__} has no drop-in")
    delattr(layer_cls, FORWARD)
    if installed.ggf_original is not None:
        setattr(layer_cls, FORWARD, installed.ggf_original)
