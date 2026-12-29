"""Nodes that run the GGUF linear layers of a ComfyUI-GGUF model through the v5 GEMM."""

import json
from collections import Counter
from functools import partial

from gguf_gemm import torch_api as api
from gguf_gemm.comfy_dropin import FORWARD

CATEGORY = "Ixapta/GGUF"


class IxiGGUFOutlierSafeConfig:
    """The CUDA kernels only support the default thresholds."""

    RETURN_TYPES = ("IXAPTA_GGUF_CONFIG",)
    RETURN_NAMES = ("config",)
    FUNCTION = "build_config"
    CATEGORY = CATEGORY

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(api.RoutingPreset), {"default": api.RoutingPreset.OUTLIER_SAFE_DEFAULT}),
                "rms_threshold": ("FLOAT", {"default": 3.5, "min": 0.1, "max": 100.0, "step": 0.1}),
                "max_threshold": ("FLOAT", {"default": 9.0, "min": 0.1, "max": 1000.0, "step": 0.1}),
                "max_outlier_cols": ("INT", {"default": 64, "min": 0, "max": 64}),
            }
        }

    def build_config(self, preset, rms_threshold, max_threshold, max_outlier_cols):
        return (api.OutlierSafeConfig(api.RoutingPreset(preset), rms_threshold, max_threshold, max_outlier_cols),)


class IxiGGUFDiTGEMMPatcher:
    """Adds object patches to a clone of the ModelPatcher. LoRA loaders may come before or after this node."""

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "patch_model"
    CATEGORY = CATEGORY

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",)},
            "optional": {
                "config": ("IXAPTA_GGUF_CONFIG",),
                "backend_mode": (list(api.ExecutionBackend), {"default": api.ExecutionBackend.CUDA_V5_NATIVE}),
            },
        }

    def patch_model(self, model, config=None, backend_mode=api.ExecutionBackend.CUDA_V5_NATIVE):
        patched, layers, runtime_counts = model.clone(), {}, Counter()
        engine = api.open_engine(config or api.OutlierSafeConfig(), api.ExecutionBackend(backend_mode))
        for path, layer in patched.model.named_modules():
            # Convolutions, norms and embeddings of GGMLOps have the same method.
            if not (api.is_linear(layer) and hasattr(layer, FORWARD)):
                continue
            key = f"{path}.{FORWARD}"
            if key in patched.object_patches:
                raise api.PatchError(f"{path} is already patched")
            # ComfyUI has yet to put these on the weights.
            lora = any(f"{path}.{name}" in patched.patches for name in ("weight", "bias"))
            layers[path] = api.LayerRoute.FALLBACK_LORA_PATCHED if lora else engine.route(layer)
            # Taken from the class because another clone may have its patch loaded on this layer.
            handle = api.GgmlOpsPatchHandle(engine, getattr(type(layer), FORWARD), route_counts=runtime_counts)
            patched.add_object_patch(key, partial(handle.forward, layer))
        if not layers:
            raise api.PatchError("the model has no ComfyUI-GGUF linear layers")
        patched.ixapta_gguf_route_counts = runtime_counts  # the routes that ran, unlike those of the report
        report = {"backend": engine.backend, "preset": engine.config.preset, "layers": layers}
        return patched, json.dumps(report | {"routes": Counter(layers.values())}, indent=2, sort_keys=True)


NODE_CLASS_MAPPINGS = {
    "IxiGGUFOutlierSafeConfig": IxiGGUFOutlierSafeConfig,
    "IxiGGUFDiTGEMMPatcher": IxiGGUFDiTGEMMPatcher,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IxiGGUFOutlierSafeConfig": "Ixapta GGUF Outlier-Safe Config",
    "IxiGGUFDiTGEMMPatcher": "Ixapta GGUF DiT GEMM Patcher",
}
