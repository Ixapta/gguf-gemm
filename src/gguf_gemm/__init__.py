"""Ground truth for fused GGUF K-Quant GEMM: codec, oracles, shapes, workspace and baselines."""

import gguf_gemm.comfy_dropin as comfy_dropin
import gguf_gemm.gguf_layout as gguf_layout
import gguf_gemm.native_abi as native_abi
import gguf_gemm.native_verify as native_verify
import gguf_gemm.oracle as oracle
import gguf_gemm.release_gate as release_gate
import gguf_gemm.shape_catalog as shape_catalog
import gguf_gemm.bench_contract as bench_contract
import gguf_gemm.torch_api as torch_api
import gguf_gemm.v5_cuda_bridge as v5_cuda_bridge
import gguf_gemm.workspace as workspace
from gguf_gemm.v5_cuda_bridge import (
    assemble_v5_nvcc_argv, compute_dynamic_l2_plan, compute_v5_workspace_bytes, detect_outlier_channels_np,
    load_v5_library, run_v5_build_gate, v5_gemm_reference_np,
)
from gguf_gemm.comfy_dropin import decide_route, install_dropin, uninstall_dropin
from gguf_gemm.gguf_layout import decode_blocks
from gguf_gemm.native_abi import gemm_host, load_library
from gguf_gemm.native_verify import build_and_inspect
from gguf_gemm.oracle import path_a_reference, path_b_reference
from gguf_gemm.release_gate import (
    EvidenceTier, RegressionFault, RegressionVerdict, ReproMode, TargetArch, compute_verified_ratios,
    run_release_regression_gate, reference_benchmark_ledger, verify_outlier_safety_offline, verify_readme_consistency,
)
from gguf_gemm.bench_contract import run_host_probe
from gguf_gemm.torch_api import (
    ExecutionBackend, IxiGGUFLinear, LayerRoute, OutlierSafeConfig, PatchError, RoutingPreset, UnalignedLayerPolicy,
    patch_comfyui_ggml_ops, patch_gguf_dit, select_v5_route, unpatch_comfyui_ggml_ops, unpatch_gguf_dit,
)
from gguf_gemm.workspace import account_workspace

__version__ = "0.1.0"

__all__ = [
    "__version__", "account_workspace", "decode_blocks", "gguf_layout", "oracle", "path_a_reference",
    "path_b_reference", "run_host_probe", "shape_catalog", "bench_contract", "workspace",
    "build_and_inspect", "comfy_dropin", "decide_route", "gemm_host", "install_dropin", "load_library", "native_abi",
    "native_verify", "uninstall_dropin",
    "assemble_v5_nvcc_argv", "compute_dynamic_l2_plan", "compute_v5_workspace_bytes", "detect_outlier_channels_np",
    "load_v5_library", "run_v5_build_gate", "v5_cuda_bridge", "v5_gemm_reference_np",
    "ExecutionBackend", "IxiGGUFLinear", "LayerRoute", "OutlierSafeConfig", "PatchError", "RoutingPreset",
    "UnalignedLayerPolicy", "patch_comfyui_ggml_ops", "patch_gguf_dit", "select_v5_route", "torch_api",
    "unpatch_comfyui_ggml_ops", "unpatch_gguf_dit",
    "EvidenceTier", "RegressionFault", "RegressionVerdict", "ReproMode", "TargetArch", "compute_verified_ratios",
    "release_gate", "run_release_regression_gate", "reference_benchmark_ledger", "verify_outlier_safety_offline",
    "verify_readme_consistency",
]
