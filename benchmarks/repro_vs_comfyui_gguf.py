"""Benchmark the v5 GEMM against ComfyUI-GGUF and dense FP16.

dry-run-plan prints the plan and measures nothing. The other modes time it on the GPU of this machine. Their output is
a receipt for verify_package_regression.py once evidence_tier, spill_bytes and sanitizer_clean are added.
"""

import argparse
import importlib.util
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from gguf_gemm import release_gate as gate, torch_api as api
from gguf_gemm.gguf_layout import GgmlType, seeded_matrix
from gguf_gemm.release_gate import Baseline, ReproMode, TargetArch
from gguf_gemm.v5_cuda_bridge import load_v5_library

REPO = Path(__file__).resolve().parents[1]
SEED, WARMUP, REPEATS = 2026, 5, 20
QUANTS = (GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0)
LEDGER = gate.reference_benchmark_ledger()
ARCH_SHAPES = {device.arch: list(dict.fromkeys(row.shape for row in device.timings)) for device in LEDGER.devices}


def build_plan(arch: TargetArch) -> dict:
    matrices = {
        target: [
            {"case": str(shape), "k": shape.k, "m": shape.m, "n": shape.n, "quant": quant.name}
            for shape in shapes for quant in QUANTS
        ]
        for target, shapes in ARCH_SHAPES.items()
    }
    return {
        "arch": arch, "baselines": list(Baseline), "matrices": matrices, "measured": None,
        "mode": ReproMode.DRY_RUN_PLAN, "outlier_cases": [name for name, *_ in gate.outlier_scenarios(SEED)],
        "quants": [quant.name for quant in QUANTS], "repeats": REPEATS, "seed": SEED, "warmup": WARMUP,
        "timing": {"clock": "torch.cuda.Event", "statistic": "median", "unit": "ms"},
    }


def load_dequantize(path: Path):
    spec = importlib.util.spec_from_file_location("comfyui_gguf_dequant", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dequantize


def time_ms(torch, run) -> float:
    samples = []
    for index in range(WARMUP + REPEATS):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        run()
        end.record()
        end.synchronize()
        if index >= WARMUP:
            samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def run_device(arch: TargetArch, library_path: Path | None, dequant_path: Path | None) -> dict:
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is not installed. Install a CUDA build of torch.")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is available. Use --mode dry-run-plan to see the plan.")
    if "sm_%d%d" % torch.cuda.get_device_capability() != arch:
        raise RuntimeError(f"{torch.cuda.get_device_name()} is not {arch}. Pass the matching --arch.")
    library = load_v5_library(library_path)

    config = api.OutlierSafeConfig(api.RoutingPreset.FAST_INT8_ALL)  # the default preset runs Q8_0 in FP16

    def linear(kind, weights, n, k):
        packed = torch.frombuffer(bytearray(weights), dtype=torch.uint8).cuda()
        engine = api.open_engine(config, api.ExecutionBackend.CUDA_V5_NATIVE, library)
        return api.IxiGGUFLinear(packed, kind, k, n, engine=engine)

    outliers = {}
    for name, kind, weights, x, n, k in gate.outlier_scenarios(SEED):
        y = linear(kind, weights, n, k)(torch.from_numpy(x).cuda().half())
        error, cosine = gate.relative_error(y.cpu().numpy(), kind, weights, x, n, k)
        outliers[name] = {"cos_sim": cosine, "rel_l2": error}
    dequantize = load_dequantize(dequant_path) if dequant_path else None
    cases = []
    for shape in ARCH_SHAPES[arch]:
        x = torch.randn(shape.m, shape.k, device="cuda", dtype=torch.float16)
        for kind in QUANTS:
            weights = seeded_matrix(kind, shape.n, shape.k, SEED)
            v5 = linear(kind, weights, shape.n, shape.k)
            dense = torch.randn(shape.n, shape.k, device="cuda", dtype=torch.float16)
            times = {
                "int8": time_ms(torch, lambda: v5.engine.run(api.LayerRoute.V5_INT8_BAND, v5, x)),
                "outlier_safe": time_ms(torch, lambda: v5(x)),
                Baseline.DENSE_FP16: time_ms(torch, lambda: x @ dense.T),
            }
            if dequantize:
                import gguf

                rows, size, quant = v5.weight.view(shape.n, -1), (shape.n, shape.k), gguf.GGMLQuantizationType(kind)
                times[Baseline.COMFYUI_GGUF] = time_ms(
                    torch, lambda: x @ dequantize(rows, quant, size, dtype=torch.float16).T
                )
            cases.append({"case": str(shape), "ms": times, "quant": kind.name})
    safe = [case["rel_l2"] <= gate.MAX_REL_L2 and case["cos_sim"] >= gate.MIN_COS for case in outliers.values()]
    return {f"int8_ms.{case['case']} {case['quant']}": case["ms"]["int8"] for case in cases} | {
        "arch": arch, "cases": cases, "device": torch.cuda.get_device_name(), "outlier_pass_count": sum(safe),
        "outliers": outliers, "source_sha256": gate.native_source_digests(REPO), "torch": torch.__version__,
    }


def run_repro_cli(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=ReproMode, choices=list(ReproMode), required=True)
    parser.add_argument("--arch", type=TargetArch, choices=list(TargetArch), required=True)
    parser.add_argument("--library", type=Path, help="path of libggf_v5.so")
    parser.add_argument("--comfyui-gguf-dequant", type=Path, help="dequant.py of a city96/ComfyUI-GGUF checkout")
    args = parser.parse_args(argv)
    if args.mode is ReproMode.MODAL_L4 and args.arch is not TargetArch.SM_89:
        parser.error("the L4 is sm_89")
    if args.mode is ReproMode.DRY_RUN_PLAN:
        result = build_plan(args.arch)
    else:
        try:
            result = run_device(args.arch, args.library, args.comfyui_gguf_dequant) | {"mode": args.mode}
        except RuntimeError as error:  # includes V5BridgeError
            print(f"error: {error}", file=sys.stderr)
            return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(run_repro_cli(sys.argv[1:]))
